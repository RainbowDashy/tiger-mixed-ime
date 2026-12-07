use std::env;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use serde::de::DeserializeOwned;
use serde::Serialize;
use serde_json::json;

pub const DEFAULT_HOST: &str = "127.0.0.1";
pub const DEFAULT_PORT: u16 = 4399;
const MAX_HEADER_LINES: usize = 128;
const MAX_LINE_BYTES: usize = 16 * 1024;
const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Default)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub host: Option<String>,
    pub origin: Option<String>,
    pub sec_fetch_site: Option<String>,
    pub content_type: Option<String>,
    pub body: Vec<u8>,
    pub close_after: bool,
}

pub struct HttpResponse {
    pub status: u16,
    pub reason: &'static str,
    pub content_type: &'static str,
    pub body: Vec<u8>,
}

impl HttpResponse {
    pub fn json<T: Serialize>(status: u16, reason: &'static str, payload: &T) -> Self {
        serde_json::to_vec(payload).map_or_else(
            |e| Self::error(500, "Internal Server Error", &format!("JSON serialization failed: {e}")),
            |body| Self { status, reason, content_type: "application/json; charset=utf-8", body },
        )
    }
    pub fn html(body: impl Into<Vec<u8>>) -> Self {
        Self { status: 200, reason: "OK", content_type: "text/html; charset=utf-8", body: body.into() }
    }
    pub fn no_content() -> Self {
        Self { status: 204, reason: "No Content", content_type: "text/plain; charset=utf-8", body: Vec::new() }
    }
    pub fn error(status: u16, reason: &'static str, message: &str) -> Self {
        let body = serde_json::to_vec(&json!({ "error": message })).unwrap_or_else(|_| b"{\"error\":\"internal error\"}".to_vec());
        Self { status, reason, content_type: "application/json; charset=utf-8", body }
    }
}

pub fn parse_json<T: DeserializeOwned>(body: &[u8], label: &str) -> Result<T, HttpResponse> {
    serde_json::from_slice(body)
        .map_err(|e| HttpResponse::error(400, "Bad Request", &format!("Invalid {label} JSON: {e}")))
}

pub fn parse_json_or_default<T: DeserializeOwned + Default>(body: &[u8], label: &str) -> Result<T, HttpResponse> {
    if body.iter().all(u8::is_ascii_whitespace) { Ok(T::default()) } else { parse_json(body, label) }
}

pub enum ParseOutcome {
    Request(HttpRequest),
    Closed,
    BadRequest(u16, &'static str, String),
}

fn read_bounded_line<R: BufRead>(reader: &mut R, buf: &mut String) -> Result<usize, String> {
    buf.clear();
    let bytes = reader
        .take((MAX_LINE_BYTES + 1) as u64)
        .read_line(buf)
        .map_err(|e| format!("Failed reading line: {e}"))?;
    if bytes > MAX_LINE_BYTES {
        Err("HTTP header line exceeds maximum length".into())
    } else {
        Ok(bytes)
    }
}

fn read_chunked_body<R: BufRead>(reader: &mut R) -> Result<Vec<u8>, String> {
    let (mut out, mut line) = (Vec::new(), String::new());
    loop {
        if read_bounded_line(reader, &mut line)? == 0 {
            return Err("Unexpected EOF inside chunked request body".to_string());
        }
        if !line.ends_with('\n') {
            return Err("Truncated chunk size line".to_string());
        }
        let size_hex = line.trim_end_matches(&['\r', '\n'][..]).split(';').next().unwrap_or("").trim();
        if size_hex.is_empty() || !size_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!("Invalid chunk size: {size_hex}"));
        }
        let chunk_size = usize::from_str_radix(size_hex, 16)
            .map_err(|_| format!("Invalid chunk size: {size_hex}"))?;
        if chunk_size == 0 {
            let mut saw_trailer_end = false;
            for _ in 0..MAX_HEADER_LINES {
                let n = read_bounded_line(reader, &mut line)?;
                if n == 0 {
                    return Err("Unexpected EOF before chunked trailer terminator".to_string());
                }
                if line == "\r\n" || line == "\n" {
                    saw_trailer_end = true;
                    break;
                }
            }
            if !saw_trailer_end {
                return Err("Chunked trailer headers exceed maximum count".to_string());
            }
            break;
        }
        if out.len().saturating_add(chunk_size) > MAX_BODY_BYTES {
            return Err("Chunked request body exceeds maximum allowed size".to_string());
        }
        let prev = out.len();
        out.resize(prev + chunk_size, 0);
        reader
            .read_exact(&mut out[prev..])
            .map_err(|e| format!("Failed reading chunk payload: {e}"))?;
        let term_bytes = read_bounded_line(reader, &mut line)?;
        if term_bytes == 0 || (line != "\r\n" && line != "\n") {
            return Err("Missing or malformed CRLF after chunk payload".to_string());
        }
    }
    Ok(out)
}

pub fn parse_http_request<R: BufRead>(reader: &mut R) -> ParseOutcome {
    let mut request_line = String::new();
    let mut saw_preamble = false;
    loop {
        match read_bounded_line(reader, &mut request_line) {
            Ok(0) => return ParseOutcome::Closed,
            Ok(_) if request_line == "\r\n" || request_line == "\n" => {
                saw_preamble = true;
                continue;
            }
            Ok(_) => break,
            Err(_) if !saw_preamble && request_line.is_empty() => return ParseOutcome::Closed,
            Err(msg) => return ParseOutcome::BadRequest(400, "Bad Request", msg),
        }
    }

    let mut parts = request_line.trim_end_matches(&['\r', '\n'][..]).split_whitespace();
    let (Some(method), Some(raw_target)) = (parts.next().map(str::to_ascii_uppercase), parts.next()) else {
        return ParseOutcome::BadRequest(400, "Bad Request", "Malformed HTTP request line".into());
    };
    let version = parts.next().unwrap_or("HTTP/1.1");
    if parts.next().is_some() {
        return ParseOutcome::BadRequest(400, "Bad Request", "Malformed HTTP request line".into());
    }
    let path = raw_target.split('?').next().unwrap_or("/").to_string();

    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;
    let (mut conn_hdr, mut host, mut origin, mut sec_fetch_site, mut content_type) =
        (None, None, None, None, None);
    let mut line = String::new();
    let mut saw_header_end = false;

    for _ in 0..MAX_HEADER_LINES {
        match read_bounded_line(reader, &mut line) {
            Ok(0) => return ParseOutcome::BadRequest(400, "Bad Request", "Unexpected EOF in headers".into()),
            Ok(_) if line == "\r\n" || line == "\n" => {
                saw_header_end = true;
                break;
            }
            Ok(_) => {
                let Some((raw_name, raw_val)) = line.split_once(':') else {
                    return ParseOutcome::BadRequest(400, "Bad Request", "Malformed HTTP header line".into());
                };
                if raw_name.is_empty() || raw_name.bytes().any(|b| b.is_ascii_whitespace()) {
                    return ParseOutcome::BadRequest(400, "Bad Request", "Invalid HTTP header name".into());
                }
                let val = raw_val.trim();
                match raw_name.to_ascii_lowercase().as_str() {
                    "content-length" => {
                        if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                            return ParseOutcome::BadRequest(
                                400,
                                "Bad Request",
                                format!("Invalid Content-Length: {val}"),
                            );
                        }
                        match val.parse::<usize>() {
                            Ok(len) if len <= MAX_BODY_BYTES => {
                                if let Some(prev) = content_length {
                                    if prev != len {
                                        return ParseOutcome::BadRequest(
                                            400,
                                            "Bad Request",
                                            "Conflicting duplicate Content-Length headers".into(),
                                        );
                                    }
                                }
                                content_length = Some(len);
                            }
                            Ok(_) => {
                                return ParseOutcome::BadRequest(
                                    413,
                                    "Payload Too Large",
                                    "Body too large".into(),
                                );
                            }
                            Err(_) => {
                                return ParseOutcome::BadRequest(
                                    400,
                                    "Bad Request",
                                    format!("Invalid Content-Length: {val}"),
                                );
                            }
                        }
                    }
                    "transfer-encoding" => {
                        if is_chunked {
                            return ParseOutcome::BadRequest(
                                400,
                                "Bad Request",
                                "Duplicate Transfer-Encoding header".into(),
                            );
                        }
                        if !val.eq_ignore_ascii_case("chunked") {
                            return ParseOutcome::BadRequest(
                                400,
                                "Bad Request",
                                format!("Unsupported Transfer-Encoding: {val}"),
                            );
                        }
                        is_chunked = true;
                    }
                    "connection" => conn_hdr = Some(val.to_ascii_lowercase()),
                    "host" if host.is_some() => {
                        return ParseOutcome::BadRequest(400, "Bad Request", "Duplicate Host header".into());
                    }
                    "host" => host = Some(val.to_string()),
                    "origin" if origin.is_some() => {
                        return ParseOutcome::BadRequest(400, "Bad Request", "Duplicate Origin header".into());
                    }
                    "origin" => origin = Some(val.to_string()),
                    "sec-fetch-site" if sec_fetch_site.as_deref() != Some("cross-site") => {
                        sec_fetch_site = Some(val.to_ascii_lowercase());
                    }
                    "content-type" => content_type = Some(val.to_string()),
                    _ => {}
                }
            }
            Err(msg) => return ParseOutcome::BadRequest(400, "Bad Request", msg),
        }
    }

    if !saw_header_end {
        return ParseOutcome::BadRequest(
            431,
            "Request Header Fields Too Large",
            "too many headers".into(),
        );
    }
    if is_chunked && content_length.is_some() {
        return ParseOutcome::BadRequest(
            400,
            "Bad Request",
            "Conflicting Transfer-Encoding and Content-Length headers".into(),
        );
    }
    if version.eq_ignore_ascii_case("HTTP/1.1") && host.as_deref().is_none_or(str::is_empty) {
        return ParseOutcome::BadRequest(
            400,
            "Bad Request",
            "Missing Host header in HTTP/1.1 request".into(),
        );
    }

    let body = if is_chunked {
        match read_chunked_body(reader) {
            Ok(b) => b,
            Err(msg) => return ParseOutcome::BadRequest(400, "Bad Request", msg),
        }
    } else if let Some(len) = content_length.filter(|&n| n > 0) {
        let mut buf = vec![0u8; len];
        if let Err(e) = reader.read_exact(&mut buf) {
            return ParseOutcome::BadRequest(400, "Bad Request", format!("Incomplete request body: {e}"));
        }
        buf
    } else {
        Vec::new()
    };

    let close_after = match conn_hdr.as_deref() {
        Some(v) if v.contains("close") => true,
        Some(v) if v.contains("keep-alive") => false,
        _ => version.eq_ignore_ascii_case("HTTP/1.0"),
    };

    ParseOutcome::Request(HttpRequest {
        method,
        path,
        host,
        origin,
        sec_fetch_site,
        content_type,
        body,
        close_after,
    })
}

#[derive(Debug, Clone, Default)]
pub struct SecurityPolicy {
    bind_hosts: Vec<String>,
    allowed_hosts: Vec<String>,
    allowed_origins: Vec<String>,
}

impl SecurityPolicy {
    pub fn from_config(bind_host: &str, extra_origins: &[String]) -> Self {
        let mut policy = Self::default();
        let t = bind_host.trim();
        if !(t.is_empty() || matches!(t, "0.0.0.0" | "::" | "[::]" | "::1") || is_loopback_host(t)) {
            let norm = if t.contains(':') && !t.starts_with('[') { format!("[{t}]") } else { t.to_ascii_lowercase() };
            policy.bind_hosts.push(norm.clone());
            policy.allowed_hosts.push(norm);
        }
        for raw in extra_origins {
            if let Some(norm) = normalize_origin(raw) {
                if let Some((host_name, _)) = norm
                    .strip_prefix("http://")
                    .or_else(|| norm.strip_prefix("https://"))
                    .and_then(split_host_and_port)
                {
                    let lower = host_name.to_ascii_lowercase();
                    if !policy.allowed_hosts.contains(&lower) {
                        policy.allowed_hosts.push(lower);
                    }
                }
                if !policy.allowed_origins.contains(&norm) {
                    policy.allowed_origins.push(norm);
                }
            }
        }
        policy
    }

    pub fn is_allowed_host(&self, host: &str) -> bool {
        is_loopback_host(host)
            || split_host_and_port(host)
                .is_some_and(|(name, _)| self.allowed_hosts.iter().any(|a| a.eq_ignore_ascii_case(name)))
    }

    pub fn is_allowed_origin(&self, origin: &str) -> bool {
        is_loopback_origin(origin)
            || normalize_origin(origin).is_some_and(|norm| {
                self.allowed_origins.contains(&norm)
                    || norm.strip_prefix("http://").and_then(split_host_and_port).is_some_and(|(n, _)| self.bind_hosts.iter().any(|b| b.eq_ignore_ascii_case(n)))
            })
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
        let (name, rest) = (&host[..=end], &host[end + 1..]);
        return if rest.is_empty() {
            Some((name, None))
        } else {
            rest.strip_prefix(':').filter(|p| is_valid_port(p)).map(|p| (name, Some(p)))
        };
    }
    match host.rsplit_once(':') {
        Some((n, p)) if !n.contains(':') => (!n.is_empty() && is_valid_port(p)).then_some((n, Some(p))),
        Some(_) => None,
        None => Some((host, None)),
    }
}

fn normalize_origin(origin: &str) -> Option<String> {
    let origin = origin.trim().trim_end_matches('/');
    let (scheme, rest) = if origin.as_bytes().get(..7).is_some_and(|p| p.eq_ignore_ascii_case(b"http://")) {
        ("http://", &origin[7..])
    } else if origin.as_bytes().get(..8).is_some_and(|p| p.eq_ignore_ascii_case(b"https://")) {
        ("https://", &origin[8..])
    } else {
        return None;
    };
    let (name, port) = split_host_and_port(rest)?;
    let lower = name.to_ascii_lowercase();
    Some(port.map_or_else(|| format!("{scheme}{lower}"), |p| format!("{scheme}{lower}:{p}")))
}

fn is_loopback_host(host: &str) -> bool {
    split_host_and_port(host)
        .is_some_and(|(n, _)| n == "[::1]" || n.eq_ignore_ascii_case("localhost") || n == "127.0.0.1")
}

pub fn is_loopback_origin(origin: &str) -> bool {
    let origin = origin.trim();
    origin.as_bytes().get(..7).is_some_and(|p| p.eq_ignore_ascii_case(b"http://")) && is_loopback_host(&origin[7..])
}

fn is_json_content_type(content_type: &str) -> bool {
    let mime = content_type.split(';').next().unwrap_or("").trim();
    mime.eq_ignore_ascii_case("application/json")
}

fn post_api_allows_empty_body(path: &str) -> bool {
    matches!(
        path,
        "/api/reload" | "/api/config/reset" | "/api/poll_refined" | "/api/reset" | "/api/habits/clear"
    )
}

pub fn cors_origin_for_request<'a>(req: &'a HttpRequest, policy: &SecurityPolicy) -> Option<&'a str> {
    req.origin.as_deref().map(str::trim).filter(|o| policy.is_allowed_origin(o))
}

pub fn validate_request_security(req: &HttpRequest, policy: &SecurityPolicy) -> Option<HttpResponse> {
    if req.host.as_deref().is_some_and(|h| !policy.is_allowed_host(h)) {
        return Some(HttpResponse::error(403, "Forbidden", "Forbidden non-loopback Host header"));
    }
    let is_api = req.path == "/api" || req.path.starts_with("/api/");
    let is_non_safe_method = !matches!(req.method.as_str(), "GET" | "HEAD");
    let is_sensitive = is_api || is_non_safe_method;
    if is_sensitive
        && req.sec_fetch_site.as_deref().is_some_and(|s| s.eq_ignore_ascii_case("cross-site"))
    {
        return Some(HttpResponse::error(403, "Forbidden", "Forbidden cross-site request"));
    }
    if is_sensitive && req.origin.as_deref().is_some_and(|o| !policy.is_allowed_origin(o)) {
        return Some(HttpResponse::error(403, "Forbidden", "Forbidden cross-origin request"));
    }
    if req.method == "POST" {
        let has_body = !req.body.iter().all(u8::is_ascii_whitespace);
        let body_required = is_api && !post_api_allows_empty_body(&req.path);
        let needs_json_ct =
            req.content_type.is_some() || (is_api && (has_body || !req.body.is_empty() || body_required));
        if needs_json_ct && !req.content_type.as_deref().is_some_and(is_json_content_type) {
            return Some(HttpResponse::error(
                415,
                "Unsupported Media Type",
                "Unsupported Content-Type for POST endpoint; expected application/json",
            ));
        }
    }
    None
}

pub fn write_http_response<W: Write>(
    writer: &mut W,
    resp: &HttpResponse,
    allowed_origin: Option<&str>,
    close_after: bool,
) -> std::io::Result<()> {
    let conn_val = if close_after { "close" } else { "keep-alive" };
    let cors = match allowed_origin {
        Some(origin) => format!(
            "Access-Control-Allow-Origin: {origin}\r\nAccess-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type\r\nVary: Origin\r\n"
        ),
        None => "Vary: Origin\r\n".to_string(),
    };
    let header = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\n{}Cache-Control: no-store\r\nConnection: {}\r\n\r\n",
        resp.status, resp.reason, resp.content_type, resp.body.len(), cors, conn_val
    );
    writer.write_all(header.as_bytes())?;
    if !resp.body.is_empty() {
        writer.write_all(&resp.body)?;
    }
    writer.flush()
}

pub fn serve_http_loop<S, F>(listener: TcpListener, state: Arc<S>, security_of: fn(&S) -> &SecurityPolicy, router: F)
where
    S: Send + Sync + 'static,
    F: Fn(&S, &HttpRequest) -> HttpResponse + Send + Sync + 'static,
{
    let router = Arc::new(router);
    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                let (st, rt) = (Arc::clone(&state), Arc::clone(&router));
                if let Err(err) = thread::Builder::new()
                    .name("tiger-http-conn".to_string())
                    .spawn(move || {
                        let _ = stream.set_nodelay(true);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
                        let _ = stream.set_write_timeout(Some(Duration::from_secs(15)));
                        let Ok(mut writer) = stream.try_clone() else { return };
                        let mut reader = BufReader::with_capacity(16 * 1024, stream);
                        loop {
                            match parse_http_request(&mut reader) {
                                ParseOutcome::Closed => break,
                                ParseOutcome::BadRequest(status, reason, msg) => {
                                    let _ = write_http_response(
                                        &mut writer,
                                        &HttpResponse::error(status, reason, &msg),
                                        None,
                                        true,
                                    );
                                    break;
                                }
                                ParseOutcome::Request(req) => {
                                    let close = req.close_after;
                                    let resp = rt(&st, &req);
                                    let origin = (resp.status != 403 && resp.status != 415)
                                        .then(|| cors_origin_for_request(&req, security_of(&st)))
                                        .flatten();
                                    if write_http_response(&mut writer, &resp, origin, close).is_err()
                                        || close
                                    {
                                        break;
                                    }
                                }
                            }
                        }
                    })
                {
                    eprintln!("[tiger-server] Failed to spawn HTTP worker thread: {err}");
                }
            }
            Err(err) => eprintln!("[tiger-server] HTTP accept error: {err}"),
        }
    }
}

pub fn format_bind_addr(host: &str, port: u16) -> String {
    let host = host.trim();
    if host.contains(':') && !host.starts_with('[') { format!("[{host}]:{port}") } else { format!("{host}:{port}") }
}

pub fn locate_data_dir(explicit: Option<PathBuf>) -> PathBuf {
    if let Some(dir) = explicit { return dir; }
    let mut candidates: Vec<PathBuf> = ["./data", "../data", "../../data"]
        .into_iter()
        .map(PathBuf::from)
        .chain(std::iter::once(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data")))
        .collect();
    if let Some(d) = env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)) {
        candidates.extend(["data", "../data", "../../data", "../../../data"].map(|r| d.join(r)));
    }
    candidates.into_iter().find(|c| c.is_dir()).unwrap_or_else(|| PathBuf::from("./data"))
}

pub fn locate_user_data_dir(explicit: Option<PathBuf>, data_dir: &Path) -> Option<PathBuf> {
    if let Some(dir) = explicit { return Some(dir); }
    let env_sub = |k: &str, sub: &str| env::var(k).ok().filter(|s| !s.trim().is_empty()).map(|s| PathBuf::from(s.trim()).join(sub));
    #[cfg(windows)]
    { env_sub("LOCALAPPDATA", "tiger-mixed-ime").or_else(|| is_dir_writable(data_dir).then(|| data_dir.to_path_buf())) }
    #[cfg(not(windows))]
    { is_dir_writable(data_dir).then(|| data_dir.to_path_buf()).or_else(|| env_sub("XDG_DATA_HOME", "tiger-mixed-ime")).or_else(|| env_sub("HOME", ".local/share/tiger-mixed-ime")) }
}

pub fn is_dir_writable(dir: &Path) -> bool {
    let probe = dir.join(format!(".tiger-write-probe-{}", std::process::id()));
    fs::OpenOptions::new().write(true).create_new(true).open(&probe).map(|_| { let _ = fs::remove_file(&probe); true }).unwrap_or(false)
}

pub fn take_flag_val(args: &[String], i: &mut usize, long: &str, short: Option<&str>) -> Result<Option<String>, String> {
    let arg = args[*i].as_str();
    if arg == long || short == Some(arg) {
        *i += 1;
        return args.get(*i).cloned().map(Some).ok_or_else(|| format!("Missing value after {long}"));
    }
    Ok(arg.strip_prefix(long).and_then(|r| r.strip_prefix('=')).map(str::to_string))
}

pub struct CommonServerArgs {
    pub host: String,
    pub port: u16,
    pub data_dir: Option<PathBuf>,
    pub user_dir: Option<PathBuf>,
    pub ipc_endpoint: Option<String>,
    pub no_ipc: bool,
    pub no_http: bool,
    pub allowed_origins: Vec<String>,
}

impl CommonServerArgs {
    pub fn from_env() -> Result<Self, String> {
        let host = env::var("HOST").unwrap_or_else(|_| DEFAULT_HOST.to_string());
        let port = match env::var("TIGER_PORT").or_else(|_| env::var("PORT")) {
            Ok(v) if !v.trim().is_empty() => v.trim().parse::<u16>().map_err(|_| format!("Invalid PORT: {v}"))?,
            _ => DEFAULT_PORT,
        };
        let env_path = |k: &str| env::var(k).ok().filter(|s| !s.trim().is_empty()).map(PathBuf::from);
        let allowed_origins = env::var("TIGER_ALLOWED_ORIGINS")
            .ok()
            .map(|v| v.split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).collect())
            .unwrap_or_default();
        Ok(Self {
            host,
            port,
            data_dir: env_path("TIGER_DATA_DIR"),
            user_dir: env_path("TIGER_USER_DATA_DIR"),
            ipc_endpoint: None,
            no_ipc: false,
            no_http: false,
            allowed_origins,
        })
    }

    pub fn consume_arg(&mut self, args: &[String], i: &mut usize, allow_no_http: bool) -> Result<bool, String> {
        if let Some(v) = take_flag_val(args, i, "--port", Some("-p"))? {
            self.port = v.parse::<u16>().map_err(|_| format!("Invalid port value: {v}"))?;
        } else if let Some(v) = take_flag_val(args, i, "--host", None)? {
            self.host = v;
        } else if let Some(v) = take_flag_val(args, i, "--data-dir", Some("-d"))? {
            self.data_dir = Some(PathBuf::from(v));
        } else if let Some(v) = take_flag_val(args, i, "--user-dir", None)? {
            self.user_dir = Some(PathBuf::from(v));
        } else if let Some(v) = take_flag_val(args, i, "--ipc", None)? {
            self.ipc_endpoint = Some(v);
        } else if let Some(v) = take_flag_val(args, i, "--allow-origin", None)? {
            self.allowed_origins.extend(v.split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::to_string));
        } else if args[*i] == "--no-ipc" {
            self.no_ipc = true;
        } else if allow_no_http && args[*i] == "--no-http" {
            self.no_http = true;
        } else {
            return Ok(false);
        }
        Ok(true)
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
            if self.pos >= self.data.len() { return Ok(0); }
            let limit = buf.len().min(self.chunk_size).min(self.data.len() - self.pos);
            buf[..limit].copy_from_slice(&self.data[self.pos..self.pos + limit]);
            self.pos += limit;
            Ok(limit)
        }
    }

    #[test]
    fn parses_body_across_tiny_tcp_chunks_and_keep_alive() {
        let payload = r#"{"sequence":"tupg 'go' ;","reset_first":true,"commit_at_end":false}"#;
        let raw_http = format!(
            "POST /api/batch_keys HTTP/1.1\r\nHost: 127.0.0.1:4399\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{payload}",
            payload.len()
        );
        let mut reader = BufReader::with_capacity(5, SmallChunkReader { data: raw_http.into_bytes(), pos: 0, chunk_size: 3 });
        match parse_http_request(&mut reader) {
            ParseOutcome::Request(req) => assert_eq!((req.method.as_str(), req.path.as_str(), req.body.as_slice(), req.close_after), ("POST", "/api/batch_keys", payload.as_bytes(), false)),
            _ => panic!("Expected valid parsed request"),
        }

        let reqs = concat!(
            "GET /api/init HTTP/1.1\r\nHost: localhost\r\n\r\n",
            "POST /api/reset HTTP/1.1\r\nHost: localhost\r\nContent-Length: 22\r\nConnection: close\r\n\r\n{\"clear_history\":true}"
        );
        let mut ka_reader = BufReader::new(Cursor::new(reqs.as_bytes()));
        match parse_http_request(&mut ka_reader) {
            ParseOutcome::Request(r1) => assert_eq!((r1.method.as_str(), r1.path.as_str(), r1.close_after), ("GET", "/api/init", false)),
            _ => panic!("Expected first request"),
        }
        match parse_http_request(&mut ka_reader) {
            ParseOutcome::Request(r2) => assert_eq!((r2.method.as_str(), r2.path.as_str(), std::str::from_utf8(&r2.body).unwrap(), r2.close_after), ("POST", "/api/reset", "{\"clear_history\":true}", true)),
            _ => panic!("Expected second request"),
        }
    }

    #[test]
    fn enforces_loopback_host_csrf_origin_utf8_and_lan_policy() {
        let policy = SecurityPolicy::default();
        for bad_host in ["evil.com", "localhost.evil.com:4399", "127.0.0.1.evil.com"] {
            let req = HttpRequest { method: "GET".into(), path: "/api/init".into(), host: Some(bad_host.into()), ..Default::default() };
            assert_eq!(validate_request_security(&req, &policy).unwrap().status, 403);
        }
        for ok_host in ["localhost", "127.0.0.1:4399", "[::1]:4399"] {
            let req = HttpRequest { method: "GET".into(), path: "/api/init".into(), host: Some(ok_host.into()), ..Default::default() };
            assert!(validate_request_security(&req, &policy).is_none());
        }

        for (method, path) in [("POST", "/api/reset"), ("PUT", "/api/config"), ("GET", "/api/sync/export"), ("GET", "/api/user_store"), ("GET", "/api/init"), ("GET", "/api/status")] {
            for bad_origin in ["https://evil.com", "http://evil.com:4399", "null", "虎虎虎", "http://虎虎虎"] {
                let req = HttpRequest { method: method.into(), path: path.into(), host: Some("127.0.0.1:4399".into()), origin: Some(bad_origin.into()), ..Default::default() };
                assert_eq!(validate_request_security(&req, &policy).unwrap().status, 403);
            }
            let xsite = HttpRequest { method: method.into(), path: path.into(), host: Some("127.0.0.1:4399".into()), sec_fetch_site: Some("cross-site".into()), ..Default::default() };
            assert_eq!(validate_request_security(&xsite, &policy).unwrap().status, 403);
        }
        assert!(!is_loopback_origin("虎虎虎") && !is_loopback_origin("http://虎虎虎"));

        for bad_ct in ["text/plain", "text/plain; charset=utf-8", "application/x-www-form-urlencoded", "multipart/form-data; boundary=----abc"] {
            let req = HttpRequest { method: "POST".into(), path: "/api/reset".into(), host: Some("127.0.0.1:4399".into()), content_type: Some(bad_ct.into()), ..Default::default() };
            assert_eq!(validate_request_security(&req, &policy).unwrap().status, 415);
        }

        let ok_post = HttpRequest {
            method: "POST".into(),
            path: "/api/reset".into(),
            host: Some("127.0.0.1:4399".into()),
            origin: Some("http://localhost:4399".into()),
            content_type: Some("application/json; charset=utf-8".into()),
            ..Default::default()
        };
        assert!(validate_request_security(&ok_post, &policy).is_none());

        let resp = HttpResponse::json(200, "OK", &json!({"ok": true}));
        let mut wire = Vec::new();
        write_http_response(&mut wire, &resp, cors_origin_for_request(&ok_post, &policy), true).unwrap();
        let wire_str = String::from_utf8(wire).unwrap();
        assert!(!wire_str.contains("Access-Control-Allow-Origin: *") && wire_str.contains("Access-Control-Allow-Origin: http://localhost:4399\r\n"));

        let mut wire_no_origin = Vec::new();
        write_http_response(&mut wire_no_origin, &resp, None, true).unwrap();
        assert!(!String::from_utf8(wire_no_origin).unwrap().contains("Access-Control-Allow-Origin:"));

        let dup = "POST /api/reset HTTP/1.1\r\nHost: 127.0.0.1:4399\r\nOrigin: http://127.0.0.1:4399\r\nOrigin: https://evil.com\r\nContent-Length: 2\r\n\r\n{}";
        match parse_http_request(&mut BufReader::new(Cursor::new(dup.as_bytes()))) {
            ParseOutcome::BadRequest(400, _, msg) => assert!(msg.contains("Duplicate Origin")),
            _ => panic!("expected 400 on duplicate Origin"),
        }

        let lan = SecurityPolicy::from_config("192.168.1.50", &["https://p0ny.getbb.app".to_string()]);
        for (h, o) in [("192.168.1.50:4399", "http://192.168.1.50:4399"), ("p0ny.getbb.app", "https://p0ny.getbb.app")] {
            let r = HttpRequest { method: "POST".into(), path: "/api/reset".into(), host: Some(h.into()), origin: Some(o.into()), content_type: Some("application/json".into()), ..Default::default() };
            assert!(validate_request_security(&r, &lan).is_none());
            assert_eq!(cors_origin_for_request(&r, &lan), Some(o));
        }
        let unlisted = HttpRequest { method: "POST".into(), path: "/api/reset".into(), host: Some("192.168.1.50:4399".into()), origin: Some("https://evil.com".into()), ..Default::default() };
        assert_eq!(validate_request_security(&unlisted, &lan).unwrap().status, 403);
        assert_eq!((format_bind_addr("::1", 4399).as_str(), format_bind_addr("[::1]", 4399).as_str(), format_bind_addr("127.0.0.1", 4399).as_str()), ("[::1]:4399", "[::1]:4399", "127.0.0.1:4399"));

        // All /api/* endpoints are sensitive even for GET, and POST /api/* enforces positive application/json allowlist.
        let xsite_packs = HttpRequest { method: "GET".into(), path: "/api/packs".into(), host: Some("127.0.0.1:4399".into()), sec_fetch_site: Some("cross-site".into()), ..Default::default() };
        assert_eq!(validate_request_security(&xsite_packs, &policy).unwrap().status, 403);
        let blob_no_ct = HttpRequest { method: "POST".into(), path: "/api/config".into(), host: Some("127.0.0.1:4399".into()), body: b"{}".to_vec(), content_type: None, ..Default::default() };
        assert_eq!(validate_request_security(&blob_no_ct, &policy).unwrap().status, 415);
        let octet_ct = HttpRequest { method: "POST".into(), path: "/api/reset".into(), host: Some("127.0.0.1:4399".into()), body: b"{}".to_vec(), content_type: Some("application/octet-stream".into()), ..Default::default() };
        assert_eq!(validate_request_security(&octet_ct, &policy).unwrap().status, 415);
    }

    #[test]
    fn rejects_header_overflow_431_conflicting_framing_and_malformed_chunked_bodies() {
        struct FailingFirstRead;
        impl Read for FailingFirstRead {
            fn read(&mut self, _buf: &mut [u8]) -> std::io::Result<usize> {
                Err(std::io::Error::new(std::io::ErrorKind::BrokenPipe, "closed"))
            }
        }
        assert!(matches!(
            parse_http_request(&mut BufReader::new(FailingFirstRead)),
            ParseOutcome::Closed
        ));

        // >= 128 headers -> 431 Request Header Fields Too Large
        let mut too_many = String::from("GET /api/init HTTP/1.1\r\nHost: localhost\r\n");
        for idx in 0..127 {
            too_many.push_str(&format!("X-Extra-{idx}: val\r\n"));
        }
        too_many.push_str("\r\n");
        match parse_http_request(&mut BufReader::new(Cursor::new(too_many.into_bytes()))) {
            ParseOutcome::BadRequest(431, reason, msg) => {
                assert_eq!(reason, "Request Header Fields Too Large");
                assert!(msg.contains("too many headers"));
            }
            _ => panic!("expected 431 for >= 128 headers"),
        }

        // Missing Host on HTTP/1.1 -> 400
        let no_host = b"GET /api/init HTTP/1.1\r\nAccept: */*\r\n\r\n";
        assert!(matches!(
            parse_http_request(&mut BufReader::new(Cursor::new(&no_host[..]))),
            ParseOutcome::BadRequest(400, _, _)
        ));

        // Conflicting Transfer-Encoding + Content-Length (both orders), duplicate differing CL, unknown TE -> 400
        for bad_hdrs in [
            "POST /api/reset HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nContent-Length: 2\r\n\r\n2\r\n{}\r\n0\r\n\r\n",
            "POST /api/reset HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n",
            "POST /api/reset HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nContent-Length: 4\r\n\r\n{}",
            "POST /api/reset HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: gzip\r\n\r\n",
        ] {
            match parse_http_request(&mut BufReader::new(Cursor::new(bad_hdrs.as_bytes()))) {
                ParseOutcome::BadRequest(400, _, _) => {}
                _ => panic!("expected 400 for malformed framing headers: {bad_hdrs}"),
            }
        }

        // Valid chunked body succeeds
        let good_chunked = concat!(
            "POST /api/reset HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n",
            "7;ext=1\r\n{\"clear\r\n",
            "f\r\n_history\":true}\r\n",
            "0\r\nX-Trailer: ok\r\n\r\n"
        );
        match parse_http_request(&mut BufReader::new(Cursor::new(good_chunked.as_bytes()))) {
            ParseOutcome::Request(req) => assert_eq!(req.body, b"{\"clear_history\":true}"),
            _ => panic!("expected valid chunked request"),
        }

        // Truncated/malformed chunked bodies -> 400
        for bad_chunked in [
            "POST /api/reset HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n5\r\n{}",
            "POST /api/reset HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}GARBAGE\r\n0\r\n\r\n",
            "POST /api/reset HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n",
            "POST /api/reset HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\nX-Trailer: unclosed",
            "POST /api/reset HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n\r\n",
        ] {
            match parse_http_request(&mut BufReader::new(Cursor::new(bad_chunked.as_bytes()))) {
                ParseOutcome::BadRequest(400, _, _) => {}
                _ => panic!("expected 400 for malformed chunked body: {bad_chunked}"),
            }
        }
    }
}
