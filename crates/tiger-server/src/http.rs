use std::env;
use std::fs;
use std::io::{Cursor, Read};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;

use serde::de::DeserializeOwned;
use serde::Serialize;
use serde_json::json;
use tiny_http::{HTTPVersion, Header, Request, Response, Server, StatusCode};

pub const DEFAULT_HOST: &str = "127.0.0.1";
pub const DEFAULT_PORT: u16 = 4399;
const MAX_HEADER_LINES: usize = 128;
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
}

pub struct HttpResponse {
    pub status: u16,
    pub content_type: &'static str,
    pub body: Vec<u8>,
}

impl HttpResponse {
    pub fn json<T: Serialize>(status: u16, _reason: &'static str, payload: &T) -> Self {
        serde_json::to_vec(payload).map_or_else(
            |e| Self::error(500, "Internal Server Error", &format!("JSON serialization failed: {e}")),
            |body| Self { status, content_type: "application/json; charset=utf-8", body },
        )
    }
    pub fn html(body: impl Into<Vec<u8>>) -> Self {
        Self { status: 200, content_type: "text/html; charset=utf-8", body: body.into() }
    }
    pub fn bytes(content_type: &'static str, body: impl Into<Vec<u8>>) -> Self {
        Self { status: 200, content_type, body: body.into() }
    }
    pub fn no_content() -> Self {
        Self { status: 204, content_type: "text/plain; charset=utf-8", body: Vec::new() }
    }
    pub fn error(status: u16, _reason: &'static str, message: &str) -> Self {
        let body = serde_json::to_vec(&json!({ "error": message })).unwrap_or_else(|_| b"{\"error\":\"internal error\"}".to_vec());
        Self { status, content_type: "application/json; charset=utf-8", body }
    }
}

pub fn parse_json<T: DeserializeOwned>(body: &[u8], label: &str) -> Result<T, HttpResponse> {
    serde_json::from_slice(body)
        .map_err(|e| HttpResponse::error(400, "Bad Request", &format!("Invalid {label} JSON: {e}")))
}

pub fn parse_json_or_default<T: DeserializeOwned + Default>(body: &[u8], label: &str) -> Result<T, HttpResponse> {
    if body.iter().all(u8::is_ascii_whitespace) { Ok(T::default()) } else { parse_json(body, label) }
}

fn convert_request(req: &mut Request) -> Result<HttpRequest, HttpResponse> {
    if req.headers().len() >= MAX_HEADER_LINES {
        return Err(HttpResponse::error(
            431,
            "Request Header Fields Too Large",
            "too many headers",
        ));
    }

    let method = req.method().as_str().to_ascii_uppercase();
    let path = req.url().split('?').next().unwrap_or("/").to_string();

    let (mut host, mut origin, mut sec_fetch_site, mut content_type) = (None, None, None, None);
    for header in req.headers() {
        let name = header.field.as_str().as_str();
        let val = header.value.as_str().trim();
        if name.eq_ignore_ascii_case("host") {
            if host.is_some() {
                return Err(HttpResponse::error(400, "Bad Request", "Duplicate Host header"));
            }
            host = Some(val.to_string());
        } else if name.eq_ignore_ascii_case("origin") {
            if origin.is_some() {
                return Err(HttpResponse::error(400, "Bad Request", "Duplicate Origin header"));
            }
            origin = Some(val.to_string());
        } else if name.eq_ignore_ascii_case("sec-fetch-site") {
            if sec_fetch_site.as_deref() != Some("cross-site") {
                sec_fetch_site = Some(val.to_ascii_lowercase());
            }
        } else if name.eq_ignore_ascii_case("content-type") {
            content_type = Some(val.to_string());
        }
    }

    if req.http_version() == &HTTPVersion(1, 1) && host.as_deref().is_none_or(str::is_empty) {
        return Err(HttpResponse::error(
            400,
            "Bad Request",
            "Missing Host header in HTTP/1.1 request",
        ));
    }

    if req.body_length().is_some_and(|len| len > MAX_BODY_BYTES) {
        return Err(HttpResponse::error(413, "Payload Too Large", "Body too large"));
    }

    let mut body = Vec::new();
    if let Err(err) = req
        .as_reader()
        .take((MAX_BODY_BYTES + 1) as u64)
        .read_to_end(&mut body)
    {
        return Err(HttpResponse::error(
            400,
            "Bad Request",
            &format!("Incomplete request body: {err}"),
        ));
    }
    if body.len() > MAX_BODY_BYTES {
        return Err(HttpResponse::error(413, "Payload Too Large", "Body too large"));
    }

    Ok(HttpRequest {
        method,
        path,
        host,
        origin,
        sec_fetch_site,
        content_type,
        body,
    })
}

fn build_tiny_response(resp: HttpResponse, allowed_origin: Option<&str>) -> Response<Cursor<Vec<u8>>> {
    let mut tiny_resp = Response::from_data(resp.body).with_status_code(StatusCode(resp.status));
    for (k, v) in [
        ("Content-Type", resp.content_type),
        ("Cache-Control", "no-store"),
        ("Vary", "Origin"),
    ] {
        if let Ok(h) = Header::from_bytes(k, v) {
            tiny_resp.add_header(h);
        }
    }
    if let Some(origin) = allowed_origin {
        for (k, v) in [
            ("Access-Control-Allow-Origin", origin),
            ("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS"),
            ("Access-Control-Allow-Headers", "Content-Type"),
        ] {
            if let Ok(h) = Header::from_bytes(k, v) {
                tiny_resp.add_header(h);
            }
        }
    }
    tiny_resp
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

pub fn serve_http_loop<S, F>(listener: TcpListener, state: Arc<S>, security_of: fn(&S) -> &SecurityPolicy, router: F)
where
    S: Send + Sync + 'static,
    F: Fn(&S, &HttpRequest) -> HttpResponse + Send + Sync + 'static,
{
    let server = match Server::from_listener(listener, None) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("[tiger-server] Failed to start HTTP server: {err}");
            return;
        }
    };
    let router = Arc::new(router);
    for mut tiny_req in server.incoming_requests() {
        let (st, rt) = (Arc::clone(&state), Arc::clone(&router));
        if let Err(err) = thread::Builder::new()
            .name("tiger-http-conn".to_string())
            .spawn(move || {
                let (resp, origin) = match convert_request(&mut tiny_req) {
                    Ok(req) => {
                        let resp = rt(&st, &req);
                        let origin = (resp.status != 403 && resp.status != 415)
                            .then(|| cors_origin_for_request(&req, security_of(&st)).map(str::to_string))
                            .flatten();
                        (resp, origin)
                    }
                    Err(err_resp) => (err_resp, None),
                };
                let _ = tiny_req.respond(build_tiny_response(resp, origin.as_deref()));
            })
        {
            eprintln!("[tiger-server] Failed to spawn HTTP worker thread: {err}");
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
    use std::io::Write;
    use std::net::TcpStream;
    use std::time::Duration;

    fn spawn_test_server(
        policy: SecurityPolicy,
        handler: impl Fn(&HttpRequest) -> HttpResponse + Send + Sync + 'static,
    ) -> (std::net::SocketAddr, Arc<Server>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let addr = listener.local_addr().expect("local_addr");
        let server = Arc::new(Server::from_listener(listener, None).expect("tiny_http server"));
        let server_clone = Arc::clone(&server);
        let handler = Arc::new(handler);
        let policy = Arc::new(policy);
        thread::spawn(move || {
            for mut tiny_req in server_clone.incoming_requests() {
                let (resp, origin) = match convert_request(&mut tiny_req) {
                    Ok(req) => {
                        let resp = handler(&req);
                        let origin = (resp.status != 403 && resp.status != 415)
                            .then(|| cors_origin_for_request(&req, &policy).map(str::to_string))
                            .flatten();
                        (resp, origin)
                    }
                    Err(err_resp) => (err_resp, None),
                };
                let _ = tiny_req.respond(build_tiny_response(resp, origin.as_deref()));
            }
        });
        (addr, server)
    }

    fn send_raw_http(addr: std::net::SocketAddr, raw: &[u8]) -> String {
        let mut stream = TcpStream::connect(addr).expect("connect");
        stream.set_read_timeout(Some(Duration::from_secs(5))).expect("timeout");
        stream.write_all(raw).expect("write");
        let mut out = String::new();
        let _ = stream.read_to_string(&mut out);
        out
    }

    #[test]
    fn tiny_http_handles_chunked_keep_alive_cors_and_header_guards() {
        let policy = SecurityPolicy::default();
        let policy_h = policy.clone();
        let (addr, server) = spawn_test_server(policy, move |req| {
            if let Some(denied) = validate_request_security(req, &policy_h) {
                return denied;
            }
            HttpResponse::json(
                200,
                "OK",
                &json!({
                    "method": req.method,
                    "path": req.path,
                    "body": String::from_utf8_lossy(&req.body),
                }),
            )
        });

        // 1. Loopback Origin echoed verbatim (never `*`)
        let raw_ok = concat!(
            "POST /api/reset HTTP/1.1\r\n",
            "Host: 127.0.0.1:4399\r\n",
            "Origin: http://localhost:4399\r\n",
            "Content-Type: application/json; charset=utf-8\r\n",
            "Content-Length: 23\r\n",
            "Connection: close\r\n\r\n",
            "{\"clear_history\":false}"
        );
        let resp_ok = send_raw_http(addr, raw_ok.as_bytes());
        assert!(resp_ok.starts_with("HTTP/1.1 200"), "{resp_ok}");
        assert!(!resp_ok.contains("Access-Control-Allow-Origin: *"));
        assert!(resp_ok.contains("Access-Control-Allow-Origin: http://localhost:4399\r\n"));

        // 2. Same-origin / no Origin header -> no Access-Control-Allow-Origin header
        let raw_no_origin = "GET /api/init HTTP/1.1\r\nHost: 127.0.0.1:4399\r\nConnection: close\r\n\r\n";
        let resp_no_origin = send_raw_http(addr, raw_no_origin.as_bytes());
        assert!(resp_no_origin.starts_with("HTTP/1.1 200"));
        assert!(!resp_no_origin.contains("Access-Control-Allow-Origin:"));

        // 3. Duplicate Origin header -> 400 Bad Request
        let raw_dup = concat!(
            "POST /api/reset HTTP/1.1\r\n",
            "Host: 127.0.0.1:4399\r\n",
            "Origin: http://127.0.0.1:4399\r\n",
            "Origin: https://evil.com\r\n",
            "Content-Length: 2\r\n",
            "Connection: close\r\n\r\n{}"
        );
        let resp_dup = send_raw_http(addr, raw_dup.as_bytes());
        assert!(resp_dup.starts_with("HTTP/1.1 400"), "{resp_dup}");
        assert!(resp_dup.contains("Duplicate Origin"));

        // 4. Missing Host on HTTP/1.1 -> 400
        let resp_no_host = send_raw_http(addr, b"GET /api/init HTTP/1.1\r\nAccept: */*\r\nConnection: close\r\n\r\n");
        assert!(resp_no_host.starts_with("HTTP/1.1 400"), "{resp_no_host}");

        // 5. >= 128 headers -> 431 Request Header Fields Too Large
        let mut too_many = String::from("GET /api/init HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
        for idx in 0..127 {
            too_many.push_str(&format!("X-Extra-{idx}: val\r\n"));
        }
        too_many.push_str("\r\n");
        let resp_431 = send_raw_http(addr, too_many.as_bytes());
        assert!(resp_431.starts_with("HTTP/1.1 431"), "{resp_431}");

        // 6. Valid chunked body succeeds
        let good_chunked = concat!(
            "POST /api/reset HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
            "7\r\n{\"clear\r\n",
            "f\r\n_history\":true}\r\n",
            "0\r\n\r\n"
        );
        let resp_chunked = send_raw_http(addr, good_chunked.as_bytes());
        assert!(resp_chunked.starts_with("HTTP/1.1 200"), "{resp_chunked}");
        assert!(resp_chunked.contains("_history"));

        // 7. Keep-alive multiple requests on a single TCP connection
        let two_reqs = concat!(
            "GET /api/init HTTP/1.1\r\nHost: localhost\r\n\r\n",
            "POST /api/reset HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 22\r\nConnection: close\r\n\r\n{\"clear_history\":true}"
        );
        let resp_ka = send_raw_http(addr, two_reqs.as_bytes());
        assert!(resp_ka.contains("\"/api/init\""), "{resp_ka}");
        assert!(resp_ka.contains("\"/api/reset\""), "{resp_ka}");

        server.unblock();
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
        assert_eq!(cors_origin_for_request(&ok_post, &policy), Some("http://localhost:4399"));
        assert_eq!(cors_origin_for_request(&HttpRequest::default(), &policy), None);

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
}
