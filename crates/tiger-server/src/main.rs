#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::Deserialize;
use serde_json::{json, Value};
use tiger_core::{AsyncEngineHost, Engine, ModelSelection};
use tiger_server::http::{
    format_bind_addr, locate_data_dir, locate_user_data_dir, parse_json, parse_json_or_default,
    serve_http_loop, take_flag_val, validate_request_security, CommonServerArgs, HttpRequest,
    HttpResponse, SecurityPolicy,
};
use tiger_server::routes;
use tiger_types::{
    map_sequence_char, AckRefinedRequest, AckRefinedResponse, BatchKeysRequest, BatchKeysResponse,
    InitResponse, InputScheme, KeyAction, LookupRequest, LookupResponse, PollRefinedRequest,
    PollRefinedResponse, ResetRequest,
};

#[derive(Deserialize)]
struct KeyRequestPayload {
    #[serde(flatten)]
    action: KeyAction,
    #[serde(default)]
    ack_refined_revision: Option<u64>,
}

const EMBEDDED_INDEX_HTML: &str = include_str!("../static/index.html");

const DEMO_FIVEGRAM_CANDIDATES: &[&str] = &[
    "tiger-fivegram-tgrlm06-21m.bin",
    "tiger-fivegram-tgrlm06-25m.bin",
    "tiger-fivegram-tgrlm06-max.bin",
    "tiger-fivegram-trie25m.bin",
    "tiger-fivegram-trie35m.bin",
    "tiger-fivegram-trie48m.bin",
    "tiger-fivegram-trie98m.bin",
    "tiger-fivegram-trie135m.bin",
    "sentence-fivegram-mobile.bin",
];
const DEMO_NEURAL_CANDIDATES: &[&str] = &[
    "tiger-qwen3-tgrnn03-10l.tgrnn",
    "tiger-qwen3-tgrnn03-12l.tgrnn",
    "tiger-qwen3-tgrnn03-20l.tgrnn",
    "tiger-qwen-bpe-8l-v3.tgrnn",
    "tiger-qwen-bpe-10l.tgrnn",
    "tiger-qwen-bpe-8l.tgrnn",
    "tiger-qwen3-16l-768.tgrnn",
    "tiger-qwen3-0.6b-16l.tgrnn",
    "tiger-qwen3-0.6b-28l.tgrnn",
    "tiger-micro-6l.tgrnn",
    "tiger-micro-4l.tgrnn",
];

struct AppState {
    host: Arc<AsyncEngineHost>,
    sandbox_session_id: u64,
    data_dir: PathBuf,
    security: SecurityPolicy,
    static_index_candidates: Vec<PathBuf>,
}

struct CliArgs {
    common: CommonServerArgs,
    fivegram_path: Option<PathBuf>,
    no_fivegram: bool,
    neural_path: Option<PathBuf>,
    no_neural: bool,
    scheme: Option<InputScheme>,
}

fn parse_cli_args_from(args: Vec<String>) -> Result<CliArgs, String> {
    let mut common = CommonServerArgs::from_env()?;
    let (mut fivegram_path, mut no_fivegram, mut neural_path, mut no_neural, mut scheme) = (None, false, None, false, None);
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--help" || args[i] == "-h" {
            println!("Usage: tiger-sandbox [--host 127.0.0.1] [--port 4399] [--data-dir ./data] [--user-dir <dir>] [--scheme tiger|mohu-zrm] [--fivegram <path> | --no-fivegram] [--neural <path> | --no-neural] [--allow-origin <origin>]");
            std::process::exit(0);
        }
        if !common.consume_arg(&args, &mut i)? {
            if let Some(v) = take_flag_val(&args, &mut i, "--scheme", None)? {
                scheme = Some(
                    InputScheme::parse(&v)
                        .ok_or_else(|| format!("Unknown --scheme '{v}' (expected: tiger | mohu-zrm)"))?,
                );
            } else if let Some(v) = take_flag_val(&args, &mut i, "--fivegram", None)? {
                fivegram_path = Some(PathBuf::from(v));
                no_fivegram = false;
            } else if args[i] == "--no-fivegram" {
                no_fivegram = true;
                fivegram_path = None;
            } else if let Some(v) = take_flag_val(&args, &mut i, "--neural", None)? {
                neural_path = Some(PathBuf::from(v));
                no_neural = false;
            } else if args[i] == "--no-neural" {
                no_neural = true;
                neural_path = None;
            } else {
                return Err(format!("Unknown CLI argument: {}", args[i]));
            }
        }
        i += 1;
    }
    Ok(CliArgs { common, fivegram_path, no_fivegram, neural_path, no_neural, scheme })
}

fn build_static_index_candidates() -> Vec<PathBuf> {
    let mut paths = vec![
        PathBuf::from("./crates/tiger-server/static/index.html"),
        PathBuf::from("./static/index.html"),
        PathBuf::from("../tiger-server/static/index.html"),
        Path::new(env!("CARGO_MANIFEST_DIR")).join("static/index.html"),
    ];
    if let Some(d) = env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)) {
        paths.push(d.join("static/index.html"));
        paths.push(d.join("../../crates/tiger-server/static/index.html"));
    }
    paths
}

fn load_index_html(candidates: &[PathBuf]) -> String {
    candidates
        .iter()
        .filter(|p| p.is_file())
        .find_map(|p| fs::read_to_string(p).ok().filter(|c| !c.trim().is_empty()))
        .unwrap_or_else(|| EMBEDDED_INDEX_HTML.to_string())
}

fn load_demo_scenarios(data_dir: &Path) -> Value {
    fs::read_to_string(data_dir.join("demo_sentences.json"))
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .unwrap_or_else(|| json!([]))
}

fn snap_or_500(snap: Option<tiger_types::SessionSnapshot>) -> HttpResponse {
    match snap {
        Some(s) => HttpResponse::json(200, "OK", &s),
        None => HttpResponse::error(500, "Internal Server Error", "Sandbox session missing"),
    }
}

fn route_request(state: &AppState, req: &HttpRequest) -> HttpResponse {
    if let Some(denied) = validate_request_security(req, &state.security) {
        return denied;
    }
    if req.method == "OPTIONS" {
        return HttpResponse::no_content();
    }
    let sid = state.sandbox_session_id;
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/") | ("GET", "/index.html") => HttpResponse::html(load_index_html(&state.static_index_candidates)),
        ("GET", "/api/init") => match state.host.snapshot(sid) {
            Some(snapshot) => HttpResponse::json(
                200,
                "OK",
                &InitResponse {
                    stats: state.host.engine().stats(),
                    snapshot,
                    scenarios: load_demo_scenarios(&state.data_dir),
                    user_store: state.host.engine().user_store_summary(),
                },
            ),
            None => HttpResponse::error(500, "Internal Server Error", "Sandbox session missing"),
        },
        ("POST", "/api/key") => match parse_json::<KeyRequestPayload>(&req.body, "KeyAction") {
            Ok(payload) => {
                if let Some(ack_rev) = payload.ack_refined_revision {
                    let _ = state.host.ack_refined(sid, ack_rev);
                }
                snap_or_500(state.host.process_key(sid, payload.action, false))
            }
            Err(resp) => resp,
        },
        ("POST", "/api/key_fast") => match parse_json::<KeyRequestPayload>(&req.body, "KeyAction") {
            Ok(payload) => {
                if let Some(ack_rev) = payload.ack_refined_revision {
                    let _ = state.host.ack_refined(sid, ack_rev);
                }
                snap_or_500(state.host.process_key_fast(sid, payload.action, false))
            }
            Err(resp) => resp,
        },
        ("POST", "/api/poll_refined") => match parse_json_or_default::<PollRefinedRequest>(&req.body, "poll_refined") {
            Ok(r) => {
                // Use unacked delivery over HTTP so an in-flight poll response never promotes
                // `CapsuleAux2Hold` before the browser confirms displaying it via `/api/ack_refined`
                // or `ack_refined_revision` on the subsequent keystroke.
                let snapshot = state.host.poll_refined_unacked(sid, r.after_revision);
                HttpResponse::json(200, "OK", &PollRefinedResponse { ready: snapshot.is_some(), snapshot })
            }
            Err(resp) => resp,
        },
        ("POST", "/api/ack_refined") => match parse_json_or_default::<AckRefinedRequest>(&req.body, "ack_refined") {
            Ok(r) => {
                let acked = state.host.ack_refined(sid, r.revision);
                HttpResponse::json(200, "OK", &AckRefinedResponse { acked })
            }
            Err(resp) => resp,
        },
        ("POST", "/api/batch_keys") => match parse_json::<BatchKeysRequest>(&req.body, "batch_keys") {
            Ok(batch) => {
                if batch.reset_first {
                    let _ = state.host.reset_session(sid, false);
                }
                let actions: Vec<KeyAction> = match batch.actions {
                    Some(acts) if !acts.is_empty() => acts,
                    _ => batch.sequence.chars().filter_map(map_sequence_char).collect(),
                };
                let mut steps = Vec::with_capacity(actions.len() + usize::from(batch.commit_at_end));
                let last_idx = actions.len().saturating_sub(1);
                let mut in_amend_mode = !batch.reset_first
                    && state.host.snapshot(sid).is_some_and(|s| {
                        s.amend_ui
                            .as_ref()
                            .is_some_and(|u| u.phase != tiger_types::AmendPhase::Normal)
                    });
                for (idx, action) in actions.into_iter().enumerate() {
                    let is_deterministic_key = in_amend_mode
                        || matches!(
                            action,
                            KeyAction::Space
                                | KeyAction::Enter
                                | KeyAction::SelectCandidate { .. }
                                | KeyAction::Tab
                                | KeyAction::Left
                                | KeyAction::Right
                                | KeyAction::Escape
                                | KeyAction::Backspace
                                | KeyAction::PageNext
                                | KeyAction::PagePrev
                        );
                    let use_fast = (batch.commit_at_end || idx < last_idx) && !is_deterministic_key;
                    let snap_opt = if use_fast {
                        state.host.process_key_fast(sid, action, false)
                    } else {
                        state.host.process_key(sid, action, false)
                    };
                    if let Some(s) = snap_opt {
                        in_amend_mode = s
                            .amend_ui
                            .as_ref()
                            .is_some_and(|u| u.phase != tiger_types::AmendPhase::Normal);
                        steps.push(s);
                    }
                }
                if batch.commit_at_end {
                    if let Some(s) = state.host.process_key(sid, KeyAction::Space, false) {
                        steps.push(s);
                    }
                }
                match steps.last().cloned().or_else(|| state.host.snapshot(sid)) {
                    Some(final_snapshot) => HttpResponse::json(200, "OK", &BatchKeysResponse { steps, final_snapshot }),
                    None => HttpResponse::error(500, "Internal Server Error", "Sandbox session missing"),
                }
            }
            Err(resp) => resp,
        },
        ("POST", "/api/config") => match routes::apply_default_config(&state.host, &req.body) {
            Ok(_) => snap_or_500(state.host.snapshot(sid)),
            Err(resp) => resp,
        },
        ("POST", "/api/reset") => match parse_json_or_default::<ResetRequest>(&req.body, "reset") {
            Ok(r) => snap_or_500(state.host.reset_session(sid, r.clear_history)),
            Err(resp) => resp,
        },
        ("POST", "/api/lookup") => match parse_json::<LookupRequest>(&req.body, "lookup") {
            Ok(l) => {
                let enable_stem2 = l.enable_stem2.unwrap_or(true);
                let scheme = l
                    .input_scheme
                    .unwrap_or_else(|| state.host.get_config(sid).map_or(InputScheme::Tiger, |c| c.input_scheme));
                let engine = state.host.engine();
                if !engine.has_scheme(scheme) {
                    return HttpResponse::error(
                        400,
                        "Bad Request",
                        &format!("Input scheme '{}' is not available in the loaded engine", scheme.as_str()),
                    );
                }
                HttpResponse::json(200, "OK", &LookupResponse {
                    chars: engine.lookup_chars_for_scheme(&l.text, enable_stem2, scheme),
                    hint: engine.encode_sentence_hint_for_scheme(&l.text, enable_stem2, scheme),
                })
            }
            Err(resp) => resp,
        },
        _ => routes::dispatch_shared_api(&state.host, req).unwrap_or_else(|| {
            HttpResponse::error(404, "Not Found", &format!("Unknown endpoint: {} {}", req.method, req.path))
        }),
    }
}

fn model_sel(off: bool, p: Option<&PathBuf>) -> ModelSelection<'_> {
    match (off, p) {
        (true, _) => ModelSelection::Disabled,
        (false, Some(path)) => ModelSelection::Path(path.as_path()),
        (false, None) => ModelSelection::Auto,
    }
}

fn load_sandbox_host(cli: &CliArgs, data_dir: &Path, user_dir: Option<&Path>) -> Result<AsyncEngineHost, String> {
    let resolved_user_dir = user_dir.map_or_else(|| data_dir.to_path_buf(), Path::to_path_buf);
    let engine = Engine::load_from_dir_with_options(
        data_dir,
        Some(resolved_user_dir.as_path()),
        model_sel(cli.no_fivegram, cli.fivegram_path.as_ref()),
        DEMO_FIVEGRAM_CANDIDATES,
        model_sel(cli.no_neural, cli.neural_path.as_ref()),
        DEMO_NEURAL_CANDIDATES,
    )?;
    Ok(AsyncEngineHost::from_engine_and_dirs(
        Arc::new(engine),
        data_dir.to_path_buf(),
        resolved_user_dir,
    ))
}

fn main() {
    let cli = parse_cli_args_from(env::args().skip(1).collect()).unwrap_or_else(|err| {
        eprintln!("[tiger-sandbox] Argument error: {err}");
        std::process::exit(2);
    });

    let data_dir = locate_data_dir(cli.common.data_dir.clone());
    let user_data_dir = locate_user_data_dir(cli.common.user_dir.clone(), &data_dir);
    println!(
        "[tiger-sandbox] Loading engine from data dir: {} (user dir: {})",
        data_dir.display(),
        user_data_dir.as_deref().unwrap_or(&data_dir).display()
    );

    let host = Arc::new(load_sandbox_host(&cli, &data_dir, user_data_dir.as_deref()).unwrap_or_else(|err| {
        eprintln!("[tiger-sandbox] Failed to load engine from {}: {err}", data_dir.display());
        std::process::exit(1);
    }));

    let stats = host.engine().stats();
    let scenarios = load_demo_scenarios(&data_dir);
    let scenario_count = scenarios
        .as_array()
        .or_else(|| scenarios.get("scenarios").and_then(Value::as_array))
        .map_or(0, Vec::len);
    println!(
        "[tiger-sandbox] Engine ready (5-gram: {} | Stage-2 neural: {}): {} Tiger chars ({} code entries), {} EN words, {} bigrams, {} trigrams, {} phrases ({} demo scenarios)",
        stats.fivegram_model.as_deref().unwrap_or(if stats.has_fivegram { "ACTIVE" } else { "off (3-gram)" }),
        stats.neural_model.as_deref().unwrap_or(if stats.has_neural { "ACTIVE" } else { "off" }),
        stats.tiger_char_count, stats.tiger_code_entries, stats.en_word_count,
        stats.zh_bigram_count, stats.zh_trigram_count, stats.zh_phrase_count, scenario_count,
    );

    let bind_addr = format_bind_addr(&cli.common.host, cli.common.port);
    let listener = TcpListener::bind(&bind_addr).unwrap_or_else(|err| {
        eprintln!("[tiger-sandbox] Failed to bind http://{bind_addr}: {err}");
        std::process::exit(1);
    });

    let sandbox_session_id = host.create_session_default();
    if let Some(scheme) = cli.scheme {
        if host.engine().has_scheme(scheme) {
            let mut cfg = host.default_config();
            cfg.input_scheme = scheme;
            let _ = host.set_default_config_in_memory(cfg);
        } else {
            eprintln!("[tiger-sandbox] Warning: requested scheme '{}' not available in {}", scheme.as_str(), data_dir.display());
        }
    }

    let state = Arc::new(AppState {
        host,
        sandbox_session_id,
        data_dir,
        security: SecurityPolicy::from_config(&cli.common.host, &cli.common.allowed_origins),
        static_index_candidates: build_static_index_candidates(),
    });
    println!("[tiger-sandbox] Listening on http://{bind_addr}");
    serve_http_loop(listener, state, |s| &s.security, route_request);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;
    use std::time::{Duration, Instant};
    use tiger_core::neural::TinyTransformerLm;
    use tiger_types::{DecodeConfig, PackInfo, SessionSnapshot, UserStoreSummary, UserSyncSnapshot};

    fn req(method: &str, path: &str, body: &[u8]) -> HttpRequest {
        HttpRequest {
            method: method.into(),
            path: path.into(),
            content_type: (!body.is_empty()).then(|| "application/json".into()),
            body: body.to_vec(),
            ..Default::default()
        }
    }

    fn build_test_tgrnn01_bytes(extra_chars: &[char], lm_bias_overrides: &[(usize, f32)]) -> Vec<u8> {
        const SPECIALS: [&str; 6] = ["<pad>", "<unk>", "<bos>", "<eos>", "<en>", "<num>"];
        let (d_model, kv_dim, d_ff, vocab_size) = (16usize, 8usize, 24usize, SPECIALS.len() + extra_chars.len());
        let align4 = |b: &mut Vec<u8>| while !b.len().is_multiple_of(4) { b.push(0); };
        let push_f32 = |b: &mut Vec<u8>, vs: &[f32]| { align4(b); for &v in vs { b.extend_from_slice(&v.to_le_bytes()); } };
        let push_q = |b: &mut Vec<u8>, r: usize, c: usize| { push_f32(b, &vec![0.0; r]); b.extend(std::iter::repeat_n(0u8, r * c)); };

        let mut buf = vec![0u8; 256];
        let vocab_offset = buf.len() as u64;
        for &tok in &SPECIALS { buf.extend_from_slice(&(tok.len() as u16).to_le_bytes()); buf.extend_from_slice(tok.as_bytes()); }
        for &ch in extra_chars {
            let mut tmp = [0u8; 4];
            let s = ch.encode_utf8(&mut tmp).as_bytes();
            buf.extend_from_slice(&(s.len() as u16).to_le_bytes());
            buf.extend_from_slice(s);
        }
        let vocab_bytes = (buf.len() as u64) - vocab_offset;
        align4(&mut buf);
        let weights_offset = buf.len() as u64;
        push_q(&mut buf, vocab_size, d_model);
        push_f32(&mut buf, &vec![1.0; d_model]);
        for &(r, c) in &[(d_model, d_model), (kv_dim, d_model), (kv_dim, d_model), (d_model, d_model)] { push_q(&mut buf, r, c); }
        push_f32(&mut buf, &vec![1.0; d_model]);
        for &(r, c) in &[(d_ff, d_model), (d_ff, d_model), (d_model, d_ff)] { push_q(&mut buf, r, c); }
        push_f32(&mut buf, &vec![1.0; d_model]);
        push_q(&mut buf, vocab_size, d_model);
        let mut lm_bias = vec![-2.0f32; vocab_size];
        for &(id, val) in lm_bias_overrides { if id < vocab_size { lm_bias[id] = val; } }
        push_f32(&mut buf, &lm_bias);
        push_f32(&mut buf, &vec![0.0; d_model]);
        push_f32(&mut buf, &[0.25]);

        let (weights_bytes, total) = ((buf.len() as u64) - weights_offset, buf.len() as u64);
        buf[0..8].copy_from_slice(b"TGRNN01\0");
        for (o, v) in [(8, 1u32), (12, 256), (24, vocab_size as u32), (28, 16), (32, 1), (36, 4), (40, 2), (44, 24), (48, 32), (60, 8)] {
            buf[o..o + 4].copy_from_slice(&v.to_le_bytes());
        }
        buf[16..24].copy_from_slice(&total.to_le_bytes());
        for (o, v) in [(52, 10_000.0f32), (56, 1e-5), (64, 1.0), (68, 0.0), (72, 20.0), (76, 0.25), (80, 0.10), (84, 2.0)] {
            buf[o..o + 4].copy_from_slice(&v.to_le_bytes());
        }
        for (o, v) in [(88, vocab_offset), (96, vocab_bytes), (104, weights_offset), (112, weights_bytes)] {
            buf[o..o + 8].copy_from_slice(&v.to_le_bytes());
        }
        buf
    }

    fn make_state(host: Arc<AsyncEngineHost>, sandbox_session_id: u64, data_dir: PathBuf) -> AppState {
        AppState {
            host,
            sandbox_session_id,
            data_dir,
            security: SecurityPolicy::default(),
            static_index_candidates: build_static_index_candidates(),
        }
    }

    fn build_in_memory_test_state() -> AppState {
        let engine = Engine::from_parts(
            "...\n我\t2302420\tt\ttu\n我\t256\ttupg\n虎\t150000\tzh\n虎\t256\tzhhv\n码\t19839\tmn\n码\t256\tmnm\n",
            "rust\tRust\t-7.6\t1\ngo\tgo\t-5.8\t1\n",
            "U\t我\t-4.7\nU\t虎\t-6.5\nU\t码\t-7.0\nB\t虎码\t-0.9\nW\t虎码\t2.0\n",
        )
        .expect("in-memory engine");
        let host = Arc::new(AsyncEngineHost::new(Arc::new(engine)));
        let sid = host.create_session_default();
        make_state(host, sid, locate_data_dir(None))
    }

    #[test]
    fn maps_batch_sequence_chars_and_routes_core_sandbox_endpoints() {
        assert!(matches!(map_sequence_char(' '), Some(KeyAction::Space)));
        assert!(matches!(map_sequence_char('⌫'), Some(KeyAction::Backspace)));
        assert!(matches!(map_sequence_char('\n'), Some(KeyAction::Enter)));
        assert!(matches!(map_sequence_char(';'), Some(KeyAction::Char { ch: ';' })));
        assert!(matches!(map_sequence_char('\''), Some(KeyAction::Char { ch: '\'' })));
        assert!(map_sequence_char('\r').is_none());

        let state = build_in_memory_test_state();
        let r_root = route_request(&state, &req("GET", "/", b""));
        assert!(r_root.status == 200 && r_root.content_type.starts_with("text/html") && !r_root.body.is_empty());

        let init_val: Value = serde_json::from_slice(&route_request(&state, &req("GET", "/api/init", b"")).body).unwrap();
        for k in ["stats", "snapshot", "scenarios", "user_store"] {
            assert!(init_val.get(k).is_some());
        }
        assert_eq!(route_request(&state, &req("POST", "/api/key", br#"{"type":"char","ch":"t"}"#)).status, 200);

        let batch_val: Value = serde_json::from_slice(&route_request(&state, &req("POST", "/api/batch_keys", r#"{"sequence":"tu'go';⌫\n","reset_first":true,"commit_at_end":true}"#.as_bytes())).body).unwrap();
        assert!(batch_val["steps"].as_array().unwrap().len() == 10 && batch_val.get("final_snapshot").is_some());

        assert_eq!(route_request(&state, &req("POST", "/api/config", &serde_json::to_vec(&DecodeConfig::default()).unwrap())).status, 200);
        assert_eq!(route_request(&state, &req("POST", "/api/reset", br#"{"clear_history":true}"#)).status, 200);

        let lkp_val: Value = serde_json::from_slice(&route_request(&state, &req("POST", "/api/lookup", r#"{"text":"虎码Rust"}"#.as_bytes())).body).unwrap();
        assert!(lkp_val.get("chars").is_some() && lkp_val.get("hint").is_some());
    }

    #[test]
    fn routes_user_store_sync_packs_and_habit_forget_endpoints() {
        let state = build_in_memory_test_state();
        assert!(!serde_json::from_slice::<UserStoreSummary>(&route_request(&state, &req("GET", "/api/user_store", b"")).body).unwrap().db_path.is_empty());

        assert_eq!(route_request(&state, &req("POST", "/api/phrases/upsert", b"{not_json}")).status, 400);
        assert_eq!(route_request(&state, &req("POST", "/api/phrases/upsert", br#"{"code":"","content":""}"#)).status, 400);

        let r_up = route_request(&state, &req("POST", "/api/phrases/upsert", r#"{"code":"/mail","content":"dev@tiger.io","comment":"邮箱","sort_order":1,"enabled":true}"#.as_bytes()));
        assert_eq!(r_up.status, 200);
        let created_id = serde_json::from_slice::<UserStoreSummary>(&r_up.body).unwrap().custom_phrases.iter().find(|p| p.code == "/mail").unwrap().id;

        assert_eq!(route_request(&state, &req("POST", "/api/phrases/delete", b"{}")).status, 400);
        let r_del = route_request(&state, &req("POST", "/api/phrases/delete", &serde_json::to_vec(&json!({ "id": created_id })).unwrap()));
        assert!(r_del.status == 200 && serde_json::from_slice::<UserStoreSummary>(&r_del.body).unwrap().custom_phrases.iter().all(|p| p.id != created_id));

        assert_eq!(route_request(&state, &req("POST", "/api/habits/clear", b"invalid")).status, 400);
        assert_eq!(route_request(&state, &req("POST", "/api/habits/clear", br#"{"clear_phrases":true,"clear_notebook":true}"#)).status, 200);
        assert_eq!(route_request(&state, &req("POST", "/api/habits/clear", b"")).status, 200);

        let mut exported: UserSyncSnapshot = serde_json::from_slice(&route_request(&state, &req("GET", "/api/sync/export", b"")).body).unwrap();
        exported.habits.push(tiger_types::UserSyncHabit {
            raw_code: "zh".into(),
            context_prev: String::new(),
            surface: "虎".into(),
            pos_hits: 3,
            locked_hits: 1,
            neg_hits: 0,
            updated_at: exported.exported_at_secs.max(exported.cleared_before_epoch) + 1,
            effective_weight: None,
            write_gen: 0,
            orig_weight: None,
        });
        assert_eq!(route_request(&state, &req("POST", "/api/sync/import", b"{bad")).status, 400);
        let r_imp = route_request(&state, &req("POST", "/api/sync/import", &serde_json::to_vec(&exported).unwrap()));
        assert_eq!(serde_json::from_slice::<Value>(&r_imp.body).unwrap()["habits_merged"].as_u64(), Some(1));

        assert_eq!(route_request(&state, &req("POST", "/api/habits/forget", b"{bad")).status, 400);
        assert_eq!(route_request(&state, &req("POST", "/api/habits/forget", br#"{"query":"  "}"#)).status, 400);
        let fg_val: Value = serde_json::from_slice(&route_request(&state, &req("POST", "/api/habits/forget", r#"{"query":"虎"}"#.as_bytes())).body).unwrap();
        assert!(fg_val["deleted"].as_u64().unwrap() >= 1 && serde_json::from_value::<UserStoreSummary>(fg_val["summary"].clone()).unwrap().habit_count == 0);

        assert!(serde_json::from_slice::<Vec<PackInfo>>(&route_request(&state, &req("GET", "/api/packs", b"")).body).unwrap().iter().all(|p| !p.id.is_empty()));
        for bad_pack in [b"{bad".as_slice(), br#"{"id":" ","enabled":true}"#, br#"{"id":"nonexistent_pack","enabled":true}"#] {
            assert_eq!(route_request(&state, &req("POST", "/api/packs/toggle", bad_pack)).status, 400);
        }

        let pack_root = std::env::temp_dir().join(format!("tiger-server-pack-test-{}", std::process::id()));
        let (pack_data, pack_dev) = (pack_root.join("data"), pack_root.join("data/packs/developer"));
        let _ = fs::remove_dir_all(&pack_root);
        fs::create_dir_all(&pack_dev).unwrap();
        fs::write(pack_data.join("tigress.dict.yaml"), "...\n我\t2302420\tt\ttu\n").unwrap();
        fs::write(pack_data.join("en_lexicon.tsv"), "rust\tRust\t-7.6\t1\n").unwrap();
        fs::write(pack_data.join("zh_lm.tsv"), "U\t我\t-4.7\n").unwrap();
        fs::write(pack_dev.join("manifest.json"), r#"{"id":"developer","name":"Developer","version":"1.0.0","description":"Dev terms","en_lexicon":"en_words.tsv"}"#).unwrap();
        fs::write(pack_dev.join("en_words.tsv"), "kubectl\tkubectl\t-7.5\t1\n").unwrap();

        let pack_user_dir = locate_user_data_dir(None, &pack_data);
        assert!(pack_user_dir.is_some());
        let pack_host = Arc::new(AsyncEngineHost::from_dirs(pack_data.clone(), pack_user_dir.clone()).unwrap());
        let pack_sid = pack_host.create_session_default();
        let pack_state = make_state(pack_host, pack_sid, pack_data);

        let mut custom_cfg = DecodeConfig { page_size: 6, ..DecodeConfig::default() };
        assert_eq!(route_request(&pack_state, &req("POST", "/api/config", &serde_json::to_vec(&custom_cfg).unwrap())).status, 200);
        custom_cfg = pack_state.host.get_config(pack_sid).unwrap();
        assert_eq!(custom_cfg.page_size, 6);

        let r_en = route_request(&pack_state, &req("POST", "/api/packs/toggle", br#"{"id":"developer","enabled":true}"#));
        assert_eq!(serde_json::from_slice::<Value>(&r_en.body).unwrap()["enabled_packs"], json!(["developer"]));
        let persisted = tiger_core::load_persisted_config(pack_user_dir.as_deref().unwrap());
        assert_eq!((persisted.enabled_packs, persisted.page_size), (vec!["developer".to_string()], 6));

        let r_dis = route_request(&pack_state, &req("POST", "/api/packs/toggle", br#"{"id":"developer","enabled":false}"#));
        assert_eq!(serde_json::from_slice::<Value>(&r_dis.body).unwrap()["enabled_packs"], json!([]));
        let _ = fs::remove_dir_all(&pack_root);
    }

    #[test]
    fn routes_async_key_fast_poll_refined_and_cli_flags() {
        let mut engine = Engine::from_parts(
            "...\n人\t2289348\tjr\n仅\t92355\tjr\n写\t109315\twf\n",
            "rust\tRust\t-7.6\t1\n",
            "U\t人\t-4.7\nU\t仅\t-6.0\nU\t写\t-7.3\nB\t写人\t-2.0\nB\t写仅\t-2.4\n",
        )
        .unwrap();
        engine.set_neural(TinyTransformerLm::from_bytes(build_test_tgrnn01_bytes(&['写', '人', '仅'], &[(6, 0.0), (7, 0.0), (8, 8.0)])).unwrap());

        let host = Arc::new(AsyncEngineHost::new(Arc::new(engine)));
        let sid = host.create_session(DecodeConfig { enable_user_learning: false, ..DecodeConfig::default() });
        let state = make_state(host, sid, locate_data_dir(None));

        assert_eq!(route_request(&state, &req("POST", "/api/key_fast", b"{bad")).status, 400);
        assert_eq!(route_request(&state, &req("POST", "/api/poll_refined", b"{bad")).status, 400);
        assert_eq!(serde_json::from_slice::<Value>(&route_request(&state, &req("POST", "/api/poll_refined", b"")).body).unwrap()["ready"], Value::Bool(false));

        let mut last_snap: Option<SessionSnapshot> = None;
        for ch in ['j', 'r'] {
            let r = route_request(&state, &req("POST", "/api/key_fast", &serde_json::to_vec(&KeyAction::Char { ch }).unwrap()));
            let snap: SessionSnapshot = serde_json::from_slice(&r.body).unwrap();
            assert!(r.status == 200 && snap.neural_pending);
            last_snap = Some(snap);
        }
        let fast = last_snap.unwrap();
        assert_eq!(fast.candidates[0].text, "人");

        let deadline = Instant::now() + Duration::from_secs(3);
        let refined = loop {
            let r = route_request(&state, &req("POST", "/api/poll_refined", &serde_json::to_vec(&json!({ "after_revision": fast.revision })).unwrap()));
            let v: Value = serde_json::from_slice(&r.body).unwrap();
            if v["ready"] == Value::Bool(true) {
                break serde_json::from_value::<SessionSnapshot>(v["snapshot"].clone()).unwrap();
            }
            assert!(Instant::now() < deadline);
            thread::sleep(Duration::from_millis(1));
        };
        assert_eq!((refined.revision, refined.neural_pending, refined.candidates[0].text.as_str()), (fast.revision, false, "仅"));

        let _ = route_request(&state, &req("POST", "/api/reset", br#"{"clear_history":true}"#));
        for ch in ['j', 'r'] {
            let _ = route_request(&state, &req("POST", "/api/key_fast", &serde_json::to_vec(&KeyAction::Char { ch }).unwrap()));
        }
        let commit_snap: SessionSnapshot = serde_json::from_slice(&route_request(&state, &req("POST", "/api/key_fast", &serde_json::to_vec(&KeyAction::Space).unwrap())).body).unwrap();
        assert!(!commit_snap.neural_pending && commit_snap.committed.as_deref() == Some("仅"));

        assert_eq!(
            (DEMO_FIVEGRAM_CANDIDATES[0], DEMO_NEURAL_CANDIDATES[0]),
            ("tiger-fivegram-tgrlm06-21m.bin", "tiger-qwen3-tgrnn03-10l.tgrnn")
        );
        assert!(DEMO_FIVEGRAM_CANDIDATES.contains(&"tiger-fivegram-trie25m.bin"));
        assert!(DEMO_NEURAL_CANDIDATES.contains(&"tiger-qwen-bpe-8l-v3.tgrnn"));
        let parsed = parse_cli_args_from(vec!["--fivegram".into(), "data/fg.bin".into(), "--neural=data/nn.tgrnn".into(), "--scheme=mohu-zrm".into()]).unwrap();
        assert_eq!(
            (parsed.fivegram_path.as_deref(), parsed.neural_path.as_deref(), parsed.no_fivegram, parsed.no_neural, parsed.scheme),
            (Some(Path::new("data/fg.bin")), Some(Path::new("data/nn.tgrnn")), false, false, Some(tiger_types::InputScheme::MohuZrm))
        );
        let disabled = parse_cli_args_from(vec!["--no-fivegram".into(), "--no-neural".into()]).unwrap();
        assert!(disabled.no_fivegram && disabled.fivegram_path.is_none() && disabled.no_neural && disabled.neural_path.is_none());
        assert!(parse_cli_args_from(vec!["--bogus-flag".into()]).is_err());

        let sb_root = std::env::temp_dir().join(format!("tiger-sandbox-host-dirs-{}", std::process::id()));
        let (sb_data, sb_user) = (sb_root.join("data"), sb_root.join("user"));
        let _ = fs::remove_dir_all(&sb_root);
        fs::create_dir_all(&sb_data).unwrap();
        fs::create_dir_all(&sb_user).unwrap();
        fs::write(sb_data.join("tigress.dict.yaml"), "...\n我\t2302420\tt\ttu\n").unwrap();
        fs::write(sb_data.join("mohu_zrm.dict.yaml"), "...\n我\t2302420\twopd\n").unwrap();
        fs::write(sb_data.join("en_lexicon.tsv"), "rust\tRust\t-7.6\t1\n").unwrap();
        fs::write(sb_data.join("zh_lm.tsv"), "U\t我\t-4.7\n").unwrap();
        let sb_host = Arc::new(load_sandbox_host(&disabled, &sb_data, Some(&sb_user)).expect("load sandbox host with --no-fivegram --no-neural"));
        let rt_status = sb_host.runtime_status();
        assert_eq!(rt_status.data_dir.as_deref(), sb_data.to_str());
        assert_eq!(rt_status.user_dir.as_deref(), sb_user.to_str());
        let sb_sid = sb_host.create_session_default();
        let sb_state = make_state(sb_host, sb_sid, sb_data.clone());
        let lookup_mohu = route_request(&sb_state, &req("POST", "/api/lookup", r#"{"text":"我","enable_stem2":true,"input_scheme":"mohu_zrm"}"#.as_bytes()));
        assert_eq!(lookup_mohu.status, 200);
        let lookup_json: Value = serde_json::from_slice(&lookup_mohu.body).unwrap();
        assert!(lookup_json["chars"][0]["codes"].as_array().unwrap().iter().any(|c| c["code"] == "wo"));

        // Authoring inline custom phrases under MohuZrm namespaces the code with `mohu_zrm:`,
        // triggers in MohuZrm, does not hijack Tiger, and leaves `/` / `;` triggers unprefixed.
        let switch_mohu = route_request(&sb_state, &req("POST", "/api/config", br#"{"input_scheme":"mohu_zrm"}"#));
        assert_eq!(switch_mohu.status, 200);
        let add_inline = route_request(
            &sb_state,
            &req("POST", "/api/phrases/upsert", r#"{"code":"wopd","content":"魔虎短语","comment":"m","sort_order":1,"enabled":true}"#.as_bytes()),
        );
        assert_eq!(add_inline.status, 200);
        let add_macro = route_request(
            &sb_state,
            &req("POST", "/api/phrases/upsert", r#"{"code":"/mh","content":"全局宏","comment":"","sort_order":1,"enabled":true}"#.as_bytes()),
        );
        assert_eq!(add_macro.status, 200);
        let store_after: Value = serde_json::from_slice(&add_macro.body).unwrap();
        let phrases = store_after["custom_phrases"].as_array().unwrap();
        assert!(phrases.iter().any(|p| p["code"] == "mohu_zrm:wopd" && p["content"] == "魔虎短语"));
        assert!(phrases.iter().any(|p| p["code"] == "/mh" && p["content"] == "全局宏"));
        let batch_mohu = route_request(&sb_state, &req("POST", "/api/batch_keys", br#"{"sequence":"wopd","reset_first":true,"commit_at_end":false}"#));
        assert_eq!(batch_mohu.status, 200);
        let bm_json: Value = serde_json::from_slice(&batch_mohu.body).unwrap();
        assert_eq!(bm_json["final_snapshot"]["candidates"][0]["text"], "魔虎短语");
        let switch_tiger = route_request(&sb_state, &req("POST", "/api/config", br#"{"input_scheme":"tiger"}"#));
        assert_eq!(switch_tiger.status, 200);
        let batch_tiger = route_request(&sb_state, &req("POST", "/api/batch_keys", br#"{"sequence":"wopd","reset_first":true,"commit_at_end":false}"#));
        let bt_json: Value = serde_json::from_slice(&batch_tiger.body).unwrap();
        assert_ne!(bt_json["final_snapshot"]["candidates"][0]["text"], "魔虎短语");

        // `POST /api/config` AND `POST /api/lookup` must return 400 Bad Request when requesting an unavailable scheme.
        let tiger_only_engine = Arc::new(Engine::from_parts("...\n我\t2302420\tt\ttu\n", "rust\tRust\t-7.6\t1\n", "U\t我\t-4.7\n").unwrap());
        let tiger_only_host = Arc::new(AsyncEngineHost::new(tiger_only_engine));
        let to_sid = tiger_only_host.create_session_default();
        let to_state = make_state(tiger_only_host, to_sid, sb_data);
        let bad_scheme_resp = route_request(&to_state, &req("POST", "/api/config", br#"{"input_scheme":"mohu_zrm"}"#));
        assert_eq!(bad_scheme_resp.status, 400);
        let bad_lookup_resp = route_request(&to_state, &req("POST", "/api/lookup", r#"{"text":"我","input_scheme":"mohu_zrm"}"#.as_bytes()));
        assert_eq!(bad_lookup_resp.status, 400);
        let _ = fs::remove_dir_all(&sb_root);
    }

    #[test]
    fn routes_batch_actions_and_smart_amend_determinism() {
        assert!(matches!(map_sequence_char('\t'), Some(KeyAction::Tab)));
        let engine = Engine::from_parts(
            concat!(
                "...\n",
                "开\t500000\tka\n开\t500000\tkafq\n",
                "发\t450000\tfa\n发\t450000\tfabg\n",
                "设\t350000\tfa\n设\t350000\tfas\n设\t350000\tfasw\n",
            ),
            "go\tgo\t-5.8\t1\n",
            "U\t开\t-4.0\nU\t发\t-4.1\nU\t设\t-4.6\nB\t开发\t-1.1\nW\t开发\t2.2\nB\t开设\t-1.3\nW\t开设\t1.9\n",
        )
        .unwrap();
        let host = Arc::new(AsyncEngineHost::new(Arc::new(engine)));
        let sid = host.create_session(DecodeConfig {
            enable_fast_phrases: false,
            enable_user_learning: false,
            enable_smart_amend: true,
            ..DecodeConfig::default()
        });
        let state = make_state(host, sid, locate_data_dir(None));

        let payload = json!({
            "sequence": "",
            "actions": [
                { "type": "char", "ch": "k" },
                { "type": "char", "ch": "a" },
                { "type": "char", "ch": "f" },
                { "type": "char", "ch": "a" },
                { "type": "tab" },
                { "type": "char", "ch": "s" },
                { "type": "char", "ch": "w" }
            ],
            "reset_first": true,
            "commit_at_end": true
        });
        let resp = route_request(&state, &req("POST", "/api/batch_keys", &serde_json::to_vec(&payload).unwrap()));
        assert_eq!(resp.status, 200);
        let body: BatchKeysResponse = serde_json::from_slice(&resp.body).unwrap();
        assert_eq!(body.steps.len(), 8);
        assert_eq!(body.steps[4].amend_ui.as_ref().unwrap().phase, tiger_types::AmendPhase::SlotEmpty);
        assert_eq!(body.steps[5].amend_ui.as_ref().unwrap().phase, tiger_types::AmendPhase::CapsuleAux1);
        assert_eq!(body.steps[6].amend_ui.as_ref().unwrap().phase, tiger_types::AmendPhase::Normal);
        assert_eq!(body.steps[6].candidates[0].text, "开设");
        assert_eq!(body.final_snapshot.committed.as_deref(), Some("开设"));
    }

    #[test]
    fn routes_http_poll_refined_unacked_hold_allows_continuation_until_acked() {
        // 1. Deterministic synthetic MohuZrm + neural test:
        //    `abcd<TAB>sw` triggers post-Stage-2 `CapsuleAux2Hold`. Calling `POST /api/poll_refined`
        //    WITHOUT acknowledging must keep the session in Normal mode so concurrent continuation
        //    typing `ef<SPC>` is accepted and commits all 3 chars (`丙乙己`), whereas acknowledging
        //    via `ack_refined_revision` (or `/api/ack_refined`) activates `CapsuleAux2Hold` so
        //    digit `2` confirms held candidate `甲丁`.
        let mohu_yaml = concat!(
            "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n",
            "甲\t500000\tabaa\n",
            "丙\t450000\tabsb\n",
            "戊\t400000\tabsw\n",
            "乙\t500000\tcdaa\n",
            "丁\t120000\tcdsw\n",
            "己\t500000\tefaa\n",
        );
        let mohu_lm = concat!(
            "U\t甲\t-3.5\nU\t丙\t-3.6\nU\t戊\t-4.0\nU\t乙\t-3.5\nU\t丁\t-9.5\nU\t己\t-3.5\n",
            "B\t甲乙\t-1.0\nW\t甲乙\t2.4\n",
            "B\t丙乙\t-1.1\nW\t丙乙\t2.2\n",
            "B\t戊乙\t-1.5\nW\t戊乙\t1.5\n",
            "B\t乙己\t-1.0\nW\t乙己\t2.4\n",
        );
        let mut engine = Engine::from_parts_for_scheme(
            mohu_yaml,
            "go\tgo\t-5.8\t1\n",
            mohu_lm,
            InputScheme::MohuZrm,
        )
        .unwrap();
        let nn_bytes = build_test_tgrnn01_bytes(
            &['甲', '丙', '戊', '乙', '丁', '己'],
            &[(6, 15.0), (7, 15.0), (8, -5.0), (9, 15.0), (10, 15.0), (11, 15.0)],
        );
        engine.set_neural(TinyTransformerLm::from_bytes(nn_bytes).unwrap());
        let host = Arc::new(AsyncEngineHost::new(Arc::new(engine)));
        let cfg = DecodeConfig {
            input_scheme: InputScheme::MohuZrm,
            enable_fast_phrases: false,
            enable_smart_amend: true,
            enable_user_learning: false,
            ..DecodeConfig::default()
        };
        let sid = host.create_session(cfg.clone());
        let state = make_state(host.clone(), sid, locate_data_dir(None));

        let post_key = |st: &AppState, body: Value| -> SessionSnapshot {
            let r = route_request(st, &req("POST", "/api/key_fast", &serde_json::to_vec(&body).unwrap()));
            assert_eq!(r.status, 200);
            serde_json::from_slice(&r.body).unwrap()
        };
        let wait_poll = |st: &AppState, rev: u64| -> SessionSnapshot {
            let deadline = Instant::now() + Duration::from_secs(3);
            loop {
                let r = route_request(
                    st,
                    &req("POST", "/api/poll_refined", &serde_json::to_vec(&json!({ "after_revision": rev })).unwrap()),
                );
                assert_eq!(r.status, 200);
                let v: Value = serde_json::from_slice(&r.body).unwrap();
                if v["ready"] == Value::Bool(true) {
                    return serde_json::from_value(v["snapshot"].clone()).unwrap();
                }
                assert!(Instant::now() < deadline, "timed out waiting for /api/poll_refined");
                thread::sleep(Duration::from_millis(2));
            }
        };

        // Case A: `/api/poll_refined` returns CapsuleAux2Hold (in-flight on network), NOT acked ->
        // concurrent continuation `ef<SPC>` stays in Normal and commits all 3 chars (`丙乙己`).
        for ch in "abcd".chars() {
            let _ = post_key(&state, json!({ "type": "char", "ch": ch }));
        }
        let _ = post_key(&state, json!({ "type": "tab" }));
        let a1 = post_key(&state, json!({ "type": "char", "ch": "s" }));
        let _ = wait_poll(&state, a1.revision);
        let _ = route_request(&state, &req("POST", "/api/ack_refined", &serde_json::to_vec(&json!({ "revision": a1.revision })).unwrap()));
        let a2 = post_key(&state, json!({ "type": "char", "ch": "w" }));
        let polled_hold = wait_poll(&state, a2.revision);
        assert_eq!(
            polled_hold.amend_ui.as_ref().map(|u| u.phase),
            Some(tiger_types::AmendPhase::CapsuleAux2Hold),
            "/api/poll_refined must deliver CapsuleAux2Hold preview"
        );
        // Simulate poll response still in flight (NO ack_refined / NO ack_refined_revision):
        let cont_e = post_key(&state, json!({ "type": "char", "ch": "e" }));
        assert_eq!(cont_e.raw_display, "abcde", "unacked HTTP poll_refined must not block continuation `e`");
        let cont_f = post_key(&state, json!({ "type": "char", "ch": "f" }));
        assert_eq!(cont_f.raw_display, "abcdef");
        let comm_ef = post_key(&state, json!({ "type": "space" }));
        assert_eq!(
            comm_ef.committed.as_deref(),
            Some("丙乙己"),
            "unacked HTTP poll_refined + `ef<SPC>` must commit safe default + `己`"
        );

        // Case B: Client receives `/api/poll_refined` and acknowledges via `ack_refined_revision` ->
        // digit `2` confirms held candidate `甲丁`!
        let _ = route_request(&state, &req("POST", "/api/reset", br#"{"clear_history":true}"#));
        for ch in "abcd".chars() {
            let _ = post_key(&state, json!({ "type": "char", "ch": ch }));
        }
        let _ = post_key(&state, json!({ "type": "tab" }));
        let a1_b = post_key(&state, json!({ "type": "char", "ch": "s" }));
        let _ = wait_poll(&state, a1_b.revision);
        let _ = route_request(&state, &req("POST", "/api/ack_refined", &serde_json::to_vec(&json!({ "revision": a1_b.revision })).unwrap()));
        let a2_b = post_key(&state, json!({ "type": "char", "ch": "w" }));
        let polled_hold_b = wait_poll(&state, a2_b.revision);
        assert_eq!(polled_hold_b.amend_ui.as_ref().map(|u| u.phase), Some(tiger_types::AmendPhase::CapsuleAux2Hold));
        let confirm2 = post_key(&state, json!({
            "type": "select_candidate",
            "index": 2,
            "ack_refined_revision": polled_hold_b.revision
        }));
        assert_eq!(
            confirm2.candidates[0].text, "甲丁",
            "acknowledged HTTP hold + digit 2 must confirm held candidate 甲丁"
        );

        // 2. Real workspace MohuZrm + neural check (`uiui<TAB>ac` -> unacked `/api/poll_refined` ->
        //    rapid `de<SPC>` must retain `de` and commit 3-char `适时地`, never dropping `de`).
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        if data_dir.join("mohu_zrm.dict.yaml").is_file() {
            let real_eng = Engine::load_from_dir_in_memory_store(&data_dir).expect("load in-memory engine");
            if real_eng.has_neural() {
                let r_host = Arc::new(AsyncEngineHost::new(Arc::new(real_eng)));
                let r_sid = r_host.create_session(cfg);
                let r_state = make_state(r_host, r_sid, data_dir);
                for ch in "uiui".chars() {
                    let _ = post_key(&r_state, json!({ "type": "char", "ch": ch }));
                }
                let _ = post_key(&r_state, json!({ "type": "tab" }));
                let r_a1 = post_key(&r_state, json!({ "type": "char", "ch": "a" }));
                let _ = wait_poll(&r_state, r_a1.revision);
                let _ = route_request(&r_state, &req("POST", "/api/ack_refined", &serde_json::to_vec(&json!({ "revision": r_a1.revision })).unwrap()));
                let r_a2 = post_key(&r_state, json!({ "type": "char", "ch": "c" }));
                let _ = wait_poll(&r_state, r_a2.revision);
                // Do NOT acknowledge poll_refined -> continue typing `de<SPC>`!
                let after_d = post_key(&r_state, json!({ "type": "char", "ch": "d" }));
                assert_eq!(after_d.raw_display, "uiuid");
                let after_e = post_key(&r_state, json!({ "type": "char", "ch": "e" }));
                assert_eq!(after_e.raw_display, "uiuide");
                let comm_de = post_key(&r_state, json!({ "type": "space" }));
                assert_eq!(
                    comm_de.committed.as_deref(),
                    Some("适时地"),
                    "real MohuZrm+neural: unacked HTTP poll_refined + `de<SPC>` must commit `适时地`"
                );
            }
        }
    }

    #[test]
    fn test_overrides_http_routes_pin_hide_t2s_and_validation() {
        let engine = Arc::new(
            Engine::from_parts(
                "...\n我\t2302420\tt\ttu\n代\t249263\tjp\n码\t19839\tmn\n测\t42054\tko\n试\t72771\tsp\n",
                "",
                "U\t我\t-4.7\nU\t代\t-4.0\nU\t码\t-4.0\nU\t测\t-4.2\nU\t试\t-4.2\nB\t代码\t-0.9\nW\t代码\t2.0\n",
            )
            .unwrap()
            .with_mohu_zrm_yaml("...\n我\t950000\twopd\n请\t900000\tqyyc\n跟\t800000\tgfzg\n打\t900000\tdasd\n")
            .unwrap(),
        );
        let host = Arc::new(AsyncEngineHost::new(engine));
        let sid = host.create_session_default();
        let state = make_state(host, sid, PathBuf::from("."));

        // Initial GET /api/overrides is empty.
        let r0 = route_request(&state, &req("GET", "/api/overrides", b""));
        assert_eq!(r0.status, 200);
        let v0: tiger_types::CandidateOverridesResponse = serde_json::from_slice(&r0.body).unwrap();
        assert!(v0.overrides.is_empty());

        // POST /api/overrides/pin with Traditional surface normalizes to Simplified.
        let r_pin = route_request(
            &state,
            &req("POST", "/api/overrides/pin", r#"{"input_scheme":"tiger","code":"jpmn","surface":"測試","pin_slot":1}"#.as_bytes()),
        );
        assert_eq!(r_pin.status, 200);
        let v_pin: tiger_types::CandidateOverridesResponse = serde_json::from_slice(&r_pin.body).unwrap();
        assert_eq!(v_pin.overrides.len(), 1);
        assert_eq!(v_pin.overrides[0].surface, "测试");
        assert_eq!(v_pin.overrides[0].pin_slot, 1);
        assert_eq!(v_pin.summary.candidate_override_count, 1);

        // POST /api/overrides/hide on MohuZrm global wildcard (`code` omitted).
        let r_hide = route_request(
            &state,
            &req("POST", "/api/overrides/hide", r#"{"input_scheme":"mohu_zrm","surface":"请跟打"}"#.as_bytes()),
        );
        assert_eq!(r_hide.status, 200);
        let v_hide: tiger_types::CandidateOverridesResponse = serde_json::from_slice(&r_hide.body).unwrap();
        assert_eq!(v_hide.overrides.len(), 2);
        assert!(v_hide.overrides.iter().any(|o| o.code == "*" && o.surface == "请跟打"));

        // Invalid payloads & guard violations return 400 Bad Request.
        assert_eq!(route_request(&state, &req("POST", "/api/overrides/pin", b"{bad")).status, 400);
        assert_eq!(
            route_request(&state, &req("POST", "/api/overrides/pin", r#"{"code":"jpmn","surface":"测试","pin_slot":0}"#.as_bytes())).status,
            400
        );
        assert_eq!(
            route_request(&state, &req("POST", "/api/overrides/hide", r#"{"input_scheme":"mohu_zrm","surface":"请"}"#.as_bytes())).status,
            400
        );
        assert_eq!(
            route_request(&state, &req("POST", "/api/overrides/hide", r#"{"input_scheme":"tiger","surface":"代码"}"#.as_bytes())).status,
            400
        );

        // Unpin & unhide remove both cleanly.
        let r_unpin = route_request(
            &state,
            &req("POST", "/api/overrides/unpin", r#"{"input_scheme":"tiger","code":"jpmn","surface":"測試"}"#.as_bytes()),
        );
        assert_eq!(r_unpin.status, 200);
        let r_unhide = route_request(
            &state,
            &req("POST", "/api/overrides/unhide", r#"{"input_scheme":"mohu_zrm","surface":"请跟打"}"#.as_bytes()),
        );
        assert_eq!(r_unhide.status, 200);
        let v_final: tiger_types::CandidateOverridesResponse = serde_json::from_slice(&r_unhide.body).unwrap();
        assert!(v_final.overrides.is_empty());
        assert_eq!(v_final.summary.candidate_override_count, 0);
    }
}
