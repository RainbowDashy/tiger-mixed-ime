#![forbid(unsafe_code)]

use std::env;
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process;
use std::time::{Duration, Instant};

use tiger_core::compiled;
use tiger_core::packs::PackManager;
use tiger_core::{load_persisted_config, save_persisted_config, Engine, Session};
use tiger_store::UserStore;
use tiger_types::{
    DecodeConfig, ForgetHabitRequest, ForgetHabitResponse, InputScheme, KeyAction, PackInfo,
    TogglePackRequest, TogglePackResponse, UserStoreSummary,
};

const DEFAULT_DATA_DIR: &str = "data";
const DEFAULT_DAEMON_PORT: u16 = 4399;
const DAEMON_CONNECT_TIMEOUT: Duration = Duration::from_millis(300);
const DAEMON_IO_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_DAEMON_RESPONSE_BYTES: usize = 16 * 1024 * 1024;

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        return Ok(());
    }
    match args[0].as_str() {
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        "dict-compile" => cmd_dict_compile(&args[1..]),
        "decode" => cmd_decode(&args[1..]),
        "packs" => cmd_packs(&args[1..]),
        "habits" => cmd_habits(&args[1..]),
        other => Err(format!("unknown subcommand '{other}'. Run `tiger-cli --help` for usage.")),
    }
}

fn print_usage() {
    println!(
        "\
tiger-cli — tiger-mixed-ime dictionary compiler, decoder & store utility

USAGE:
    tiger-cli <SUBCOMMAND> [OPTIONS]

SUBCOMMANDS:
    dict-compile [--data-dir <dir>] [--out <path>]
        Compile assets from <dir> (default: data) into a TGRDCT01 binary cache
        (default: <data-dir>/core.tigerdict) and compare load times.

    decode [--data-dir <dir>] <raw_keys>
        Feed <raw_keys> keystroke-by-keystroke into a Session and print top-5 candidates.

    packs [list | enable <id> | disable <id>] [--data-dir <dir>] [--user-dir <dir>] [--offline]
        List, enable, or disable extra dictionary packs via live daemon or disk fallback.

    habits [list | forget <query>] [--data-dir <dir>] [--user-dir <dir>] [--offline]
        Inspect learned habits, personal entities, and commit_tick, or forget matching entries.

    --help, -h
        Show this help message."
    );
}

fn non_empty_env(key: &str) -> Option<String> {
    env::var(key).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

fn env_dir_is_set(key: &str) -> bool {
    env::var_os(key).is_some_and(|v| !v.to_string_lossy().trim().is_empty())
}

fn resolve_data_dir_value(raw: Option<&std::ffi::OsStr>) -> PathBuf {
    match raw {
        Some(v) => {
            let lossy = v.to_string_lossy();
            let trimmed = lossy.trim();
            if trimmed.is_empty() {
                PathBuf::from(DEFAULT_DATA_DIR)
            } else if let Some(utf8) = v.to_str() {
                PathBuf::from(utf8.trim())
            } else {
                PathBuf::from(v)
            }
        }
        None => PathBuf::from(DEFAULT_DATA_DIR),
    }
}

fn default_data_dir() -> PathBuf {
    resolve_data_dir_value(env::var_os("TIGER_DATA_DIR").as_deref())
}

fn next_flag_value(args: &[String], idx: &mut usize, flag: &str) -> Result<String, String> {
    *idx += 1;
    args.get(*idx).cloned().ok_or_else(|| format!("missing value for {flag}"))
}

fn cmd_dict_compile(args: &[String]) -> Result<(), String> {
    let mut data_dir = default_data_dir();
    let mut out_path: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!("USAGE:\n    tiger-cli dict-compile [--data-dir <dir>] [--out <path>]");
                return Ok(());
            }
            "--data-dir" => data_dir = PathBuf::from(next_flag_value(args, &mut i, "--data-dir")?),
            "--out" => out_path = Some(PathBuf::from(next_flag_value(args, &mut i, "--out")?)),
            other => return Err(format!("unknown option '{other}' for dict-compile")),
        }
        i += 1;
    }

    let out_path = out_path.unwrap_or_else(|| data_dir.join("core.tigerdict"));
    let t_load = Instant::now();
    let engine = Engine::load_text_only_for_compile(&data_dir)?;
    let initial_load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let t_compile = Instant::now();
    let stats = engine.compile_to_file(&out_path)?;
    let compile_ms = t_compile.elapsed().as_secs_f64() * 1000.0;

    let t_mmap = Instant::now();
    let _reloaded = compiled::load_compiled(&out_path)?;
    let mmap_load_ms = t_mmap.elapsed().as_secs_f64() * 1000.0;

    let size_mib = stats.file_bytes as f64 / (1024.0 * 1024.0);
    let speedup = if mmap_load_ms > 0.001 { initial_load_ms / mmap_load_ms } else { 0.0 };

    println!("Compiled TGRDCT01 dictionary successfully");
    println!("  Output path      : {}", out_path.display());
    println!("  File size        : {} bytes ({:.2} MiB)", stats.file_bytes, size_mib);
    println!("  Tiger chars      : {}", stats.tiger_chars);
    println!("  English words    : {}", stats.en_words);
    println!("  ZH bigrams       : {}", stats.zh_bigrams);
    println!("  ZH trigrams      : {}", stats.zh_trigrams);
    println!("  ZH phrases       : {}", stats.zh_phrases);
    println!("  Compile time     : {:.2} ms", compile_ms);
    println!("  Cold text load   : {:.2} ms", initial_load_ms);
    println!("  Compiled mmap    : {:.2} ms ({:.2}x)", mmap_load_ms, speedup);
    Ok(())
}

fn cmd_decode(args: &[String]) -> Result<(), String> {
    let mut data_dir = default_data_dir();
    let mut raw_keys: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!("USAGE:\n    tiger-cli decode [--data-dir <dir>] <raw_keys>");
                return Ok(());
            }
            "--data-dir" => data_dir = PathBuf::from(next_flag_value(args, &mut i, "--data-dir")?),
            other if other.starts_with('-') => return Err(format!("unknown option '{other}' for decode")),
            positional if raw_keys.is_none() => raw_keys = Some(positional.to_string()),
            positional => return Err(format!("unexpected extra argument '{positional}'")),
        }
        i += 1;
    }

    let raw_keys = raw_keys.ok_or_else(|| {
        "missing <raw_keys> argument. Usage: tiger-cli decode [--data-dir <dir>] <raw_keys>".to_string()
    })?;

    let engine = Engine::load_from_dir(&data_dir)?;
    let mut session = Session::new(DecodeConfig::default());
    let t_total = Instant::now();
    let mut snap = session.reset(true, &engine);
    for ch in raw_keys.chars() {
        let action = if ch == ' ' { KeyAction::Space } else { KeyAction::Char { ch } };
        snap = session.handle_key(&engine, action);
    }
    let total_us = t_total.elapsed().as_micros() as u64;

    println!(
        "Input: {} ({} keys) | last_decode={} us | total={} us",
        raw_keys,
        raw_keys.chars().count(),
        snap.decode_us,
        total_us
    );
    if snap.candidates.is_empty() {
        println!("  (no candidates)");
    } else {
        for (idx, cand) in snap.candidates.iter().take(5).enumerate() {
            println!(
                "  #{:<1}  {:<28}  score={:>8.3}  conf={:>5.1}%",
                idx + 1,
                cand.text,
                cand.score,
                cand.confidence * 100.0
            );
        }
    }
    Ok(())
}

enum DaemonCallResult {
    Ok(Vec<u8>),
    Unavailable,
    HttpError(u16, String),
}

fn daemon_port() -> u16 {
    non_empty_env("TIGER_PORT")
        .or_else(|| non_empty_env("PORT"))
        .and_then(|s| s.parse::<u16>().ok())
        .filter(|&p| p > 0)
        .unwrap_or(DEFAULT_DAEMON_PORT)
}

fn query_live_daemon(method: &str, path: &str, body: Option<&[u8]>) -> DaemonCallResult {
    let port = daemon_port();
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, DAEMON_CONNECT_TIMEOUT) else {
        return DaemonCallResult::Unavailable;
    };
    let _ = stream.set_read_timeout(Some(DAEMON_IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(DAEMON_IO_TIMEOUT));

    let payload = body.unwrap_or(&[]);
    let req = if body.is_some() {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            payload.len()
        )
    } else {
        format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n")
    };
    if stream.write_all(req.as_bytes()).is_err()
        || (!payload.is_empty() && stream.write_all(payload).is_err())
        || stream.flush().is_err()
    {
        return DaemonCallResult::Unavailable;
    }

    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    if matches!(reader.read_line(&mut line), Ok(0) | Err(_)) {
        return DaemonCallResult::Unavailable;
    }
    let Some(status_code) = line.split_whitespace().nth(1).and_then(|s| s.parse::<u16>().ok()).filter(|&c| c > 0) else {
        return DaemonCallResult::Unavailable;
    };

    let mut content_length: Option<usize> = None;
    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) if line == "\r\n" || line == "\n" => break,
            Ok(_) => {
                if let Some((name, val)) = line.split_once(':') {
                    if name.trim().eq_ignore_ascii_case("content-length") {
                        match val.trim().parse::<usize>() {
                            Ok(len) if len <= MAX_DAEMON_RESPONSE_BYTES => content_length = Some(len),
                            _ => {
                                return DaemonCallResult::HttpError(
                                    502,
                                    "daemon response Content-Length exceeds 16 MiB limit or is invalid".to_string(),
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    let mut resp_body = Vec::new();
    if let Some(len) = content_length {
        resp_body.resize(len, 0);
        if reader.read_exact(&mut resp_body).is_err() {
            return DaemonCallResult::Unavailable;
        }
    } else {
        let mut bounded = reader.take((MAX_DAEMON_RESPONSE_BYTES + 1) as u64);
        if bounded.read_to_end(&mut resp_body).is_err() {
            return DaemonCallResult::Unavailable;
        }
        if resp_body.len() > MAX_DAEMON_RESPONSE_BYTES {
            return DaemonCallResult::HttpError(
                502,
                "daemon response exceeds 16 MiB limit".to_string(),
            );
        }
    }

    if (200..300).contains(&status_code) {
        DaemonCallResult::Ok(resp_body)
    } else {
        let msg = serde_json::from_slice::<serde_json::Value>(&resp_body)
            .ok()
            .and_then(|v| v.get("error").and_then(|e| e.as_str()).map(str::to_string))
            .unwrap_or_else(|| String::from_utf8_lossy(&resp_body).trim().to_string());
        DaemonCallResult::HttpError(status_code, msg)
    }
}

fn is_dir_writable(dir: &Path) -> bool {
    let probe = dir.join(format!(".tiger-cli-write-probe-{}", std::process::id()));
    match OpenOptions::new().write(true).create_new(true).open(&probe) {
        Ok(_) => {
            let _ = fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

fn resolve_cli_user_dir(explicit: Option<&Path>, data_dir: &Path) -> PathBuf {
    if let Some(dir) = explicit {
        return dir.to_path_buf();
    }
    if let Some(env_dir) = non_empty_env("TIGER_USER_DATA_DIR") {
        return PathBuf::from(env_dir);
    }
    #[cfg(windows)]
    {
        non_empty_env("LOCALAPPDATA")
            .map(|d| PathBuf::from(d).join("tiger-mixed-ime"))
            .unwrap_or_else(|| data_dir.to_path_buf())
    }
    #[cfg(not(windows))]
    {
        if is_dir_writable(data_dir) {
            return data_dir.to_path_buf();
        }
        non_empty_env("XDG_DATA_HOME")
            .map(|d| PathBuf::from(d).join("tiger-mixed-ime"))
            .or_else(|| non_empty_env("HOME").map(|h| PathBuf::from(h).join(".local/share/tiger-mixed-ime")))
            .unwrap_or_else(|| data_dir.to_path_buf())
    }
}

struct StoreSubcmdArgs {
    data_dir: PathBuf,
    user_dir: Option<PathBuf>,
    use_daemon: bool,
    subcmd: Option<String>,
    arg: Option<String>,
    scheme: Option<InputScheme>,
    help: bool,
}

fn parse_store_subcmd_args(args: &[String], cmd_name: &str) -> Result<StoreSubcmdArgs, String> {
    let mut data_dir = default_data_dir();
    let (mut custom_data_dir, mut offline, mut help) = (false, false, false);
    let (mut user_dir, mut subcmd, mut arg, mut scheme) = (None, None, None, None);
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                help = true;
                break;
            }
            "--data-dir" => {
                data_dir = PathBuf::from(next_flag_value(args, &mut i, "--data-dir")?);
                custom_data_dir = true;
            }
            "--user-dir" => user_dir = Some(PathBuf::from(next_flag_value(args, &mut i, "--user-dir")?)),
            "--offline" => offline = true,
            "--scheme" if cmd_name == "habits" => {
                let raw = next_flag_value(args, &mut i, "--scheme")?;
                scheme = Some(InputScheme::parse(&raw).ok_or_else(|| {
                    format!("unknown --scheme '{raw}' (expected 'tiger' or 'mohu-zrm')")
                })?);
            }
            other if other.starts_with('-') => return Err(format!("unknown option '{other}' for {cmd_name}")),
            pos if subcmd.is_none() => subcmd = Some(pos.to_string()),
            pos if arg.is_none() => arg = Some(pos.to_string()),
            pos => return Err(format!("unexpected extra argument '{pos}' for {cmd_name}")),
        }
        i += 1;
    }
    let use_daemon = !offline
        && !custom_data_dir
        && user_dir.is_none()
        && !env_dir_is_set("TIGER_USER_DATA_DIR")
        && !env_dir_is_set("TIGER_DATA_DIR");
    Ok(StoreSubcmdArgs { data_dir, user_dir, use_daemon, subcmd, arg, scheme, help })
}

fn print_packs(packs: &[PackInfo], empty_hint: &str) {
    if packs.is_empty() {
        println!("{empty_hint}");
        return;
    }
    println!("Discovered {} extra dictionary pack(s):", packs.len());
    for pack in packs {
        let status = if pack.enabled { "enabled " } else { "disabled" };
        let ver = if pack.version.is_empty() { String::new() } else { format!(" v{}", pack.version) };
        println!(
            "  [{status}] {:<16} {}{} (EN: {}, ZH phrases: {})",
            pack.id, pack.name, ver, pack.en_word_count, pack.zh_phrase_count
        );
        if !pack.description.is_empty() {
            println!("             {}", pack.description);
        }
    }
}

fn discover_offline_packs(data_dir: &Path, user_dir: &Path, enabled_packs: &[String]) -> Vec<PackInfo> {
    let mut packs = PackManager::discover(data_dir, Some(user_dir)).list_packs();
    for pack in &mut packs {
        pack.enabled = enabled_packs.iter().any(|id| id == &pack.id);
    }
    packs
}

fn cmd_packs(args: &[String]) -> Result<(), String> {
    let parsed = parse_store_subcmd_args(args, "packs")?;
    if parsed.help {
        println!(
            "USAGE:\n    tiger-cli packs [list] [--data-dir <dir>] [--user-dir <dir>] [--offline]\n    tiger-cli packs enable <id> [--data-dir <dir>] [--user-dir <dir>] [--offline]\n    tiger-cli packs disable <id> [--data-dir <dir>] [--user-dir <dir>] [--offline]"
        );
        return Ok(());
    }
    let action = parsed.subcmd.as_deref().unwrap_or("list");
    match action {
        "list" => {
            if let Some(extra) = parsed.arg {
                return Err(format!("unexpected argument '{extra}' for `packs list`"));
            }
            if parsed.use_daemon {
                match query_live_daemon("GET", "/api/packs", None) {
                    DaemonCallResult::Ok(body) => {
                        let packs: Vec<PackInfo> = serde_json::from_slice(&body)
                            .map_err(|e| format!("failed parsing daemon /api/packs response: {e}"))?;
                        print_packs(&packs, "No extra dictionary packs found by live daemon");
                        return Ok(());
                    }
                    DaemonCallResult::HttpError(s, msg) => return Err(format!("live daemon returned HTTP {s}: {msg}")),
                    DaemonCallResult::Unavailable => {}
                }
            }
            let resolved_user_dir = resolve_cli_user_dir(parsed.user_dir.as_deref(), &parsed.data_dir);
            let persisted = load_persisted_config(&resolved_user_dir);
            let packs = discover_offline_packs(&parsed.data_dir, &resolved_user_dir, &persisted.enabled_packs);
            print_packs(&packs, &format!("No extra dictionary packs found in {}/packs", parsed.data_dir.display()));
            Ok(())
        }
        "enable" | "disable" => {
            let enabled = action == "enable";
            let pack_id = parsed
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| format!("missing <id> argument. Usage: tiger-cli packs {action} <id> [--data-dir <dir>] [--user-dir <dir>] [--offline]"))?
                .to_string();
            let verb = if enabled { "Enabled" } else { "Disabled" };

            if parsed.use_daemon {
                let payload = serde_json::to_vec(&TogglePackRequest { id: pack_id.clone(), enabled })
                    .map_err(|e| format!("failed serializing pack toggle request: {e}"))?;
                match query_live_daemon("POST", "/api/packs/toggle", Some(&payload)) {
                    DaemonCallResult::Ok(body) => {
                        let resp: TogglePackResponse = serde_json::from_slice(&body)
                            .map_err(|e| format!("failed parsing daemon /api/packs/toggle response: {e}"))?;
                        println!("{verb} pack '{pack_id}' via live daemon (active: {:?})", resp.enabled_packs);
                        print_packs(&resp.packs, "No extra dictionary packs found by live daemon");
                        return Ok(());
                    }
                    DaemonCallResult::HttpError(s, msg) => return Err(format!("live daemon returned HTTP {s}: {msg}")),
                    DaemonCallResult::Unavailable => {}
                }
            }

            let resolved_user_dir = resolve_cli_user_dir(parsed.user_dir.as_deref(), &parsed.data_dir);
            let mut persisted = load_persisted_config(&resolved_user_dir);
            let discovered = discover_offline_packs(&parsed.data_dir, &resolved_user_dir, &persisted.enabled_packs);
            if !discovered.iter().any(|p| p.id == pack_id) {
                return Err(format!("unknown pack id '{pack_id}'"));
            }
            if enabled {
                if !persisted.enabled_packs.iter().any(|id| id == &pack_id) {
                    persisted.enabled_packs.push(pack_id.clone());
                }
            } else {
                persisted.enabled_packs.retain(|id| id != &pack_id);
            }
            save_persisted_config(&resolved_user_dir, &persisted)?;
            let updated = discover_offline_packs(&parsed.data_dir, &resolved_user_dir, &persisted.enabled_packs);
            println!("{verb} pack '{pack_id}' in {}/config.json (active: {:?})", resolved_user_dir.display(), persisted.enabled_packs);
            print_packs(&updated, &format!("No extra dictionary packs found in {}/packs", parsed.data_dir.display()));
            Ok(())
        }
        other => Err(format!("unknown packs action '{other}'. Expected `list`, `enable <id>`, or `disable <id>`.")),
    }
}

fn print_habits_summary(summary: &UserStoreSummary) {
    println!("Personal habit store : {}", summary.db_path);
    println!("Commit tick          : {} | WAL: {}", summary.commit_tick, summary.wal_enabled);
    println!(
        "Counts               : {} habits | {} bigrams | {} personal entities | {} phrases | {} lookups",
        summary.habit_count,
        summary.bigram_count,
        summary.personal_entity_count,
        summary.custom_phrase_count,
        summary.notebook_count
    );
    if summary.top_habits.is_empty() {
        println!("  (no learned habits recorded)");
    } else {
        println!("Top learned habits:");
        for h in &summary.top_habits {
            let ctx = if h.context_prev.is_empty() { "-" } else { h.context_prev.as_str() };
            println!(
                "  code={:<8} ctx={:<4} surface={:<12} pos={} lock={} neg={} delta={:+.3}",
                h.raw_code, ctx, h.surface, h.pos_hits, h.locked_hits, h.neg_hits, h.net_delta
            );
        }
    }
}

fn cmd_habits(args: &[String]) -> Result<(), String> {
    let parsed = parse_store_subcmd_args(args, "habits")?;
    if parsed.help {
        println!(
            "USAGE:\n    tiger-cli habits list [--data-dir <dir>] [--user-dir <dir>] [--offline]\n    tiger-cli habits forget <query> [--scheme tiger|mohu-zrm] [--data-dir <dir>] [--user-dir <dir>] [--offline]"
        );
        return Ok(());
    }
    let action = parsed.subcmd.as_deref().unwrap_or("list");
    match action {
        "list" => {
            if let Some(extra) = parsed.arg {
                return Err(format!("unexpected argument '{extra}' for `habits list`"));
            }
            if parsed.use_daemon {
                match query_live_daemon("GET", "/api/user_store", None) {
                    DaemonCallResult::Ok(body) => {
                        let summary: UserStoreSummary = serde_json::from_slice(&body)
                            .map_err(|e| format!("failed parsing daemon /api/user_store: {e}"))?;
                        print_habits_summary(&summary);
                        return Ok(());
                    }
                    DaemonCallResult::HttpError(s, msg) => return Err(format!("live daemon returned HTTP {s}: {msg}")),
                    DaemonCallResult::Unavailable => {}
                }
            }
            let resolved_user_dir = resolve_cli_user_dir(parsed.user_dir.as_deref(), &parsed.data_dir);
            let persisted = load_persisted_config(&resolved_user_dir);
            let store = UserStore::open(&resolved_user_dir.join("user_habits.db"))?;
            print_habits_summary(&store.summary_with_half_life_ticks(persisted.habit_half_life_ticks));
            Ok(())
        }
        "forget" => {
            let target = parsed
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "missing <query> argument. Usage: tiger-cli habits forget <query> [--data-dir <dir>] [--user-dir <dir>] [--offline]".to_string())?;
            if parsed.use_daemon {
                let payload = serde_json::to_vec(&ForgetHabitRequest {
                    query: target.to_string(),
                    input_scheme: parsed.scheme,
                })
                .map_err(|e| format!("failed serializing forget request: {e}"))?;
                match query_live_daemon("POST", "/api/habits/forget", Some(&payload)) {
                    DaemonCallResult::Ok(body) => {
                        let resp: ForgetHabitResponse = serde_json::from_slice(&body)
                            .map_err(|e| format!("failed parsing daemon /api/habits/forget: {e}"))?;
                        println!(
                            "Forgot {} habit/entity record(s) matching '{target}' via live daemon (remaining: {} habits, {} personal entities, commit_tick={})",
                            resp.deleted, resp.summary.habit_count, resp.summary.personal_entity_count, resp.summary.commit_tick
                        );
                        return Ok(());
                    }
                    DaemonCallResult::HttpError(s, msg) => return Err(format!("live daemon returned HTTP {s}: {msg}")),
                    DaemonCallResult::Unavailable => {}
                }
            }
            let resolved_user_dir = resolve_cli_user_dir(parsed.user_dir.as_deref(), &parsed.data_dir);
            let persisted = load_persisted_config(&resolved_user_dir);
            let store = UserStore::open(&resolved_user_dir.join("user_habits.db"))?;
            let deleted = store.forget_habit_for_scheme(target, parsed.scheme)?;
            let summary = store.summary_with_half_life_ticks(persisted.habit_half_life_ticks);
            println!(
                "Forgot {deleted} habit/entity record(s) matching '{target}' (remaining: {} habits, {} personal entities, commit_tick={})",
                summary.habit_count, summary.personal_entity_count, summary.commit_tick
            );
            Ok(())
        }
        other => Err(format!("unknown habits action '{other}'. Expected `list` or `forget <query>`.")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offline_packs_enable_disable_validates_and_persists_without_loading_engine() {
        let root = std::env::temp_dir().join(format!("tiger-cli-packs-test-{}", std::process::id()));
        let (data_dir, user_dir) = (root.join("data"), root.join("user"));
        let dev_dir = data_dir.join("packs/developer");
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&dev_dir).expect("create pack dir");
        fs::create_dir_all(&user_dir).expect("create user dir");
        fs::write(dev_dir.join("manifest.json"), r#"{"id":"developer","name":"Developer","version":"1.0.0","en_lexicon":"en.tsv"}"#).unwrap();
        fs::write(dev_dir.join("en.tsv"), "kubectl\tkubectl\t-7.5\t1\n").unwrap();

        let (d, u) = (data_dir.to_string_lossy().into_owned(), user_dir.to_string_lossy().into_owned());

        assert!(cmd_packs(&["enable".into(), "nonexistent".into(), "--data-dir".into(), d.clone(), "--user-dir".into(), u.clone(), "--offline".into()]).is_err());

        cmd_packs(&["enable".into(), "developer".into(), "--data-dir".into(), d.clone(), "--user-dir".into(), u.clone(), "--offline".into()]).expect("enable developer");
        assert_eq!(load_persisted_config(&user_dir).enabled_packs, vec!["developer".to_string()]);

        cmd_packs(&["disable".into(), "developer".into(), "--data-dir".into(), d.clone(), "--user-dir".into(), u.clone(), "--offline".into()]).expect("disable developer");
        assert!(load_persisted_config(&user_dir).enabled_packs.is_empty());

        cmd_habits(&["list".into(), "--data-dir".into(), d.clone(), "--user-dir".into(), u.clone(), "--offline".into()]).expect("offline habits list");
        cmd_habits(&["forget".into(), "虎".into(), "--data-dir".into(), d, "--user-dir".into(), u, "--offline".into()]).expect("offline habits forget");

        assert_eq!(resolve_data_dir_value(Some(std::ffi::OsStr::new("   "))), PathBuf::from(DEFAULT_DATA_DIR));
        assert_eq!(resolve_data_dir_value(Some(std::ffi::OsStr::new("  /tmp/custom  "))), PathBuf::from("/tmp/custom"));

        let _ = fs::remove_dir_all(&root);
    }
}
