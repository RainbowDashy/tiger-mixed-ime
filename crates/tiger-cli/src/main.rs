#![forbid(unsafe_code)]

use std::env;
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::Deserialize;
use tiger_core::compiled;
use tiger_core::packs::PackManager;
use tiger_core::{load_persisted_config, save_persisted_config, Engine, Session};
use tiger_store::UserStore;
use tiger_types::{BenchmarkRecord, DecodeConfig, KeyAction, PackInfo, UserStoreSummary};

const DEFAULT_DATA_DIR: &str = "data";
const DEFAULT_LEDGER_PATH: &str = "benchmarks/history.jsonl";
const DEFAULT_DAEMON_PORT: u16 = 4399;
const DAEMON_CONNECT_TIMEOUT: Duration = Duration::from_millis(300);
const DAEMON_IO_TIMEOUT: Duration = Duration::from_secs(5);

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
        "bench" => cmd_bench(&args[1..]),
        "decode" => cmd_decode(&args[1..]),
        "packs" => cmd_packs(&args[1..]),
        "habits" => cmd_habits(&args[1..]),
        other => Err(format!(
            "unknown subcommand '{other}'. Run `tiger-cli --help` for usage."
        )),
    }
}

fn print_usage() {
    println!(
        "\
tiger-cli — tiger-mixed-ime dictionary compiler, benchmark runner & decoder

USAGE:
    tiger-cli <SUBCOMMAND> [OPTIONS]

SUBCOMMANDS:
    dict-compile [--data-dir <dir>] [--out <path>]
        Load assets from <dir> (default: data), compile a TGRDCT01 binary cache
        (default: <data-dir>/core.tigerdict), and compare load times.

    bench [--data-dir <dir>] [--suite <path>] [--ledger <path>] [--record] [--limit <N>]
        Run sentence-level accuracy & latency benchmark (enable_user_learning = false).
        Supports JSON suites (default: <data-dir>/demo_sentences.json) and TSV (raw_keys\\ttarget).
        Appends a JSONL BenchmarkRecord only when --ledger <path> or --record is specified.

    decode [--data-dir <dir>] <raw_keys>
        Feed <raw_keys> keystroke-by-keystroke into a Session and print top-5 candidates.

    packs [list | enable <id> | disable <id>] [--data-dir <dir>] [--user-dir <dir>] [--offline]
        List, enable, or disable extra dictionary packs with word/phrase counts.
        Queries the live daemon on 127.0.0.1:${{TIGER_PORT:-${{PORT:-4399}}}} by default; falls back to disk.

    habits [list | forget <query>] [--data-dir <dir>] [--user-dir <dir>] [--offline]
        Inspect learned personal habits, personal entities, and commit_tick, or forget matching entries.
        Routes through the live daemon when running so HotCache stays synchronized; falls back to disk.

    --help, -h
        Show this help message."
    );
}

fn env_dir_is_set(key: &str) -> bool {
    env::var_os(key).is_some_and(|v| !v.to_string_lossy().trim().is_empty())
}

fn default_data_dir() -> PathBuf {
    if let Ok(val) = env::var("TIGER_DATA_DIR") {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    } else if let Some(os_val) = env::var_os("TIGER_DATA_DIR") {
        if !os_val.is_empty() {
            return PathBuf::from(os_val);
        }
    }
    PathBuf::from(DEFAULT_DATA_DIR)
}

fn next_flag_value(args: &[String], idx: &mut usize, flag: &str) -> Result<String, String> {
    *idx += 1;
    args.get(*idx)
        .cloned()
        .ok_or_else(|| format!("missing value for {flag}"))
}

// ---------------------------------------------------------------------------
// Subcommand: dict-compile
// ---------------------------------------------------------------------------

fn cmd_dict_compile(args: &[String]) -> Result<(), String> {
    let mut data_dir = default_data_dir();
    let mut out_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "USAGE:\n    tiger-cli dict-compile [--data-dir <dir>] [--out <path>]"
                );
                return Ok(());
            }
            "--data-dir" => {
                data_dir = PathBuf::from(next_flag_value(args, &mut i, "--data-dir")?);
            }
            "--out" => {
                out_path = Some(PathBuf::from(next_flag_value(args, &mut i, "--out")?));
            }
            other => {
                return Err(format!("unknown option '{other}' for dict-compile"));
            }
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
    let speedup = if mmap_load_ms > 0.001 {
        initial_load_ms / mmap_load_ms
    } else {
        0.0
    };
    let initial_label = "Cold text load";

    println!("Compiled TGRDCT01 dictionary successfully");
    println!("  Output path      : {}", out_path.display());
    println!("  File size        : {} bytes ({:.2} MiB)", stats.file_bytes, size_mib);
    println!("  Tiger chars      : {}", stats.tiger_chars);
    println!("  English words    : {}", stats.en_words);
    println!("  ZH bigrams       : {}", stats.zh_bigrams);
    println!("  ZH trigrams      : {}", stats.zh_trigrams);
    println!("  ZH phrases       : {}", stats.zh_phrases);
    println!("  Compile time     : {:.2} ms", compile_ms);
    println!("  {:<17}: {:.2} ms", initial_label, initial_load_ms);
    println!("  Compiled mmap    : {:.2} ms ({:.2}x)", mmap_load_ms, speedup);

    Ok(())
}

// ---------------------------------------------------------------------------
// Subcommand: bench
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct BenchCase {
    id: String,
    raw_keys: String,
    target: String,
}

#[derive(Debug, Deserialize)]
struct DemoSentenceRow {
    #[serde(default)]
    id: String,
    keystrokes: String,
    #[serde(default)]
    expected_output: String,
    #[serde(default)]
    target_text: String,
}

fn load_bench_suite(suite_path: &Path) -> Result<Vec<BenchCase>, String> {
    let raw = fs::read_to_string(suite_path)
        .map_err(|e| format!("failed reading suite {}: {e}", suite_path.display()))?;
    let trimmed = raw.trim_start();

    if trimmed.starts_with('[') || suite_path.extension().and_then(|s| s.to_str()) == Some("json") {
        let rows: Vec<DemoSentenceRow> = serde_json::from_str(&raw)
            .map_err(|e| format!("failed parsing JSON suite {}: {e}", suite_path.display()))?;
        let mut cases = Vec::with_capacity(rows.len());
        for (idx, row) in rows.into_iter().enumerate() {
            let target = if !row.expected_output.is_empty() {
                row.expected_output
            } else {
                row.target_text
            };
            if row.keystrokes.is_empty() || target.is_empty() {
                continue;
            }
            let id = if row.id.is_empty() {
                format!("case_{}", idx + 1)
            } else {
                row.id
            };
            cases.push(BenchCase {
                id,
                raw_keys: row.keystrokes,
                target,
            });
        }
        return Ok(cases);
    }

    // TSV format: raw_keys\ttarget
    let mut cases = Vec::new();
    for (line_no, line) in raw.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.splitn(2, '\t');
        let raw_keys = parts.next().unwrap_or("").trim();
        let target = parts.next().unwrap_or("").trim();
        if raw_keys.is_empty() || target.is_empty() {
            return Err(format!(
                "invalid TSV line {} in {}: expected `raw_keys\\ttarget`",
                line_no + 1,
                suite_path.display()
            ));
        }
        cases.push(BenchCase {
            id: format!("tsv_{}", line_no + 1),
            raw_keys: raw_keys.to_string(),
            target: target.to_string(),
        });
    }
    Ok(cases)
}

fn levenshtein_chars(a: &str, b: &str) -> usize {
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    let m = a_chars.len();
    let n = b_chars.len();
    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];
    for i in 1..=m {
        curr[0] = i;
        for j in 1..=n {
            let cost = usize::from(a_chars[i - 1] != b_chars[j - 1]);
            curr[j] = (prev[j] + 1).min(curr[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[n]
}

fn percentile_sorted(sorted: &[u64], pct: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let rank = ((pct / 100.0) * sorted.len() as f64).ceil() as usize;
    let idx = rank.saturating_sub(1).min(sorted.len() - 1);
    sorted[idx]
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let mut data_dir = default_data_dir();
    let mut suite_path: Option<PathBuf> = None;
    let mut ledger_path: Option<PathBuf> = None;
    let mut record_default_ledger = false;
    let mut limit: Option<usize> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "USAGE:\n    tiger-cli bench [--data-dir <dir>] [--suite <path>] [--ledger <path>] [--record] [--limit <N>]"
                );
                return Ok(());
            }
            "--data-dir" => {
                data_dir = PathBuf::from(next_flag_value(args, &mut i, "--data-dir")?);
            }
            "--suite" => {
                suite_path = Some(PathBuf::from(next_flag_value(args, &mut i, "--suite")?));
            }
            "--ledger" => {
                ledger_path = Some(PathBuf::from(next_flag_value(args, &mut i, "--ledger")?));
            }
            "--record" => {
                record_default_ledger = true;
            }
            "--limit" => {
                let raw = next_flag_value(args, &mut i, "--limit")?;
                let parsed: usize = raw
                    .parse()
                    .map_err(|_| format!("invalid --limit value '{raw}'"))?;
                limit = Some(parsed);
            }
            other => {
                return Err(format!("unknown option '{other}' for bench"));
            }
        }
        i += 1;
    }

    let suite_path = suite_path.unwrap_or_else(|| data_dir.join("demo_sentences.json"));
    let mut cases = load_bench_suite(&suite_path)?;
    if let Some(n) = limit {
        cases.truncate(n);
    }
    if cases.is_empty() {
        return Err(format!("benchmark suite {} has 0 cases", suite_path.display()));
    }

    let t_load = Instant::now();
    let engine = Engine::load_from_dir(&data_dir)?;
    let cold_load_ms = t_load.elapsed().as_millis() as u64;

    let cfg = DecodeConfig {
        enable_user_learning: false,
        ..DecodeConfig::default()
    };

    let mut top1_exact = 0usize;
    let mut top5_hits = 0usize;
    let mut total_target_chars = 0usize;
    let mut total_char_edits = 0usize;
    let mut latencies_us: Vec<u64> = Vec::new();

    for case in &cases {
        let mut session = Session::new(cfg.clone());
        let mut snap = None;
        for ch in case.raw_keys.chars() {
            let action = if ch == ' ' {
                KeyAction::Space
            } else {
                KeyAction::Char { ch }
            };
            let t_key = Instant::now();
            let s = session.handle_key(&engine, action);
            let elapsed_us = t_key.elapsed().as_micros() as u64;
            latencies_us.push(elapsed_us.max(s.decode_us));
            snap = Some(s);
        }

        let top1 = snap
            .as_ref()
            .and_then(|s| s.candidates.first())
            .map(|c| c.text.as_str())
            .unwrap_or("");
        let in_top5 = snap
            .as_ref()
            .map(|s| s.candidates.iter().take(5).any(|c| c.text == case.target))
            .unwrap_or(false);

        if top1 == case.target {
            top1_exact += 1;
        }
        if in_top5 {
            top5_hits += 1;
        }

        let target_len = case.target.chars().count();
        let edits = levenshtein_chars(top1, &case.target);
        total_target_chars += target_len;
        total_char_edits += edits;

        let mark = if top1 == case.target {
            "OK  "
        } else if in_top5 {
            "TOP5"
        } else {
            "MISS"
        };
        println!(
            "  [{mark}] {:<32} target={} | got={}",
            case.id, case.target, top1
        );
    }

    latencies_us.sort_unstable();
    let total_cases = cases.len();
    let top1_rate = top1_exact as f64 / total_cases as f64;
    let top5_rate = top5_hits as f64 / total_cases as f64;
    let char_accuracy = if total_target_chars > 0 {
        (1.0 - (total_char_edits as f64 / total_target_chars as f64)).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let p50_us = percentile_sorted(&latencies_us, 50.0);
    let p95_us = percentile_sorted(&latencies_us, 95.0);
    let p99_us = percentile_sorted(&latencies_us, 99.0);

    let record = BenchmarkRecord {
        timestamp_secs: now_unix_secs(),
        suite: suite_path.display().to_string(),
        total_cases,
        top1_exact,
        top1_rate,
        top5_hits,
        top5_rate,
        char_accuracy,
        p50_us,
        p95_us,
        p99_us,
        has_fivegram: engine.has_fivegram(),
        cold_load_ms,
    };

    println!();
    println!("+-----------------------+-------------------------------+");
    println!("| Metric                | Value                         |");
    println!("+-----------------------+-------------------------------+");
    println!("| Suite                 | {:<29} |", record.suite);
    println!("| Cases                 | {:<29} |", record.total_cases);
    println!(
        "| Top-1 Exact           | {:>3}/{:<3} ({:>5.1}%)              |",
        record.top1_exact,
        record.total_cases,
        record.top1_rate * 100.0
    );
    println!(
        "| Top-5 Hits            | {:>3}/{:<3} ({:>5.1}%)              |",
        record.top5_hits,
        record.total_cases,
        record.top5_rate * 100.0
    );
    println!(
        "| Char Accuracy         | {:>6.2}%                       |",
        record.char_accuracy * 100.0
    );
    println!("| Keystroke p50 / p95   | {:>5} us / {:>5} us           |", record.p50_us, record.p95_us);
    println!("| Keystroke p99         | {:>5} us                      |", record.p99_us);
    println!("| Cold Load             | {:>5} ms                      |", record.cold_load_ms);
    println!("| Fivegram LM           | {:<29} |", record.has_fivegram);
    println!("+-----------------------+-------------------------------+");

    let effective_ledger = ledger_path.or_else(|| {
        if record_default_ledger {
            Some(PathBuf::from(DEFAULT_LEDGER_PATH))
        } else {
            None
        }
    });

    if let Some(path) = effective_ledger {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    format!("failed creating ledger directory {}: {e}", parent.display())
                })?;
            }
        }
        let line = serde_json::to_string(&record)
            .map_err(|e| format!("failed serializing BenchmarkRecord: {e}"))?;
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|e| format!("failed opening ledger {}: {e}", path.display()))?;
        writeln!(file, "{line}")
            .map_err(|e| format!("failed appending ledger {}: {e}", path.display()))?;
        println!("Appended BenchmarkRecord to {}", path.display());
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Subcommand: decode
// ---------------------------------------------------------------------------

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
            "--data-dir" => {
                data_dir = PathBuf::from(next_flag_value(args, &mut i, "--data-dir")?);
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown option '{other}' for decode"));
            }
            positional => {
                if raw_keys.is_some() {
                    return Err(format!("unexpected extra argument '{positional}'"));
                }
                raw_keys = Some(positional.to_string());
            }
        }
        i += 1;
    }

    let raw_keys = raw_keys.ok_or_else(|| {
        "missing <raw_keys> argument. Usage: tiger-cli decode [--data-dir <dir>] <raw_keys>"
            .to_string()
    })?;

    let engine = Engine::load_from_dir(&data_dir)?;
    let mut session = Session::new(DecodeConfig::default());

    let t_total = Instant::now();
    let mut snap = session.reset(true, &engine);
    for ch in raw_keys.chars() {
        let action = if ch == ' ' {
            KeyAction::Space
        } else {
            KeyAction::Char { ch }
        };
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

// ---------------------------------------------------------------------------
// Live daemon HTTP routing & writable user_dir resolution
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct DaemonForgetResponse {
    deleted: usize,
    summary: UserStoreSummary,
}

#[derive(Debug, Deserialize)]
struct DaemonTogglePackResponse {
    packs: Vec<PackInfo>,
    enabled_packs: Vec<String>,
}

enum DaemonCallResult {
    Ok(Vec<u8>),
    Unavailable,
    HttpError(u16, String),
}

fn daemon_port() -> u16 {
    env::var("TIGER_PORT")
        .ok()
        .and_then(|s| s.trim().parse::<u16>().ok())
        .filter(|&p| p > 0)
        .or_else(|| {
            env::var("PORT")
                .ok()
                .and_then(|s| s.trim().parse::<u16>().ok())
                .filter(|&p| p > 0)
        })
        .unwrap_or(DEFAULT_DAEMON_PORT)
}

fn query_live_daemon(method: &str, path: &str, body: Option<&[u8]>) -> DaemonCallResult {
    let port = daemon_port();
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let mut stream = match TcpStream::connect_timeout(&addr, DAEMON_CONNECT_TIMEOUT) {
        Ok(s) => s,
        Err(_) => return DaemonCallResult::Unavailable,
    };
    let _ = stream.set_read_timeout(Some(DAEMON_IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(DAEMON_IO_TIMEOUT));

    let payload = body.unwrap_or(&[]);
    let req = if body.is_some() {
        format!(
            "{method} {path} HTTP/1.1\r\n\
             Host: 127.0.0.1:{port}\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n\r\n",
            payload.len()
        )
    } else {
        format!(
            "{method} {path} HTTP/1.1\r\n\
             Host: 127.0.0.1:{port}\r\n\
             Connection: close\r\n\r\n"
        )
    };

    if stream.write_all(req.as_bytes()).is_err()
        || (!payload.is_empty() && stream.write_all(payload).is_err())
        || stream.flush().is_err()
    {
        return DaemonCallResult::Unavailable;
    }

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    match reader.read_line(&mut status_line) {
        Ok(0) | Err(_) => return DaemonCallResult::Unavailable,
        Ok(_) => {}
    }

    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    if status_code == 0 {
        return DaemonCallResult::Unavailable;
    }

    let mut content_length: Option<usize> = None;
    let mut header_line = String::new();
    loop {
        header_line.clear();
        match reader.read_line(&mut header_line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {
                if header_line == "\r\n" || header_line == "\n" {
                    break;
                }
                if let Some((name, val)) = header_line.split_once(':') {
                    if name.trim().eq_ignore_ascii_case("content-length") {
                        content_length = val.trim().parse::<usize>().ok();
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
    } else if reader.read_to_end(&mut resp_body).is_err() {
        return DaemonCallResult::Unavailable;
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
    if let Ok(env_dir) = env::var("TIGER_USER_DATA_DIR") {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }

    #[cfg(windows)]
    {
        if let Ok(local_app_data) = env::var("LOCALAPPDATA") {
            let trimmed = local_app_data.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed).join("tiger-mixed-ime");
            }
        }
        data_dir.to_path_buf()
    }

    #[cfg(not(windows))]
    {
        if is_dir_writable(data_dir) {
            return data_dir.to_path_buf();
        }
        if let Ok(xdg) = env::var("XDG_DATA_HOME") {
            let trimmed = xdg.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed).join("tiger-mixed-ime");
            }
        }
        if let Ok(home) = env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed)
                    .join(".local")
                    .join("share")
                    .join("tiger-mixed-ime");
            }
        }
        data_dir.to_path_buf()
    }
}

// ---------------------------------------------------------------------------
// Subcommand: packs
// ---------------------------------------------------------------------------

fn print_packs(packs: &[PackInfo], empty_hint: &str) {
    if packs.is_empty() {
        println!("{empty_hint}");
        return;
    }

    println!("Discovered {} extra dictionary pack(s):", packs.len());
    for pack in packs {
        let status = if pack.enabled { "enabled " } else { "disabled" };
        let ver = if pack.version.is_empty() {
            String::new()
        } else {
            format!(" v{}", pack.version)
        };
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
    let manager = PackManager::discover(data_dir, Some(user_dir));
    let mut packs = manager.list_packs();
    for pack in &mut packs {
        pack.enabled = enabled_packs.iter().any(|id| id == &pack.id);
    }
    packs
}

fn cmd_packs(args: &[String]) -> Result<(), String> {
    let mut data_dir = default_data_dir();
    let mut custom_data_dir = false;
    let mut user_dir: Option<PathBuf> = None;
    let mut offline = false;
    let mut subcmd: Option<String> = None;
    let mut target_pack: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "USAGE:\n    tiger-cli packs [list] [--data-dir <dir>] [--user-dir <dir>] [--offline]\n    tiger-cli packs enable <id> [--data-dir <dir>] [--user-dir <dir>] [--offline]\n    tiger-cli packs disable <id> [--data-dir <dir>] [--user-dir <dir>] [--offline]"
                );
                return Ok(());
            }
            "--data-dir" => {
                data_dir = PathBuf::from(next_flag_value(args, &mut i, "--data-dir")?);
                custom_data_dir = true;
            }
            "--user-dir" => {
                user_dir = Some(PathBuf::from(next_flag_value(args, &mut i, "--user-dir")?));
            }
            "--offline" => {
                offline = true;
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown option '{other}' for packs"));
            }
            positional => {
                if subcmd.is_none() {
                    subcmd = Some(positional.to_string());
                } else if target_pack.is_none() {
                    target_pack = Some(positional.to_string());
                } else {
                    return Err(format!("unexpected extra argument '{positional}' for packs"));
                }
            }
        }
        i += 1;
    }

    let action = subcmd.as_deref().unwrap_or("list");
    let use_daemon = !offline
        && !custom_data_dir
        && user_dir.is_none()
        && !env_dir_is_set("TIGER_USER_DATA_DIR")
        && !env_dir_is_set("TIGER_DATA_DIR");

    match action {
        "list" => {
            if let Some(extra) = target_pack {
                return Err(format!("unexpected argument '{extra}' for `packs list`"));
            }
            if use_daemon {
                match query_live_daemon("GET", "/api/packs", None) {
                    DaemonCallResult::Ok(body) => {
                        let packs: Vec<PackInfo> = serde_json::from_slice(&body)
                            .map_err(|e| format!("failed parsing daemon /api/packs response: {e}"))?;
                        print_packs(&packs, "No extra dictionary packs found by live daemon");
                        return Ok(());
                    }
                    DaemonCallResult::HttpError(status, msg) => {
                        return Err(format!("live daemon returned HTTP {status}: {msg}"));
                    }
                    DaemonCallResult::Unavailable => {}
                }
            }

            let resolved_user_dir = resolve_cli_user_dir(user_dir.as_deref(), &data_dir);
            let persisted = load_persisted_config(&resolved_user_dir);
            let packs =
                discover_offline_packs(&data_dir, &resolved_user_dir, &persisted.enabled_packs);
            print_packs(
                &packs,
                &format!("No extra dictionary packs found in {}/packs", data_dir.display()),
            );
            Ok(())
        }
        "enable" | "disable" => {
            let enabled = action == "enable";
            let pack_id = target_pack
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    format!(
                        "missing <id> argument. Usage: tiger-cli packs {action} <id> [--data-dir <dir>] [--user-dir <dir>] [--offline]"
                    )
                })?
                .to_string();

            if use_daemon {
                let payload = serde_json::to_vec(&serde_json::json!({
                    "id": pack_id,
                    "enabled": enabled,
                }))
                .map_err(|e| format!("failed serializing pack toggle request: {e}"))?;
                match query_live_daemon("POST", "/api/packs/toggle", Some(&payload)) {
                    DaemonCallResult::Ok(body) => {
                        let resp: DaemonTogglePackResponse = serde_json::from_slice(&body)
                            .map_err(|e| {
                                format!("failed parsing daemon /api/packs/toggle response: {e}")
                            })?;
                        let verb = if enabled { "Enabled" } else { "Disabled" };
                        println!(
                            "{verb} pack '{pack_id}' via live daemon (active: {:?})",
                            resp.enabled_packs
                        );
                        print_packs(&resp.packs, "No extra dictionary packs found by live daemon");
                        return Ok(());
                    }
                    DaemonCallResult::HttpError(status, msg) => {
                        return Err(format!("live daemon returned HTTP {status}: {msg}"));
                    }
                    DaemonCallResult::Unavailable => {}
                }
            }

            let resolved_user_dir = resolve_cli_user_dir(user_dir.as_deref(), &data_dir);
            let mut persisted = load_persisted_config(&resolved_user_dir);
            let discovered =
                discover_offline_packs(&data_dir, &resolved_user_dir, &persisted.enabled_packs);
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
            let updated =
                discover_offline_packs(&data_dir, &resolved_user_dir, &persisted.enabled_packs);
            let verb = if enabled { "Enabled" } else { "Disabled" };
            println!(
                "{verb} pack '{pack_id}' in {}/config.json (active: {:?})",
                resolved_user_dir.display(),
                persisted.enabled_packs
            );
            print_packs(
                &updated,
                &format!("No extra dictionary packs found in {}/packs", data_dir.display()),
            );
            Ok(())
        }
        other => Err(format!(
            "unknown packs action '{other}'. Expected `list`, `enable <id>`, or `disable <id>`."
        )),
    }
}

// ---------------------------------------------------------------------------
// Subcommand: habits
// ---------------------------------------------------------------------------

fn print_habits_summary(summary: &UserStoreSummary) {
    println!("Personal habit store : {}", summary.db_path);
    println!(
        "Commit tick          : {} | WAL: {}",
        summary.commit_tick, summary.wal_enabled
    );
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
            let ctx = if h.context_prev.is_empty() {
                "-".to_string()
            } else {
                h.context_prev.clone()
            };
            println!(
                "  code={:<8} ctx={:<4} surface={:<12} pos={} lock={} neg={} delta={:+.3}",
                h.raw_code,
                ctx,
                h.surface,
                h.pos_hits,
                h.locked_hits,
                h.neg_hits,
                h.net_delta
            );
        }
    }
}

fn cmd_habits(args: &[String]) -> Result<(), String> {
    let mut data_dir = default_data_dir();
    let mut custom_data_dir = false;
    let mut user_dir: Option<PathBuf> = None;
    let mut offline = false;
    let mut subcmd: Option<String> = None;
    let mut query: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "USAGE:\n    tiger-cli habits list [--data-dir <dir>] [--user-dir <dir>] [--offline]\n    tiger-cli habits forget <query> [--data-dir <dir>] [--user-dir <dir>] [--offline]"
                );
                return Ok(());
            }
            "--data-dir" => {
                data_dir = PathBuf::from(next_flag_value(args, &mut i, "--data-dir")?);
                custom_data_dir = true;
            }
            "--user-dir" => {
                user_dir = Some(PathBuf::from(next_flag_value(args, &mut i, "--user-dir")?));
            }
            "--offline" => {
                offline = true;
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown option '{other}' for habits"));
            }
            positional => {
                if subcmd.is_none() {
                    subcmd = Some(positional.to_string());
                } else if query.is_none() {
                    query = Some(positional.to_string());
                } else {
                    return Err(format!("unexpected extra argument '{positional}' for habits"));
                }
            }
        }
        i += 1;
    }

    let action = subcmd.as_deref().unwrap_or("list");
    let use_daemon = !offline
        && !custom_data_dir
        && user_dir.is_none()
        && !env_dir_is_set("TIGER_USER_DATA_DIR")
        && !env_dir_is_set("TIGER_DATA_DIR");

    match action {
        "list" => {
            if let Some(extra) = query {
                return Err(format!("unexpected argument '{extra}' for `habits list`"));
            }
            if use_daemon {
                match query_live_daemon("GET", "/api/user_store", None) {
                    DaemonCallResult::Ok(body) => {
                        let summary: UserStoreSummary = serde_json::from_slice(&body)
                            .map_err(|e| format!("failed parsing daemon /api/user_store: {e}"))?;
                        print_habits_summary(&summary);
                        return Ok(());
                    }
                    DaemonCallResult::HttpError(status, msg) => {
                        return Err(format!("live daemon returned HTTP {status}: {msg}"));
                    }
                    DaemonCallResult::Unavailable => {}
                }
            }
            let resolved_user_dir = resolve_cli_user_dir(user_dir.as_deref(), &data_dir);
            let persisted = load_persisted_config(&resolved_user_dir);
            let store = UserStore::open(&resolved_user_dir.join("user_habits.db"))?;
            let summary = store.summary_with_half_life_ticks(persisted.habit_half_life_ticks);
            print_habits_summary(&summary);
            Ok(())
        }
        "forget" => {
            let target = query
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    "missing <query> argument. Usage: tiger-cli habits forget <query> [--data-dir <dir>] [--user-dir <dir>] [--offline]"
                        .to_string()
                })?;
            if use_daemon {
                let payload = serde_json::to_vec(&serde_json::json!({ "query": target }))
                    .map_err(|e| format!("failed serializing forget request: {e}"))?;
                match query_live_daemon("POST", "/api/habits/forget", Some(&payload)) {
                    DaemonCallResult::Ok(body) => {
                        let resp: DaemonForgetResponse = serde_json::from_slice(&body)
                            .map_err(|e| format!("failed parsing daemon /api/habits/forget: {e}"))?;
                        println!(
                            "Forgot {} habit/entity record(s) matching '{target}' via live daemon (remaining: {} habits, {} personal entities, commit_tick={})",
                            resp.deleted,
                            resp.summary.habit_count,
                            resp.summary.personal_entity_count,
                            resp.summary.commit_tick
                        );
                        return Ok(());
                    }
                    DaemonCallResult::HttpError(status, msg) => {
                        return Err(format!("live daemon returned HTTP {status}: {msg}"));
                    }
                    DaemonCallResult::Unavailable => {}
                }
            }
            let resolved_user_dir = resolve_cli_user_dir(user_dir.as_deref(), &data_dir);
            let persisted = load_persisted_config(&resolved_user_dir);
            let store = UserStore::open(&resolved_user_dir.join("user_habits.db"))?;
            let deleted = store.forget_habit(target)?;
            let summary = store.summary_with_half_life_ticks(persisted.habit_half_life_ticks);
            println!(
                "Forgot {deleted} habit/entity record(s) matching '{target}' (remaining: {} habits, {} personal entities, commit_tick={})",
                summary.habit_count, summary.personal_entity_count, summary.commit_tick
            );
            Ok(())
        }
        other => Err(format!(
            "unknown habits action '{other}'. Expected `list` or `forget <query>`."
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offline_packs_enable_disable_validates_and_persists_without_loading_engine() {
        let pid = std::process::id();
        let root = std::env::temp_dir().join(format!("tiger-cli-packs-test-{pid}"));
        let data_dir = root.join("data");
        let user_dir = root.join("user");
        let dev_dir = data_dir.join("packs").join("developer");
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&dev_dir).expect("create pack dir");
        fs::create_dir_all(&user_dir).expect("create user dir");
        fs::write(
            dev_dir.join("manifest.json"),
            r#"{"id":"developer","name":"Developer","version":"1.0.0","en_lexicon":"en.tsv"}"#,
        )
        .expect("write manifest");
        fs::write(dev_dir.join("en.tsv"), "kubectl\tkubectl\t-7.5\t1\n").expect("write en.tsv");

        let d = data_dir.to_string_lossy().into_owned();
        let u = user_dir.to_string_lossy().into_owned();

        // Unknown pack is rejected without touching config.json
        assert!(cmd_packs(&[
            "enable".into(),
            "nonexistent".into(),
            "--data-dir".into(),
            d.clone(),
            "--user-dir".into(),
            u.clone(),
            "--offline".into(),
        ])
        .is_err());

        // Enable developer pack offline (note: no tigress.dict.yaml exists, proving Engine isn't loaded)
        cmd_packs(&[
            "enable".into(),
            "developer".into(),
            "--data-dir".into(),
            d.clone(),
            "--user-dir".into(),
            u.clone(),
            "--offline".into(),
        ])
        .expect("enable developer");
        assert_eq!(
            load_persisted_config(&user_dir).enabled_packs,
            vec!["developer".to_string()]
        );

        // Disable developer pack offline
        cmd_packs(&[
            "disable".into(),
            "developer".into(),
            "--data-dir".into(),
            d.clone(),
            "--user-dir".into(),
            u.clone(),
            "--offline".into(),
        ])
        .expect("disable developer");
        assert!(load_persisted_config(&user_dir).enabled_packs.is_empty());

        // Offline habits list & forget work directly on UserStore without full Engine
        cmd_habits(&[
            "list".into(),
            "--data-dir".into(),
            d.clone(),
            "--user-dir".into(),
            u.clone(),
            "--offline".into(),
        ])
        .expect("offline habits list");
        cmd_habits(&[
            "forget".into(),
            "虎".into(),
            "--data-dir".into(),
            d,
            "--user-dir".into(),
            u,
            "--offline".into(),
        ])
        .expect("offline habits forget");

        let _ = fs::remove_dir_all(&root);
    }
}
