#![forbid(unsafe_code)]

use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde::Deserialize;
use tiger_core::compiled;
use tiger_core::{Engine, Session};
use tiger_types::{BenchmarkRecord, DecodeConfig, KeyAction};

const DEFAULT_DATA_DIR: &str = "data";
const DEFAULT_LEDGER_PATH: &str = "benchmarks/history.jsonl";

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

    --help, -h
        Show this help message."
    );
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
    let mut data_dir = PathBuf::from(DEFAULT_DATA_DIR);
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
    let had_compiled = data_dir.join("core.tigerdict").is_file();

    let t_load = Instant::now();
    let engine = Engine::load_from_dir(&data_dir)?;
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
    let initial_label = if had_compiled {
        "Initial load (existing cache)"
    } else {
        "Cold text load"
    };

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
    let mut data_dir = PathBuf::from(DEFAULT_DATA_DIR);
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
    let mut data_dir = PathBuf::from(DEFAULT_DATA_DIR);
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
