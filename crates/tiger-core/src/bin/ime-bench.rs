#![forbid(unsafe_code)]

//! General-purpose IME benchmark CLI for `tiger-mixed-ime`.
//!
//! Measures:
//! 1. Cold start time & process RSS (memory footprint)
//! 2. Conversion quality: Top-1 / Top-5 sentence accuracy, CER, KSPC
//! 3. Per-keystroke & commit latency (min / p50 / p95 / p99 / max / mean) + buffer-length buckets
//! 4. Realistic edit-trace stress throughput (typing + backspaces + commits)
//!
//! Usage:
//!   cargo run --release --bin ime-bench -- [OPTIONS]
//!
//! Options:
//!   --data <dir>         Data directory (default: ./data)
//!   --corpus <path>      Optional custom corpus (.json demo format, .tsv expected\tkeys, or .txt sentences)
//!   --iters <N>          Latency benchmark iterations over the corpus (default: 20)
//!   --warmup <N>         Warmup iterations before timing (default: 3)
//!   --stem2              Enable 1-jian 2-code stem (`enable_1jian_stem2 = true`)
//!   --with-learning      Enable SQLite user learning during commit timing (default: off to keep DB clean)
//!   --json               Output full report as JSON (ideal for CI regression diffing)
//!   --help               Show help

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use tiger_core::{AsyncEngineHost, Engine, Session};
use tiger_types::{DecodeConfig, InputMode, KeyAction};

#[derive(Debug, Clone)]
struct BenchArgs {
    data_dir: PathBuf,
    corpus_path: Option<PathBuf>,
    iters: usize,
    warmup: usize,
    stem2: bool,
    with_learning: bool,
    json_output: bool,
}

impl BenchArgs {
    fn parse() -> Result<Self, String> {
        let mut data_dir = PathBuf::from("data");
        let mut corpus_path = None;
        let mut iters = 20usize;
        let mut warmup = 3usize;
        let mut stem2 = false;
        let mut with_learning = false;
        let mut json_output = false;

        let args: Vec<String> = env::args().skip(1).collect();
        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--help" | "-h" => {
                    print_usage();
                    std::process::exit(0);
                }
                "--data" => {
                    i += 1;
                    let val = args.get(i).ok_or("--data requires a directory path")?;
                    data_dir = PathBuf::from(val);
                }
                "--corpus" => {
                    i += 1;
                    let val = args.get(i).ok_or("--corpus requires a file path")?;
                    corpus_path = Some(PathBuf::from(val));
                }
                "--iters" => {
                    i += 1;
                    let val = args.get(i).ok_or("--iters requires a number")?;
                    iters = val.parse().map_err(|_| format!("invalid --iters: {val}"))?;
                }
                "--warmup" => {
                    i += 1;
                    let val = args.get(i).ok_or("--warmup requires a number")?;
                    warmup = val.parse().map_err(|_| format!("invalid --warmup: {val}"))?;
                }
                "--stem2" => stem2 = true,
                "--with-learning" => with_learning = true,
                "--json" => json_output = true,
                other => return Err(format!("unknown argument: {other}")),
            }
            i += 1;
        }

        if iters == 0 {
            return Err("--iters must be >= 1".to_string());
        }

        Ok(Self {
            data_dir,
            corpus_path,
            iters,
            warmup,
            stem2,
            with_learning,
            json_output,
        })
    }
}

fn print_usage() {
    eprintln!(
        "\
ime-bench — tiger-mixed-ime Benchmark Harness

USAGE:
  cargo run --release --bin ime-bench -- [OPTIONS]

OPTIONS:
  --data <dir>         Path to data directory (default: ./data)
  --corpus <path>      Custom corpus (.json demo format, .tsv expected\\tkeys, or .txt sentences)
  --iters <N>          Timed iterations over corpus (default: 20)
  --warmup <N>         Warmup iterations before timing (default: 3)
  --stem2              Enable 1-jian 2-code stem mode
  --with-learning      Enable SQLite user learning during commit timing (default: off)
  --json               Emit machine-readable JSON report
  -h, --help           Show this help message"
    );
}

#[derive(Debug, Deserialize)]
struct DemoScenario {
    id: String,
    #[serde(default)]
    variants: Vec<DemoVariant>,
}

#[derive(Debug, Deserialize)]
struct DemoVariant {
    #[serde(default)]
    label: String,
    expected_output: String,
    keystrokes: String,
    #[serde(default)]
    keystrokes_stem2: Option<String>,
}

#[derive(Debug, Clone)]
struct EvalCase {
    id: String,
    expected: String,
    keystrokes: String,
}

#[derive(Debug, Serialize)]
struct LatencySummary {
    samples: usize,
    min_us: f64,
    p50_us: f64,
    p95_us: f64,
    p99_us: f64,
    max_us: f64,
    mean_us: f64,
}

#[derive(Debug, Serialize)]
struct BucketLatency {
    bucket: String,
    summary: LatencySummary,
}

#[derive(Debug, Serialize)]
struct Mismatch {
    id: String,
    expected: String,
    actual_top1: String,
    hit_rank: Option<usize>,
    keystrokes: String,
}

#[derive(Debug, Serialize)]
struct AccuracyReport {
    cases: usize,
    top1_hits: usize,
    top5_hits: usize,
    top1_rate: f64,
    top5_rate: f64,
    total_chars: usize,
    total_edit_distance: usize,
    cer: f64,
    char_accuracy: f64,
    total_keystrokes: usize,
    kspc: f64,
    mismatches: Vec<Mismatch>,
}

#[derive(Debug, Serialize)]
struct StressReport {
    total_actions: usize,
    elapsed_ms: f64,
    actions_per_sec: f64,
    prefix_reuse_eligible: usize,
    prefix_reuse_hits: usize,
    prefix_reuse_hit_rate: f64,
    rss_before_kb: Option<u64>,
    rss_after_kb: Option<u64>,
}

#[derive(Debug, Serialize)]
struct AsyncHostReport {
    commit_top1_hits: usize,
    commit_top1_rate: f64,
    fast_keystroke_latency: LatencySummary,
    commit_latency: LatencySummary,
    fast_keystroke_throughput_kps: f64,
}

#[derive(Debug, Serialize)]
struct BenchReport {
    cold_start_ms: f64,
    rss_after_load_kb: Option<u64>,
    has_fivegram: bool,
    has_neural_lm: bool,
    tiger_char_count: usize,
    tiger_code_entries: usize,
    en_word_count: usize,
    zh_bigram_count: usize,
    zh_trigram_count: usize,
    zh_phrase_count: usize,
    stem2_enabled: bool,
    learning_enabled: bool,
    iters: usize,
    accuracy: AccuracyReport,
    keystroke_latency: LatencySummary,
    commit_latency: LatencySummary,
    keystroke_throughput_kps: f64,
    latency_by_buffer_len: Vec<BucketLatency>,
    async_host: AsyncHostReport,
    stress: StressReport,
    stress_with_learning: StressReport,
}

fn current_rss_kb() -> Option<u64> {
    let pid = std::process::id().to_string();
    let out = Command::new("ps")
        .args(["-o", "rss=", "-p", &pid])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout);
    s.trim().parse::<u64>().ok()
}

fn load_cases(
    corpus_path: &Path,
    engine: &Engine,
    stem2: bool,
) -> Result<Vec<EvalCase>, String> {
    let raw = fs::read_to_string(corpus_path)
        .map_err(|e| format!("failed reading corpus {}: {e}", corpus_path.display()))?;

    let ext = corpus_path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    if ext == "json" {
        let scenarios: Vec<DemoScenario> = serde_json::from_str(&raw)
            .map_err(|e| format!("invalid JSON corpus {}: {e}", corpus_path.display()))?;
        let mut cases = Vec::new();
        for sc in scenarios {
            for (idx, v) in sc.variants.into_iter().enumerate() {
                let keys = if stem2 {
                    v.keystrokes_stem2.unwrap_or(v.keystrokes)
                } else {
                    v.keystrokes
                };
                let label = if v.label.is_empty() {
                    format!("{}#{}", sc.id, idx + 1)
                } else {
                    format!("{}: {}", sc.id, v.label)
                };
                cases.push(EvalCase {
                    id: label,
                    expected: v.expected_output,
                    keystrokes: keys,
                });
            }
        }
        return Ok(cases);
    }

    let mut cases = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some((expected, keys)) = trimmed.split_once('\t') {
            cases.push(EvalCase {
                id: format!("line_{}", idx + 1),
                expected: expected.trim().to_string(),
                keystrokes: keys.trim().to_string(),
            });
        } else {
            let encoded = engine.encode_sentence_hint(trimmed, stem2);
            if !encoded.is_empty() {
                cases.push(EvalCase {
                    id: format!("line_{}", idx + 1),
                    expected: trimmed.to_string(),
                    keystrokes: encoded,
                });
            }
        }
    }
    Ok(cases)
}

fn char_to_action(ch: char) -> KeyAction {
    match ch {
        ' ' => KeyAction::Space,
        '\n' => KeyAction::Enter,
        '\u{0008}' | '⌫' => KeyAction::Backspace,
        c => KeyAction::Char { ch: c },
    }
}

fn levenshtein_chars(a: &str, b: &str) -> usize {
    let av: Vec<char> = a.chars().collect();
    let bv: Vec<char> = b.chars().collect();
    if av.is_empty() {
        return bv.len();
    }
    if bv.is_empty() {
        return av.len();
    }
    let mut prev: Vec<usize> = (0..=bv.len()).collect();
    let mut curr = vec![0usize; bv.len() + 1];
    for (i, &ca) in av.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in bv.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1)
                .min(curr[j] + 1)
                .min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[bv.len()]
}

fn summarize_ns(samples_ns: &[u128]) -> LatencySummary {
    if samples_ns.is_empty() {
        return LatencySummary {
            samples: 0,
            min_us: 0.0,
            p50_us: 0.0,
            p95_us: 0.0,
            p99_us: 0.0,
            max_us: 0.0,
            mean_us: 0.0,
        };
    }
    let mut sorted = samples_ns.to_vec();
    sorted.sort_unstable();
    let n = sorted.len();
    let pct = |p: f64| -> f64 {
        let idx = ((n as f64 - 1.0) * p).round() as usize;
        sorted[idx.min(n - 1)] as f64 / 1000.0
    };
    let sum: u128 = sorted.iter().copied().sum();
    LatencySummary {
        samples: n,
        min_us: sorted[0] as f64 / 1000.0,
        p50_us: pct(0.50),
        p95_us: pct(0.95),
        p99_us: pct(0.99),
        max_us: sorted[n - 1] as f64 / 1000.0,
        mean_us: (sum as f64 / n as f64) / 1000.0,
    }
}

fn run_accuracy(engine: &Engine, cases: &[EvalCase], cfg: &DecodeConfig) -> AccuracyReport {
    let mut top1_hits = 0usize;
    let mut top5_hits = 0usize;
    let mut total_chars = 0usize;
    let mut total_edit_distance = 0usize;
    let mut total_keystrokes = 0usize;
    let mut mismatches = Vec::new();

    for case in cases {
        let mut session = Session::new(cfg.clone());
        let mut snap = session.snapshot(engine);
        for ch in case.keystrokes.chars() {
            snap = session.handle_key(engine, char_to_action(ch));
        }

        let top1 = snap
            .candidates
            .first()
            .map(|c| c.text.as_str())
            .unwrap_or("");
        let hit_rank = snap
            .candidates
            .iter()
            .take(5)
            .position(|c| c.text == case.expected)
            .map(|idx| idx + 1);

        if hit_rank == Some(1) {
            top1_hits += 1;
        } else {
            mismatches.push(Mismatch {
                id: case.id.clone(),
                expected: case.expected.clone(),
                actual_top1: top1.to_string(),
                hit_rank,
                keystrokes: case.keystrokes.clone(),
            });
        }
        if hit_rank.is_some() {
            top5_hits += 1;
        }

        total_chars += case.expected.chars().count();
        total_edit_distance += levenshtein_chars(&case.expected, top1);
        total_keystrokes += case.keystrokes.chars().count();
    }

    let n = cases.len().max(1) as f64;
    let chars_f = total_chars.max(1) as f64;
    let cer = total_edit_distance as f64 / chars_f;

    AccuracyReport {
        cases: cases.len(),
        top1_hits,
        top5_hits,
        top1_rate: top1_hits as f64 / n,
        top5_rate: top5_hits as f64 / n,
        total_chars,
        total_edit_distance,
        cer,
        char_accuracy: (1.0 - cer).max(0.0),
        total_keystrokes,
        kspc: total_keystrokes as f64 / chars_f,
        mismatches,
    }
}

fn run_latency(
    engine: &Engine,
    cases: &[EvalCase],
    cfg: &DecodeConfig,
    warmup: usize,
    iters: usize,
) -> (LatencySummary, LatencySummary, f64, Vec<BucketLatency>) {
    // Warmup
    for _ in 0..warmup {
        for case in cases {
            let mut session = Session::new(cfg.clone());
            for ch in case.keystrokes.chars() {
                let _ = session.handle_key(engine, char_to_action(ch));
            }
            let _ = session.handle_key(engine, KeyAction::Space);
        }
    }

    let mut key_samples_ns = Vec::new();
    let mut commit_samples_ns = Vec::new();
    let mut b_1_4 = Vec::new();
    let mut b_5_12 = Vec::new();
    let mut b_13_24 = Vec::new();
    let mut b_25_plus = Vec::new();

    let total_start = Instant::now();
    for _ in 0..iters {
        for case in cases {
            let mut session = Session::new(cfg.clone());
            for (pos, ch) in case.keystrokes.chars().enumerate() {
                let t0 = Instant::now();
                let _ = session.handle_key(engine, char_to_action(ch));
                let dt = t0.elapsed().as_nanos();
                key_samples_ns.push(dt);
                let len = pos + 1;
                match len {
                    1..=4 => b_1_4.push(dt),
                    5..=12 => b_5_12.push(dt),
                    13..=24 => b_13_24.push(dt),
                    _ => b_25_plus.push(dt),
                }
            }
            let t0 = Instant::now();
            let _ = session.handle_key(engine, KeyAction::Space);
            commit_samples_ns.push(t0.elapsed().as_nanos());
        }
    }
    let total_secs = total_start.elapsed().as_secs_f64().max(1e-9);
    let kps = key_samples_ns.len() as f64 / total_secs;

    let buckets = vec![
        BucketLatency {
            bucket: "1..=4 keys".to_string(),
            summary: summarize_ns(&b_1_4),
        },
        BucketLatency {
            bucket: "5..=12 keys".to_string(),
            summary: summarize_ns(&b_5_12),
        },
        BucketLatency {
            bucket: "13..=24 keys".to_string(),
            summary: summarize_ns(&b_13_24),
        },
        BucketLatency {
            bucket: "25+ keys".to_string(),
            summary: summarize_ns(&b_25_plus),
        },
    ];

    (
        summarize_ns(&key_samples_ns),
        summarize_ns(&commit_samples_ns),
        kps,
        buckets,
    )
}

fn run_async_host_latency(
    engine: Arc<Engine>,
    cases: &[EvalCase],
    cfg: &DecodeConfig,
    warmup: usize,
    iters: usize,
) -> AsyncHostReport {
    let host = AsyncEngineHost::new(engine);
    let sid = host.create_session(cfg.clone());

    for _ in 0..warmup {
        for case in cases {
            let _ = host.reset_session(sid, true);
            for ch in case.keystrokes.chars() {
                let _ = host.process_key_fast(sid, char_to_action(ch), false);
            }
            let _ = host.process_key_fast(sid, KeyAction::Space, false);
        }
    }

    let mut fast_key_ns = Vec::new();
    let mut commit_ns = Vec::new();
    let mut commit_top1_hits = 0usize;

    let total_start = Instant::now();
    for iter_idx in 0..iters {
        for case in cases {
            let _ = host.reset_session(sid, true);
            for ch in case.keystrokes.chars() {
                let t0 = Instant::now();
                let _ = host.process_key_fast(sid, char_to_action(ch), false);
                fast_key_ns.push(t0.elapsed().as_nanos());
            }
            let t0 = Instant::now();
            let snap = host.process_key_fast(sid, KeyAction::Space, false);
            commit_ns.push(t0.elapsed().as_nanos());
            if iter_idx == 0 {
                if let Some(s) = snap {
                    if s.committed.as_deref() == Some(case.expected.as_str()) {
                        commit_top1_hits += 1;
                    }
                }
            }
        }
    }
    let total_secs = total_start.elapsed().as_secs_f64().max(1e-9);
    let fast_kps = fast_key_ns.len() as f64 / total_secs;
    let n_cases = cases.len().max(1) as f64;

    AsyncHostReport {
        commit_top1_hits,
        commit_top1_rate: commit_top1_hits as f64 / n_cases,
        fast_keystroke_latency: summarize_ns(&fast_key_ns),
        commit_latency: summarize_ns(&commit_ns),
        fast_keystroke_throughput_kps: fast_kps,
    }
}

fn run_stress(engine: &Engine, cases: &[EvalCase], cfg: &DecodeConfig, iters: usize) -> StressReport {
    let rss_before_kb = current_rss_kb();
    let mut session = Session::new(cfg.clone());
    let mut total_actions = 0usize;
    let mut prefix_reuse_eligible = 0usize;
    let mut prefix_reuse_hits = 0usize;
    let start = Instant::now();

    let mut observe_step =
        |sess: &Session, prev_mode: InputMode, prev_keys: usize, snap: &tiger_types::SessionSnapshot| {
            let cur_keys = snap.active_key_count;
            let stem2_boundary = cfg.enable_1jian_stem2 && ((prev_keys == 2) != (cur_keys == 2));
            if snap.committed.is_none()
                && prev_mode == InputMode::DualTrack
                && snap.mode == InputMode::DualTrack
                && prev_keys >= 2
                && cur_keys >= 2
                && !stem2_boundary
            {
                prefix_reuse_eligible += 1;
                if sess.last_prefix_reused_keys() > 0 {
                    prefix_reuse_hits += 1;
                }
            }
        };

    for _ in 0..iters {
        for (case_idx, case) in cases.iter().enumerate() {
            let chars: Vec<char> = case.keystrokes.chars().collect();
            let mid = chars.len() / 2;
            let mut prev_mode = InputMode::Idle;
            let mut prev_keys = 0usize;

            for &ch in &chars[..mid] {
                let snap = session.handle_key(engine, char_to_action(ch));
                observe_step(&session, prev_mode, prev_keys, &snap);
                prev_mode = snap.mode;
                prev_keys = snap.active_key_count;
                total_actions += 1;
            }
            // Simulate realistic mid-sentence typo + 2 backspaces + retype
            for act in [
                KeyAction::Char { ch: 'q' },
                KeyAction::Char { ch: 'z' },
                KeyAction::Backspace,
                KeyAction::Backspace,
            ] {
                let snap = session.handle_key(engine, act);
                observe_step(&session, prev_mode, prev_keys, &snap);
                prev_mode = snap.mode;
                prev_keys = snap.active_key_count;
                total_actions += 1;
            }

            for &ch in &chars[mid..] {
                let snap = session.handle_key(engine, char_to_action(ch));
                observe_step(&session, prev_mode, prev_keys, &snap);
                prev_mode = snap.mode;
                prev_keys = snap.active_key_count;
                total_actions += 1;
            }
            // Exercise active #2 candidate selection periodically when learning is enabled
            // so `store.revision()` advances on real user overrides during the edit trace.
            let commit_act = if cfg.enable_user_learning && case_idx % 8 == 7 && prev_keys >= 4 {
                KeyAction::SelectCandidate { index: 2 }
            } else {
                KeyAction::Space
            };
            let snap = session.handle_key(engine, commit_act);
            total_actions += 1;
            if snap.active_key_count > 0 {
                let _ = session.handle_key(engine, KeyAction::Space);
                total_actions += 1;
            }
        }
        session.reset(true, engine);
    }

    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let actions_per_sec = total_actions as f64 / (elapsed_ms / 1000.0).max(1e-9);
    let prefix_reuse_hit_rate = if prefix_reuse_eligible > 0 {
        prefix_reuse_hits as f64 / prefix_reuse_eligible as f64
    } else {
        1.0
    };
    let rss_after_kb = current_rss_kb();

    StressReport {
        total_actions,
        elapsed_ms,
        actions_per_sec,
        prefix_reuse_eligible,
        prefix_reuse_hits,
        prefix_reuse_hit_rate,
        rss_before_kb,
        rss_after_kb,
    }
}

fn print_human_report(r: &BenchReport) {
    println!("=== tiger-mixed-ime Benchmark ===");
    println!(
        "Cold start   : {:.2} ms  | Fivegram: {}  | Neural: {}  | RSS: {}",
        r.cold_start_ms,
        if r.has_fivegram { "ON" } else { "OFF" },
        if r.has_neural_lm { "ON" } else { "OFF" },
        r.rss_after_load_kb
            .map(|kb| format!("{:.1} MB", kb as f64 / 1024.0))
            .unwrap_or_else(|| "n/a".to_string())
    );
    println!(
        "Dictionary   : {} chars ({} entries), {} EN words, {} bigrams, {} trigrams, {} phrases",
        r.tiger_char_count,
        r.tiger_code_entries,
        r.en_word_count,
        r.zh_bigram_count,
        r.zh_trigram_count,
        r.zh_phrase_count
    );
    println!(
        "Config       : stem2={}, learning={}, iters={}",
        r.stem2_enabled, r.learning_enabled, r.iters
    );

    println!("\n--- 1. Conversion Quality ({} cases) ---", r.accuracy.cases);
    println!(
        "Top-1 Exact  : {}/{} ({:.2}%)",
        r.accuracy.top1_hits,
        r.accuracy.cases,
        r.accuracy.top1_rate * 100.0
    );
    println!(
        "Top-5 Hit    : {}/{} ({:.2}%)",
        r.accuracy.top5_hits,
        r.accuracy.cases,
        r.accuracy.top5_rate * 100.0
    );
    println!(
        "Char Acc/CER : {:.2}% accuracy (CER {:.2}%, edit_dist={}/{})",
        r.accuracy.char_accuracy * 100.0,
        r.accuracy.cer * 100.0,
        r.accuracy.total_edit_distance,
        r.accuracy.total_chars
    );
    println!(
        "Efficiency   : {:.3} KSPC ({} keys / {} chars)",
        r.accuracy.kspc, r.accuracy.total_keystrokes, r.accuracy.total_chars
    );

    if !r.accuracy.mismatches.is_empty() {
        println!("\nMismatches ({}):", r.accuracy.mismatches.len());
        for m in r.accuracy.mismatches.iter().take(15) {
            let rank_str = m
                .hit_rank
                .map(|rk| format!("#{rk}"))
                .unwrap_or_else(|| "miss".to_string());
            println!(
                "  [{}] expected={} | got={} (rank: {})",
                m.id, m.expected, m.actual_top1, rank_str
            );
        }
        if r.accuracy.mismatches.len() > 15 {
            println!("  ... and {} more", r.accuracy.mismatches.len() - 15);
        }
    }

    println!("\n--- 2. Latency & Throughput ---");
    let ks = &r.keystroke_latency;
    println!(
        "Keystroke    : p50={:.1} µs | p95={:.1} µs | p99={:.1} µs | max={:.1} µs | mean={:.1} µs (n={})",
        ks.p50_us, ks.p95_us, ks.p99_us, ks.max_us, ks.mean_us, ks.samples
    );
    let cm = &r.commit_latency;
    println!(
        "Commit(Space): p50={:.1} µs | p95={:.1} µs | p99={:.1} µs | max={:.1} µs | mean={:.1} µs (n={})",
        cm.p50_us, cm.p95_us, cm.p99_us, cm.max_us, cm.mean_us, cm.samples
    );
    println!("Throughput   : {:.0} keys/sec", r.keystroke_throughput_kps);

    let ah = &r.async_host;
    let fks = &ah.fast_keystroke_latency;
    let acm = &ah.commit_latency;
    println!("\n--- 2b. Two-Phase AsyncEngineHost (Preemptible Stage-2) ---");
    println!(
        "Fast Key     : p50={:.1} µs | p95={:.1} µs | p99={:.1} µs | max={:.1} µs | mean={:.1} µs (n={})",
        fks.p50_us, fks.p95_us, fks.p99_us, fks.max_us, fks.mean_us, fks.samples
    );
    println!(
        "Async Commit : p50={:.1} µs | p95={:.1} µs | p99={:.1} µs | max={:.1} µs | mean={:.1} µs (n={})",
        acm.p50_us, acm.p95_us, acm.p99_us, acm.max_us, acm.mean_us, acm.samples
    );
    println!(
        "Commit Top-1 : {}/{} ({:.2}%)  | Fast Throughput: {:.0} keys/sec",
        ah.commit_top1_hits,
        r.accuracy.cases,
        ah.commit_top1_rate * 100.0,
        ah.fast_keystroke_throughput_kps
    );

    println!("\nLatency by Preedit Buffer Length:");
    for b in &r.latency_by_buffer_len {
        if b.summary.samples == 0 {
            continue;
        }
        println!(
            "  {:<12} p50={:>7.1} µs | p95={:>7.1} µs | p99={:>7.1} µs | max={:>7.1} µs (n={})",
            b.bucket,
            b.summary.p50_us,
            b.summary.p95_us,
            b.summary.p99_us,
            b.summary.max_us,
            b.summary.samples
        );
    }

    println!("\n--- 3. Edit-Trace Stress (with Backspaces) ---");
    let st = &r.stress;
    println!(
        "Actions      : {} in {:.1} ms ({:.0} actions/sec)",
        st.total_actions, st.elapsed_ms, st.actions_per_sec
    );
    println!(
        "PrefixReuse  : {}/{} ({:.2}%)",
        st.prefix_reuse_hits,
        st.prefix_reuse_eligible,
        st.prefix_reuse_hit_rate * 100.0
    );
    if let (Some(before), Some(after)) = (st.rss_before_kb, st.rss_after_kb) {
        let delta_kb = after as i64 - before as i64;
        println!(
            "RSS Delta    : {:.1} MB -> {:.1} MB ({:+} KB)",
            before as f64 / 1024.0,
            after as f64 / 1024.0,
            delta_kb
        );
    }

    println!("\n--- 3b. Edit-Trace Stress (enable_user_learning = true) ---");
    let stl = &r.stress_with_learning;
    println!(
        "Actions      : {} in {:.1} ms ({:.0} actions/sec)",
        stl.total_actions, stl.elapsed_ms, stl.actions_per_sec
    );
    println!(
        "PrefixReuse  : {}/{} ({:.2}%)",
        stl.prefix_reuse_hits,
        stl.prefix_reuse_eligible,
        stl.prefix_reuse_hit_rate * 100.0
    );
}

fn main() {
    let args = match BenchArgs::parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}\n");
            print_usage();
            std::process::exit(2);
        }
    };

    let temp_user_dir = env::temp_dir().join(format!("tiger_ime_bench_{}", std::process::id()));
    let _ = fs::remove_dir_all(&temp_user_dir);
    let t_load = Instant::now();
    let engine = match Engine::load_from_dir_with_user_dir(&args.data_dir, Some(&temp_user_dir)) {
        Ok(e) => e,
        Err(e) => {
            let _ = fs::remove_dir_all(&temp_user_dir);
            eprintln!("failed to load engine from {}: {e}", args.data_dir.display());
            std::process::exit(1);
        }
    };
    let cold_start_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let rss_after_load_kb = current_rss_kb();
    let stats = engine.stats();

    let corpus_path = args
        .corpus_path
        .unwrap_or_else(|| args.data_dir.join("demo_sentences.json"));
    let cases = match load_cases(&corpus_path, &engine, args.stem2) {
        Ok(c) if !c.is_empty() => c,
        Ok(_) => {
            eprintln!("corpus {} produced 0 evaluation cases", corpus_path.display());
            std::process::exit(1);
        }
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };

    let mut cfg = DecodeConfig::default();
    cfg.enable_1jian_stem2 = args.stem2;
    cfg.enable_user_learning = args.with_learning;

    let engine = Arc::new(engine);
    let accuracy = run_accuracy(&engine, &cases, &cfg);
    let (keystroke_latency, commit_latency, keystroke_throughput_kps, latency_by_buffer_len) =
        run_latency(&engine, &cases, &cfg, args.warmup, args.iters);
    let async_host =
        run_async_host_latency(Arc::clone(&engine), &cases, &cfg, args.warmup, args.iters);
    let stress = run_stress(&engine, &cases, &cfg, args.iters);
    let stress_with_learning = if args.with_learning {
        let _ = engine.clear_user_habits(false, false);
        run_stress(&engine, &cases, &cfg, args.iters)
    } else {
        let mut learn_cfg = cfg.clone();
        learn_cfg.enable_user_learning = true;
        let out = run_stress(&engine, &cases, &learn_cfg, args.iters);
        let _ = engine.clear_user_habits(false, false);
        out
    };
    let _ = fs::remove_dir_all(&temp_user_dir);

    let report = BenchReport {
        cold_start_ms,
        rss_after_load_kb,
        has_fivegram: stats.has_fivegram,
        has_neural_lm: stats.has_neural,
        tiger_char_count: stats.tiger_char_count,
        tiger_code_entries: stats.tiger_code_entries,
        en_word_count: stats.en_word_count,
        zh_bigram_count: stats.zh_bigram_count,
        zh_trigram_count: stats.zh_trigram_count,
        zh_phrase_count: stats.zh_phrase_count,
        stem2_enabled: args.stem2,
        learning_enabled: args.with_learning,
        iters: args.iters,
        accuracy,
        keystroke_latency,
        commit_latency,
        keystroke_throughput_kps,
        latency_by_buffer_len,
        async_host,
        stress,
        stress_with_learning,
    };

    if args.json_output {
        println!("{}", serde_json::to_string_pretty(&report).unwrap());
    } else {
        print_human_report(&report);
    }
}
