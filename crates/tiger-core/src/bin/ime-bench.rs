#![forbid(unsafe_code)]

mod bench_common;

use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use bench_common::{char_to_action, levenshtein_chars, percentile_us, ArgCursor};
use serde::{Deserialize, Serialize};
use tiger_core::{AsyncEngineHost, Engine, Session};
use tiger_types::{DecodeConfig, InputMode, KeyAction};

const DEFAULT_2CODE_PACED_MS: u64 = 90;
const MAX_PACED_CASES: usize = 4;
const BUILTIN_2CODE_CASES: &[(&str, &str)] = &[
    ("2code_builtin: 她的鞋底总是有一边", "她的鞋底总是有一边"),
    ("2code_builtin: 回改过一次", "回改过一次"),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CodeMode {
    Standard,
    TwoCode,
}

impl CodeMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::TwoCode => "2code",
        }
    }

    fn parse(s: &str) -> Result<Self, String> {
        match s {
            "standard" | "std" | "234" => Ok(Self::Standard),
            "2code" | "two" | "2" => Ok(Self::TwoCode),
            _ => Err(format!("invalid --code-mode '{s}' (expected: standard | 2code)")),
        }
    }
}

#[derive(Debug, Clone)]
struct BenchArgs {
    data_dir: PathBuf,
    corpus_path: Option<PathBuf>,
    code_mode: CodeMode,
    paced_ms: u64,
    iters: usize,
    warmup: usize,
    with_learning: bool,
    json_output: bool,
}

impl BenchArgs {
    fn parse() -> Result<Self, String> {
        Self::parse_from(env::args().skip(1))
    }

    fn parse_from<I: IntoIterator<Item = String>>(iter: I) -> Result<Self, String> {
        let (mut data_dir, mut corpus_path) = (PathBuf::from("data"), None);
        let mut code_mode = CodeMode::Standard;
        let mut paced_ms_opt: Option<u64> = None;
        let (mut iters, mut warmup) = (20usize, 3usize);
        let (mut with_learning, mut json_output) = (false, false);
        let mut cur = ArgCursor::new(iter);
        while let Some(flag) = cur.next_flag() {
            match flag {
                "--help" | "-h" => { print_usage(); std::process::exit(0); }
                "--data" => data_dir = cur.path("--data")?,
                "--corpus" => corpus_path = Some(cur.path("--corpus")?),
                "--code-mode" => code_mode = CodeMode::parse(cur.val("--code-mode")?)?,
                "--paced-ms" => paced_ms_opt = Some(cur.parse_val("--paced-ms")?),
                "--iters" => iters = cur.parse_val("--iters")?,
                "--warmup" => warmup = cur.parse_val("--warmup")?,
                "--with-learning" => with_learning = true,
                "--json" => json_output = true,
                other => return Err(format!("unknown argument: {other}")),
            }
        }
        if iters == 0 { return Err("--iters must be >= 1".to_string()); }
        let paced_ms = paced_ms_opt.unwrap_or(match code_mode {
            CodeMode::Standard => 0,
            CodeMode::TwoCode => DEFAULT_2CODE_PACED_MS,
        });
        Ok(Self {
            data_dir,
            corpus_path,
            code_mode,
            paced_ms,
            iters,
            warmup,
            with_learning,
            json_output,
        })
    }
}

fn print_usage() {
    eprintln!(
        "ime-bench — tiger-mixed-ime Benchmark Harness\n\n\
USAGE:\n  cargo run --release --bin ime-bench -- [OPTIONS]\n\n\
OPTIONS:\n\
  --data <dir>         Path to data directory (default: ./data)\n\
  --corpus <path>      Custom corpus (.json demo format, .tsv expected\\tkeys, or .txt sentences)\n\
  --code-mode <mode>   Tiger encoding mode: standard | 2code (default: standard)\n\
  --paced-ms <ms>      Inter-key sleep for paced async commit benchmark (default: 0 for standard, 90 for 2code)\n\
  --iters <N>          Timed iterations over corpus (default: 20)\n\
  --warmup <N>         Warmup iterations before timing (default: 3)\n\
  --with-learning      Enable SQLite user learning during commit timing (default: off)\n\
  --json               Emit machine-readable JSON report\n\
  -h, --help           Show this help message"
    );
}

#[derive(Debug, Deserialize)]
struct DemoScenario { id: String, #[serde(default)] variants: Vec<DemoVariant> }

#[derive(Debug, Deserialize)]
struct DemoVariant {
    #[serde(default)] label: String,
    expected_output: String,
    keystrokes: String,
}

#[derive(Debug, Clone)]
struct EvalCase { id: String, expected: String, keystrokes: String }

#[derive(Debug, Default, Serialize)]
struct LatencySummary { samples: usize, min_us: f64, p50_us: f64, p95_us: f64, p99_us: f64, max_us: f64, mean_us: f64 }

#[derive(Debug, Serialize)]
struct BucketLatency { bucket: String, summary: LatencySummary }

#[derive(Debug, Serialize)]
struct Mismatch { id: String, expected: String, actual_top1: String, hit_rank: Option<usize>, keystrokes: String }

#[derive(Debug, Serialize)]
struct AccuracyReport {
    cases: usize, top1_hits: usize, top5_hits: usize, top1_rate: f64, top5_rate: f64,
    total_chars: usize, total_edit_distance: usize, cer: f64, char_accuracy: f64,
    total_keystrokes: usize, kspc: f64, mismatches: Vec<Mismatch>,
}

#[derive(Debug, Serialize)]
struct StressReport {
    total_actions: usize, elapsed_ms: f64, actions_per_sec: f64,
    prefix_reuse_eligible: usize, prefix_reuse_hits: usize, prefix_reuse_hit_rate: f64,
    rss_before_kb: Option<u64>, rss_after_kb: Option<u64>,
}

#[derive(Debug, Serialize)]
struct AsyncHostReport {
    commit_top1_hits: usize,
    commit_top1_rate: f64,
    fast_keystroke_latency: LatencySummary,
    commit_latency: LatencySummary,
    #[serde(skip_serializing_if = "Option::is_none")]
    paced_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    paced_commit_latency: Option<LatencySummary>,
    join_hits: u64,
    takeover_hits: u64,
    odd_key_exemptions: u64,
    fast_keystroke_throughput_kps: f64,
}

#[derive(Debug, Serialize)]
struct BenchReport {
    code_mode: String,
    cold_start_ms: f64, warm_load_ms: Option<f64>, rss_after_load_kb: Option<u64>,
    dirty_footprint_after_load_kb: Option<u64>, dirty_footprint_after_stress_kb: Option<u64>,
    has_fivegram: bool, has_neural_lm: bool,
    tiger_char_count: usize, tiger_code_entries: usize, en_word_count: usize,
    zh_bigram_count: usize, zh_trigram_count: usize, zh_phrase_count: usize,
    learning_enabled: bool, iters: usize,
    accuracy: AccuracyReport, keystroke_latency: LatencySummary, commit_latency: LatencySummary,
    keystroke_throughput_kps: f64, latency_by_buffer_len: Vec<BucketLatency>,
    async_host: AsyncHostReport, stress: StressReport, stress_with_learning: StressReport,
}

fn current_rss_kb() -> Option<u64> {
    let out = Command::new("ps").args(["-o", "rss=", "-p", &std::process::id().to_string()]).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().parse().ok()).flatten()
}

#[cfg(target_os = "macos")]
fn parse_memory_kb(value: &str) -> Option<u64> {
    let value = value.trim();
    let split = value.find(|c: char| !c.is_ascii_digit() && c != '.')?;
    let amount: f64 = value[..split].parse().ok()?;
    let multiplier = match value[split..].trim().to_ascii_uppercase().as_str() {
        "K" | "KB" => 1.0,
        "M" | "MB" => 1024.0,
        "G" | "GB" => 1024.0 * 1024.0,
        _ => return None,
    };
    (amount.is_finite() && amount >= 0.0).then_some((amount * multiplier).round() as u64)
}

fn current_dirty_footprint_kb() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        let output = Command::new("vmmap")
            .args(["-summary", &std::process::id().to_string()])
            .output().ok()?;
        if !output.status.success() { return None; }
        let summary = String::from_utf8_lossy(&output.stdout);
        return summary.lines().find_map(|line| {
            line.trim().strip_prefix("Physical footprint:").and_then(parse_memory_kb)
        });
    }
    #[cfg(target_os = "linux")]
    {
        let summary = fs::read_to_string("/proc/self/smaps_rollup").ok()?;
        return summary.lines().find_map(|line| {
            line.strip_prefix("Private_Dirty:")?
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()
        });
    }
    #[allow(unreachable_code)]
    None
}

fn is_cjk(c: char) -> bool {
    matches!(c as u32, 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x2EBEF)
}

fn encode_2code_sentence(engine: &Engine, sentence: &str) -> Option<String> {
    let (mut out, mut ascii_buf) = (String::new(), String::new());
    let flush_ascii = |buf: &mut String, out: &mut String| {
        if !buf.is_empty() {
            out.push_str(&engine.encode_sentence_hint(buf, false));
            buf.clear();
        }
    };
    for ch in sentence.chars() {
        if is_cjk(ch) {
            flush_ascii(&mut ascii_buf, &mut out);
            let info = engine.lookup_chars(&ch.to_string(), true);
            let codes = info.first().map(|i| &i.codes).filter(|c| !c.is_empty())?;
            let chosen = codes
                .iter()
                .find(|b| b.code.len() == 2)
                .map_or_else(|| codes[0].code.chars().take(2).collect(), |b| b.code.clone());
            out.push_str(&chosen);
        } else if ch != ' ' || !ascii_buf.is_empty() {
            ascii_buf.push(ch);
        }
    }
    flush_ascii(&mut ascii_buf, &mut out);
    (!out.is_empty() && out.is_ascii()).then_some(out)
}

fn load_cases(
    corpus_path: &Path,
    is_default_corpus: bool,
    code_mode: CodeMode,
    engine: &Engine,
) -> Result<Vec<EvalCase>, String> {
    let raw = fs::read_to_string(corpus_path).map_err(|e| format!("failed reading corpus {}: {e}", corpus_path.display()))?;
    if corpus_path.extension().and_then(|s| s.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("json")) {
        let scenarios: Vec<DemoScenario> = serde_json::from_str(&raw).map_err(|e| format!("invalid JSON corpus {}: {e}", corpus_path.display()))?;
        if code_mode == CodeMode::TwoCode {
            let mut cases = Vec::new();
            let mut seen = HashSet::new();
            if is_default_corpus {
                for &(id, sentence) in BUILTIN_2CODE_CASES {
                    if seen.insert(sentence.to_string()) {
                        if let Some(keys) = encode_2code_sentence(engine, sentence) {
                            cases.push(EvalCase {
                                id: id.to_string(),
                                expected: sentence.to_string(),
                                keystrokes: keys,
                            });
                        }
                    }
                }
            }
            for sc in scenarios {
                for (idx, v) in sc.variants.into_iter().enumerate() {
                    if is_default_corpus && !v.expected_output.chars().all(is_cjk) {
                        continue;
                    }
                    if !seen.insert(v.expected_output.clone()) {
                        continue;
                    }
                    if let Some(keys) = encode_2code_sentence(engine, &v.expected_output) {
                        cases.push(EvalCase {
                            id: format!("{}#{}[2code]", sc.id, idx + 1),
                            expected: v.expected_output,
                            keystrokes: keys,
                        });
                    }
                }
            }
            return Ok(cases);
        }

        let mut cases = Vec::new();
        for sc in scenarios {
            for (idx, v) in sc.variants.into_iter().enumerate() {
                cases.push(EvalCase {
                    id: if v.label.is_empty() { format!("{}#{}", sc.id, idx + 1) } else { format!("{}: {}", sc.id, v.label) },
                    expected: v.expected_output,
                    keystrokes: v.keystrokes,
                });
            }
        }
        return Ok(cases);
    }

    let mut cases = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') { continue; }
        if let Some((expected, keys)) = trimmed.split_once('\t') {
            let exp = expected.trim();
            let keystrokes = match code_mode {
                CodeMode::Standard => keys.trim().to_string(),
                CodeMode::TwoCode => encode_2code_sentence(engine, exp).unwrap_or_else(|| keys.trim().to_string()),
            };
            cases.push(EvalCase { id: format!("line_{}", idx + 1), expected: exp.to_string(), keystrokes });
        } else {
            let encoded = match code_mode {
                CodeMode::Standard => Some(engine.encode_sentence_hint(trimmed, false)),
                CodeMode::TwoCode => encode_2code_sentence(engine, trimmed),
            };
            if let Some(encoded) = encoded.filter(|s| !s.is_empty()) {
                cases.push(EvalCase { id: format!("line_{}", idx + 1), expected: trimmed.to_string(), keystrokes: encoded });
            }
        }
    }
    Ok(cases)
}

fn summarize_ns(samples_ns: &[u128]) -> LatencySummary {
    if samples_ns.is_empty() { return LatencySummary::default(); }
    let mut sorted = samples_ns.to_vec();
    sorted.sort_unstable();
    let (n, sum) = (sorted.len(), sorted.iter().copied().sum::<u128>());
    LatencySummary {
        samples: n, min_us: sorted[0] as f64 / 1000.0,
        p50_us: percentile_us(&sorted, 0.50), p95_us: percentile_us(&sorted, 0.95), p99_us: percentile_us(&sorted, 0.99),
        max_us: sorted[n - 1] as f64 / 1000.0, mean_us: (sum as f64 / n as f64) / 1000.0,
    }
}

fn run_accuracy(engine: &Engine, cases: &[EvalCase], cfg: &DecodeConfig) -> AccuracyReport {
    let (mut top1_hits, mut top5_hits, mut total_chars, mut total_edit_distance, mut total_keystrokes) = (0, 0, 0, 0, 0);
    let mut mismatches = Vec::new();
    for case in cases {
        let mut session = Session::new(cfg.clone());
        let mut snap = session.snapshot(engine);
        for ch in case.keystrokes.chars() { snap = session.handle_key(engine, char_to_action(ch)); }
        let top1 = snap.candidates.first().map_or("", |c| c.text.as_str());
        let hit_rank = snap.candidates.iter().take(5).position(|c| c.text == case.expected).map(|i| i + 1);
        if hit_rank == Some(1) {
            top1_hits += 1;
        } else {
            mismatches.push(Mismatch { id: case.id.clone(), expected: case.expected.clone(), actual_top1: top1.to_string(), hit_rank, keystrokes: case.keystrokes.clone() });
        }
        top5_hits += usize::from(hit_rank.is_some());
        total_chars += case.expected.chars().count();
        total_edit_distance += levenshtein_chars(&case.expected, top1);
        total_keystrokes += case.keystrokes.chars().count();
    }
    let (n, chars_f) = (cases.len().max(1) as f64, total_chars.max(1) as f64);
    let cer = total_edit_distance as f64 / chars_f;
    AccuracyReport {
        cases: cases.len(), top1_hits, top5_hits, top1_rate: top1_hits as f64 / n, top5_rate: top5_hits as f64 / n,
        total_chars, total_edit_distance, cer, char_accuracy: (1.0 - cer).max(0.0),
        total_keystrokes, kspc: total_keystrokes as f64 / chars_f, mismatches,
    }
}

fn run_latency(engine: &Engine, cases: &[EvalCase], cfg: &DecodeConfig, warmup: usize, iters: usize) -> (LatencySummary, LatencySummary, f64, Vec<BucketLatency>) {
    for _ in 0..warmup {
        for case in cases {
            let mut session = Session::new(cfg.clone());
            for ch in case.keystrokes.chars() { let _ = session.handle_key(engine, char_to_action(ch)); }
            let _ = session.handle_key(engine, KeyAction::Space);
        }
    }
    let (mut key_ns, mut commit_ns) = (Vec::new(), Vec::new());
    let mut bucket_ns: [Vec<u128>; 4] = std::array::from_fn(|_| Vec::new());
    let total_start = Instant::now();
    for _ in 0..iters {
        for case in cases {
            let mut session = Session::new(cfg.clone());
            for (pos, ch) in case.keystrokes.chars().enumerate() {
                let t0 = Instant::now();
                let _ = session.handle_key(engine, char_to_action(ch));
                let dt = t0.elapsed().as_nanos();
                key_ns.push(dt);
                bucket_ns[match pos + 1 { 1..=4 => 0, 5..=12 => 1, 13..=24 => 2, _ => 3 }].push(dt);
            }
            let t0 = Instant::now();
            let _ = session.handle_key(engine, KeyAction::Space);
            commit_ns.push(t0.elapsed().as_nanos());
        }
    }
    let kps = key_ns.len() as f64 / total_start.elapsed().as_secs_f64().max(1e-9);
    let buckets = ["1..=4 keys", "5..=12 keys", "13..=24 keys", "25+ keys"]
        .iter().zip(bucket_ns.iter()).map(|(l, v)| BucketLatency { bucket: l.to_string(), summary: summarize_ns(v) }).collect();
    (summarize_ns(&key_ns), summarize_ns(&commit_ns), kps, buckets)
}

fn run_async_host_latency(
    engine: Arc<Engine>,
    cases: &[EvalCase],
    cfg: &DecodeConfig,
    warmup: usize,
    iters: usize,
    paced_ms: u64,
) -> AsyncHostReport {
    let host = AsyncEngineHost::new(engine);
    let sid = host.create_session(cfg.clone());
    for _ in 0..warmup {
        for case in cases {
            let _ = host.reset_session(sid, true);
            for ch in case.keystrokes.chars() { let _ = host.process_key_fast(sid, char_to_action(ch), false); }
            let _ = host.process_key_fast(sid, KeyAction::Space, false);
        }
    }
    // Snapshot stats after warmup so reported counters reflect only timed runs (not warmup).
    let stats_before_timed = host.stats();
    let (mut fast_key_ns, mut commit_ns, mut commit_top1_hits) = (Vec::new(), Vec::new(), 0usize);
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
            if iter_idx == 0 && snap.is_some_and(|s| s.committed.as_deref() == Some(case.expected.as_str())) {
                commit_top1_hits += 1;
            }
        }
    }
    let fast_keystroke_throughput_kps = fast_key_ns.len() as f64 / total_start.elapsed().as_secs_f64().max(1e-9);

    let (paced_ms_report, paced_commit_latency) = if paced_ms > 0 {
        let interval = Duration::from_millis(paced_ms);
        let mut paced_commit_ns = Vec::new();
        for (idx, case) in cases.iter().take(MAX_PACED_CASES).enumerate() {
            let _ = host.reset_session(sid, true);
            let chars: Vec<char> = case.keystrokes.chars().collect();
            for &ch in &chars {
                let _ = host.process_key_fast(sid, char_to_action(ch), false);
                thread::sleep(interval);
            }
            // Exercise tail Backspace + retype before Space on half the representative subset.
            if idx % 2 == 1 {
                if let Some(&last_ch) = chars.last() {
                    let _ = host.process_key_fast(sid, KeyAction::Backspace, false);
                    thread::sleep(interval);
                    let _ = host.process_key_fast(sid, char_to_action(last_ch), false);
                    thread::sleep(interval);
                }
            }
            let t0 = Instant::now();
            let _ = host.process_key_fast(sid, KeyAction::Space, false);
            paced_commit_ns.push(t0.elapsed().as_nanos());
        }
        (Some(paced_ms), Some(summarize_ns(&paced_commit_ns)))
    } else {
        (None, None)
    };

    let stats_after_timed = host.stats();
    AsyncHostReport {
        commit_top1_hits,
        commit_top1_rate: commit_top1_hits as f64 / cases.len().max(1) as f64,
        fast_keystroke_latency: summarize_ns(&fast_key_ns),
        commit_latency: summarize_ns(&commit_ns),
        paced_ms: paced_ms_report,
        paced_commit_latency,
        join_hits: stats_after_timed.join_hits.saturating_sub(stats_before_timed.join_hits),
        takeover_hits: stats_after_timed.takeover_hits.saturating_sub(stats_before_timed.takeover_hits),
        odd_key_exemptions: stats_after_timed.odd_key_exemptions.saturating_sub(stats_before_timed.odd_key_exemptions),
        fast_keystroke_throughput_kps,
    }
}

fn run_stress(engine: &Engine, cases: &[EvalCase], cfg: &DecodeConfig, iters: usize) -> StressReport {
    let rss_before_kb = current_rss_kb();
    let mut session = Session::new(cfg.clone());
    let start = Instant::now();

    let step = |sess: &mut Session, act: KeyAction, prev_mode: &mut InputMode, prev_keys: &mut usize, counts: &mut (usize, usize, usize)| {
        let snap = sess.handle_key(engine, act);
        let cur_keys = snap.active_key_count;
        if snap.committed.is_none() && *prev_mode == InputMode::DualTrack && snap.mode == InputMode::DualTrack && *prev_keys >= 2 && cur_keys >= 2 {
            counts.1 += 1;
            counts.2 += usize::from(sess.last_prefix_reused_keys() > 0);
        }
        *prev_mode = snap.mode;
        *prev_keys = cur_keys;
        counts.0 += 1;
    };

    let mut counts = (0usize, 0usize, 0usize);
    for _ in 0..iters {
        for (case_idx, case) in cases.iter().enumerate() {
            let chars: Vec<char> = case.keystrokes.chars().collect();
            let (mid, mut prev_mode, mut prev_keys) = (chars.len() / 2, InputMode::Idle, 0usize);
            for &ch in &chars[..mid] { step(&mut session, char_to_action(ch), &mut prev_mode, &mut prev_keys, &mut counts); }
            for act in [KeyAction::Char { ch: 'q' }, KeyAction::Char { ch: 'z' }, KeyAction::Backspace, KeyAction::Backspace] {
                step(&mut session, act, &mut prev_mode, &mut prev_keys, &mut counts);
            }
            for &ch in &chars[mid..] { step(&mut session, char_to_action(ch), &mut prev_mode, &mut prev_keys, &mut counts); }
            let commit_act = if cfg.enable_user_learning && case_idx % 8 == 7 && prev_keys >= 4 { KeyAction::SelectCandidate { index: 2 } } else { KeyAction::Space };
            let snap = session.handle_key(engine, commit_act);
            counts.0 += 1;
            if snap.active_key_count > 0 { let _ = session.handle_key(engine, KeyAction::Space); counts.0 += 1; }
        }
        session.reset(true, engine);
    }
    let (total_actions, prefix_reuse_eligible, prefix_reuse_hits) = counts;

    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    StressReport {
        total_actions, elapsed_ms, actions_per_sec: total_actions as f64 / (elapsed_ms / 1000.0).max(1e-9),
        prefix_reuse_eligible, prefix_reuse_hits,
        prefix_reuse_hit_rate: if prefix_reuse_eligible > 0 { prefix_reuse_hits as f64 / prefix_reuse_eligible as f64 } else { 1.0 },
        rss_before_kb, rss_after_kb: current_rss_kb(),
    }
}

fn fmt_lat_line(label: &str, s: &LatencySummary) {
    println!("{label:<13}: p50={:.1} µs | p95={:.1} µs | p99={:.1} µs | max={:.1} µs | mean={:.1} µs (n={})", s.p50_us, s.p95_us, s.p99_us, s.max_us, s.mean_us, s.samples);
}

fn print_stress_section(title: &str, st: &StressReport, show_rss: bool) {
    println!("\n--- {title} ---");
    println!("Actions      : {} in {:.1} ms ({:.0} actions/sec)", st.total_actions, st.elapsed_ms, st.actions_per_sec);
    println!("PrefixReuse  : {}/{} ({:.2}%)", st.prefix_reuse_hits, st.prefix_reuse_eligible, st.prefix_reuse_hit_rate * 100.0);
    if show_rss {
        if let (Some(before), Some(after)) = (st.rss_before_kb, st.rss_after_kb) {
            println!("RSS Delta    : {:.1} MB -> {:.1} MB ({:+} KB)", before as f64 / 1024.0, after as f64 / 1024.0, after as i64 - before as i64);
        }
    }
}

fn print_human_report(r: &BenchReport) {
    println!("=== tiger-mixed-ime Benchmark ===");
    println!("Cold start   : {:.2} ms | Warm load: {} | Fivegram: {} | Neural: {} | RSS: {}",
        r.cold_start_ms, r.warm_load_ms.map_or_else(|| "n/a".to_string(), |ms| format!("{ms:.2} ms")),
        if r.has_fivegram { "ON" } else { "OFF" }, if r.has_neural_lm { "ON" } else { "OFF" },
        r.rss_after_load_kb.map_or_else(|| "n/a".to_string(), |kb| format!("{:.1} MB", kb as f64 / 1024.0)));
    println!("Dirty footprint: after load={} KB | after stress={} KB",
        r.dirty_footprint_after_load_kb.map_or_else(|| "n/a".to_string(), |kb| kb.to_string()),
        r.dirty_footprint_after_stress_kb.map_or_else(|| "n/a".to_string(), |kb| kb.to_string()));
    println!("Dictionary   : {} chars ({} entries), {} EN words, {} bigrams, {} trigrams, {} phrases", r.tiger_char_count, r.tiger_code_entries, r.en_word_count, r.zh_bigram_count, r.zh_trigram_count, r.zh_phrase_count);
    println!("Config       : code_mode={}, learning={}, iters={}", r.code_mode, r.learning_enabled, r.iters);

    let ac = &r.accuracy;
    println!("\n--- 1. Conversion Quality ({} cases) ---", ac.cases);
    println!("Top-1 Exact  : {}/{} ({:.2}%)", ac.top1_hits, ac.cases, ac.top1_rate * 100.0);
    println!("Top-5 Hit    : {}/{} ({:.2}%)", ac.top5_hits, ac.cases, ac.top5_rate * 100.0);
    println!("Char Acc/CER : {:.2}% accuracy (CER {:.2}%, edit_dist={}/{})", ac.char_accuracy * 100.0, ac.cer * 100.0, ac.total_edit_distance, ac.total_chars);
    println!("Efficiency   : {:.3} KSPC ({} keys / {} chars)", ac.kspc, ac.total_keystrokes, ac.total_chars);
    if !ac.mismatches.is_empty() {
        println!("\nMismatches ({}):", ac.mismatches.len());
        for m in ac.mismatches.iter().take(15) {
            let rk = m.hit_rank.map_or_else(|| "miss".to_string(), |k| format!("#{k}"));
            println!("  [{}] expected={} | got={} (rank: {rk})", m.id, m.expected, m.actual_top1);
        }
        if ac.mismatches.len() > 15 { println!("  ... and {} more", ac.mismatches.len() - 15); }
    }

    println!("\n--- 2. Latency & Throughput ---");
    fmt_lat_line("Keystroke", &r.keystroke_latency);
    fmt_lat_line("Commit(Space)", &r.commit_latency);
    println!("Throughput   : {:.0} keys/sec", r.keystroke_throughput_kps);

    println!("\n--- 2b. Two-Phase AsyncEngineHost (Preemptible Stage-2) ---");
    fmt_lat_line("Fast Key", &r.async_host.fast_keystroke_latency);
    fmt_lat_line("Async Commit", &r.async_host.commit_latency);
    if let Some(ref paced) = r.async_host.paced_commit_latency {
        let label = format!("Paced({}ms)", r.async_host.paced_ms.unwrap_or(0));
        fmt_lat_line(&label, paced);
    }
    println!(
        "Commit Top-1 : {}/{} ({:.2}%)  | Fast Throughput: {:.0} keys/sec",
        r.async_host.commit_top1_hits, ac.cases, r.async_host.commit_top1_rate * 100.0, r.async_host.fast_keystroke_throughput_kps
    );
    println!(
        "Async Stats  : join_hits={} | takeover_hits={} | odd_key_exemptions={}",
        r.async_host.join_hits, r.async_host.takeover_hits, r.async_host.odd_key_exemptions
    );

    println!("\nLatency by Preedit Buffer Length:");
    for b in r.latency_by_buffer_len.iter().filter(|b| b.summary.samples > 0) {
        println!("  {:<12} p50={:>7.1} µs | p95={:>7.1} µs | p99={:>7.1} µs | max={:>7.1} µs (n={})", b.bucket, b.summary.p50_us, b.summary.p95_us, b.summary.p99_us, b.summary.max_us, b.summary.samples);
    }

    print_stress_section("3. Edit-Trace Stress (with Backspaces)", &r.stress, true);
    print_stress_section("3b. Edit-Trace Stress (enable_user_learning = true)", &r.stress_with_learning, false);
}

fn main() {
    let args = BenchArgs::parse().unwrap_or_else(|e| { eprintln!("error: {e}\n"); print_usage(); std::process::exit(2); });

    let temp_user_dir = env::temp_dir().join(format!("tiger_ime_bench_{}", std::process::id()));
    let _ = fs::remove_dir_all(&temp_user_dir);
    let t_load = Instant::now();
    let engine = Engine::load_from_dir_with_user_dir(&args.data_dir, Some(&temp_user_dir)).unwrap_or_else(|e| {
        let _ = fs::remove_dir_all(&temp_user_dir);
        eprintln!("failed to load engine from {}: {e}", args.data_dir.display());
        std::process::exit(1);
    });
    let cold_start_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let rss_after_load_kb = current_rss_kb();
    let dirty_footprint_after_load_kb = current_dirty_footprint_kb();
    let warm_load_start = Instant::now();
    let warm_engine = Engine::load_from_dir_with_user_dir(&args.data_dir, Some(&temp_user_dir)).ok();
    let warm_load_ms = warm_engine.as_ref().map(|_| warm_load_start.elapsed().as_secs_f64() * 1000.0);
    drop(warm_engine);
    let stats = engine.stats();

    let is_default_corpus = args.corpus_path.is_none();
    let corpus_path = args.corpus_path.unwrap_or_else(|| args.data_dir.join("demo_sentences.json"));
    let cases = match load_cases(&corpus_path, is_default_corpus, args.code_mode, &engine) {
        Ok(c) if !c.is_empty() => c,
        Ok(_) => { eprintln!("corpus {} produced 0 evaluation cases", corpus_path.display()); std::process::exit(1); }
        Err(e) => { eprintln!("{e}"); std::process::exit(1); }
    };

    let cfg = DecodeConfig { enable_user_learning: args.with_learning, ..DecodeConfig::default() };
    let engine = Arc::new(engine);
    let accuracy = run_accuracy(&engine, &cases, &cfg);
    let (keystroke_latency, commit_latency, keystroke_throughput_kps, latency_by_buffer_len) =
        run_latency(&engine, &cases, &cfg, args.warmup, args.iters);
    let async_host = run_async_host_latency(Arc::clone(&engine), &cases, &cfg, args.warmup, args.iters, args.paced_ms);
    let stress = run_stress(&engine, &cases, &cfg, args.iters);
    let stress_with_learning = if args.with_learning {
        let _ = engine.clear_user_habits(false, false);
        run_stress(&engine, &cases, &cfg, args.iters)
    } else {
        let out = run_stress(&engine, &cases, &DecodeConfig { enable_user_learning: true, ..cfg.clone() }, args.iters);
        let _ = engine.clear_user_habits(false, false);
        out
    };
    let dirty_footprint_after_stress_kb = current_dirty_footprint_kb();
    let _ = fs::remove_dir_all(&temp_user_dir);

    let report = BenchReport {
        code_mode: args.code_mode.as_str().to_string(),
        cold_start_ms, warm_load_ms, rss_after_load_kb, dirty_footprint_after_load_kb,
        dirty_footprint_after_stress_kb, has_fivegram: stats.has_fivegram, has_neural_lm: stats.has_neural,
        tiger_char_count: stats.tiger_char_count, tiger_code_entries: stats.tiger_code_entries,
        en_word_count: stats.en_word_count, zh_bigram_count: stats.zh_bigram_count,
        zh_trigram_count: stats.zh_trigram_count, zh_phrase_count: stats.zh_phrase_count,
        learning_enabled: args.with_learning, iters: args.iters,
        accuracy, keystroke_latency, commit_latency, keystroke_throughput_kps, latency_by_buffer_len,
        async_host, stress, stress_with_learning,
    };

    if args.json_output { println!("{}", serde_json::to_string_pretty(&report).unwrap()); }
    else { print_human_report(&report); }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tiger_core::ModelSelection;

    #[test]
    fn parse_args_defaults_and_2code_pacing() {
        let std_args = BenchArgs::parse_from(Vec::<String>::new()).unwrap();
        assert_eq!(std_args.code_mode, CodeMode::Standard);
        assert_eq!(std_args.paced_ms, 0);

        let two_args = BenchArgs::parse_from(["--code-mode", "2code"].into_iter().map(str::to_string)).unwrap();
        assert_eq!(two_args.code_mode, CodeMode::TwoCode);
        assert_eq!(two_args.paced_ms, DEFAULT_2CODE_PACED_MS);

        let two_no_pace = BenchArgs::parse_from(
            ["--code-mode", "2code", "--paced-ms", "0"].into_iter().map(str::to_string),
        )
        .unwrap();
        assert_eq!(two_no_pace.code_mode, CodeMode::TwoCode);
        assert_eq!(two_no_pace.paced_ms, 0);

        let std_paced = BenchArgs::parse_from(["--paced-ms", "45"].into_iter().map(str::to_string)).unwrap();
        assert_eq!(std_paced.code_mode, CodeMode::Standard);
        assert_eq!(std_paced.paced_ms, 45);

        assert!(BenchArgs::parse_from(["--code-mode", "invalid"].into_iter().map(str::to_string)).is_err());
    }

    #[test]
    fn encode_2code_builtin_cases_and_default_corpus() {
        let data_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let temp_user_dir = env::temp_dir().join(format!("tiger_ime_bench_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&temp_user_dir);
        let engine = Engine::load_from_dir_with_options(
            &data_dir,
            Some(&temp_user_dir),
            ModelSelection::Disabled,
            &[],
            ModelSelection::Disabled,
            &[],
        )
        .expect("load core.tigerdict");
        let _ = fs::remove_dir_all(&temp_user_dir);

        let long_keys = encode_2code_sentence(&engine, "她的鞋底总是有一边").expect("encode long 2code");
        assert_eq!(long_keys.len(), 18, "expected 9 chars * 2 keys, got {long_keys}");
        let short_keys = encode_2code_sentence(&engine, "回改过一次").expect("encode short 2code");
        assert_eq!(short_keys.len(), 10, "expected 5 chars * 2 keys, got {short_keys}");

        let cases = load_cases(
            &data_dir.join("demo_sentences.json"),
            true,
            CodeMode::TwoCode,
            &engine,
        )
        .expect("load 2code cases");
        assert!(cases.iter().any(|c| c.expected == "她的鞋底总是有一边"));
        assert!(cases.iter().any(|c| c.expected == "回改过一次"));
        assert!(cases.len() >= 4);
        for c in &cases {
            assert_eq!(
                c.keystrokes.len(),
                c.expected.chars().count() * 2,
                "case {} should be pure 2-code: {}",
                c.id,
                c.keystrokes
            );
        }
    }
}
