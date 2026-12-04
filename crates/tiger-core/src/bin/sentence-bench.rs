#![forbid(unsafe_code)]

//! Sentence-level IME evaluation benchmark (`sentence-bench`) for `tiger-mixed-ime`.
//!
//! Combines best practices from `tyrchen/chime` (category breakdowns, blind holdout discipline,
//! JSONL history ledger) and `LeafHW/hufu-ime-rust` (fixed-seed sampling, Wilson 95% CI,
//! length-bucket stats, `NOLEARN` objective baseline, end-to-end sentence latency).
//!
//! Supported corpus formats (auto-detected):
//!   1. `category\tsentence` TSV (default: `benchmarks/sentences_suite.tsv`)
//!   2. Chime TSV (`category\tscheme\tapp\tleft_ctx\tkeys\texpected` — re-encodes `expected` to Tiger)
//!   3. Hufu / plain text (`one sentence per line`, e.g. `test_sentences_100.txt`, `test_sentences_50k.txt`)
//!
//! Usage:
//!   cargo run --release --bin sentence-bench -- [OPTIONS]

use std::collections::BTreeMap;
use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde::Serialize;
use tiger_core::{Engine, Session};
use tiger_types::{AppProfile, DecodeConfig, KeyAction, SpanKind};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CodeMode {
    /// Standard Tiger 2/3/4-code optimal sentence encoding (`encode_sentence_hint`).
    Standard,
    /// Extreme all-2-code cruise mode (first 2 letters of each Chinese char's Tiger code).
    TwoCode,
    /// Full-code mode (longest/full Tiger code for each Chinese char, 1-jian uses 2-code stem).
    Full,
}

impl CodeMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::TwoCode => "2code",
            Self::Full => "full",
        }
    }

    fn parse(s: &str) -> Result<Self, String> {
        match s {
            "standard" | "std" | "234" => Ok(Self::Standard),
            "2code" | "two" | "2" => Ok(Self::TwoCode),
            "full" | "4code" | "4" => Ok(Self::Full),
            _ => Err(format!(
                "invalid --code-mode '{s}' (expected: standard | 2code | full)"
            )),
        }
    }
}

#[derive(Debug, Clone)]
struct Args {
    data_dir: PathBuf,
    corpus_path: PathBuf,
    code_mode: CodeMode,
    app_profile: AppProfile,
    stem2: bool,
    limit: Option<usize>,
    seed: u64,
    show_errors: usize,
    record_path: Option<PathBuf>,
    tag: Option<String>,
    json_output: bool,
    only_category: Option<String>,
}

impl Args {
    fn parse() -> Result<Self, String> {
        let mut data_dir = PathBuf::from("data");
        let mut corpus_path = PathBuf::from("benchmarks/sentences_suite.tsv");
        let mut code_mode = CodeMode::Standard;
        let mut app_profile = AppProfile::Developer;
        let mut stem2 = false;
        let mut limit = None;
        let mut seed = 20261204u64;
        let mut show_errors = 15usize;
        let mut record_path = None;
        let mut tag = None;
        let mut json_output = false;
        let mut only_category = None;

        let argv: Vec<String> = env::args().skip(1).collect();
        let mut i = 0;
        while i < argv.len() {
            match argv[i].as_str() {
                "-h" | "--help" => {
                    print_usage();
                    std::process::exit(0);
                }
                "--data" => {
                    i += 1;
                    data_dir = PathBuf::from(argv.get(i).ok_or("--data requires a path")?);
                }
                "--corpus" => {
                    i += 1;
                    corpus_path = PathBuf::from(argv.get(i).ok_or("--corpus requires a path")?);
                }
                "--code-mode" => {
                    i += 1;
                    code_mode = CodeMode::parse(argv.get(i).ok_or("--code-mode requires a value")?)?;
                }
                "--app-profile" | "--profile" => {
                    i += 1;
                    let v = argv
                        .get(i)
                        .ok_or("--app-profile requires a value (general | developer)")?;
                    app_profile = match v.to_ascii_lowercase().as_str() {
                        "general" | "gen" | "chat" => AppProfile::General,
                        "developer" | "dev" => AppProfile::Developer,
                        _ => {
                            return Err(format!(
                                "invalid --app-profile '{v}' (expected: general | developer)"
                            ))
                        }
                    };
                }
                "--stem2" => stem2 = true,
                "--limit" => {
                    i += 1;
                    let v = argv.get(i).ok_or("--limit requires a number")?;
                    limit = Some(v.parse().map_err(|_| format!("invalid --limit: {v}"))?);
                }
                "--seed" => {
                    i += 1;
                    let v = argv.get(i).ok_or("--seed requires an integer")?;
                    seed = v.parse().map_err(|_| format!("invalid --seed: {v}"))?;
                }
                "--show-errors" => {
                    i += 1;
                    let v = argv.get(i).ok_or("--show-errors requires a number")?;
                    show_errors = v
                        .parse()
                        .map_err(|_| format!("invalid --show-errors: {v}"))?;
                }
                "--record" => {
                    i += 1;
                    record_path = Some(PathBuf::from(argv.get(i).ok_or("--record requires a path")?));
                }
                "--tag" => {
                    i += 1;
                    tag = Some(argv.get(i).ok_or("--tag requires a string")?.clone());
                }
                "--category" => {
                    i += 1;
                    only_category = Some(argv.get(i).ok_or("--category requires a name")?.clone());
                }
                "--json" => json_output = true,
                other => return Err(format!("unknown argument: {other}")),
            }
            i += 1;
        }

        // In 2-code cruise mode, 1-jian stem2 must be enabled so 1-jian chars decode cleanly.
        if code_mode == CodeMode::TwoCode {
            stem2 = true;
        }

        Ok(Self {
            data_dir,
            corpus_path,
            code_mode,
            app_profile,
            stem2,
            limit,
            seed,
            show_errors,
            record_path,
            tag,
            json_output,
            only_category,
        })
    }
}

fn print_usage() {
    eprintln!(
        "\
sentence-bench — Sentence-Level Benchmark for Tiger Mixed IME

USAGE:
  cargo run --release --bin sentence-bench -- [OPTIONS]

OPTIONS:
  --data <dir>          Data directory (default: ./data)
  --corpus <path>       Corpus file: TSV (category\\tsentence or Chime 6-col TSV) or plain .txt
                        (default: benchmarks/sentences_suite.tsv)
  --code-mode <mode>    Tiger encoding mode: standard | 2code | full (default: standard)
  --app-profile <p>     Host app profile: general | developer (default: developer)
  --stem2               Enable 1-jian 2-code stem (auto-enabled for --code-mode 2code)
  --limit <N>           Randomly sample N sentences (deterministic via --seed)
  --seed <S>            PRNG seed for --limit sampling (default: 20261204)
  --category <name>     Only evaluate sentences matching this category
  --show-errors <N>     Number of error cases to print (default: 15, 0 to hide)
  --record <path>       Append summary JSON line to a history.jsonl ledger
  --tag <label>         Optional label stored in --record output
  --json                Print full report as JSON
  -h, --help            Show this help message"
    );
}

#[derive(Debug, Clone)]
struct SentenceCase {
    category: String,
    alternatives: Vec<String>,
}

/// Deterministic xorshift64* PRNG for reproducible corpus sampling without external crates.
struct Rng64(u64);
impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9e3779b97f4a7c15 } else { seed })
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

fn parse_pipe_alternatives(expected_col: &str) -> Vec<String> {
    expected_col
        .split('|')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

fn load_corpus(path: &Path, only_category: Option<&str>) -> Result<Vec<SentenceCase>, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed reading corpus {}: {e}", path.display()))?;

    let mut cases = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        let (category, expected_raw) = if cols.len() >= 6 {
            // Chime TSV: category, scheme, app, left_ctx, keys, expected (supports `alt1|alt2`)
            (cols[0].trim().to_string(), cols[5].trim())
        } else if cols.len() >= 2 {
            // Standard 2-col TSV: category, sentence (also supports `alt1|alt2`)
            (cols[0].trim().to_string(), cols[1].trim())
        } else {
            // Plain text (Hufu format): one sentence per line
            ("general".to_string(), trimmed)
        };

        let alternatives = parse_pipe_alternatives(expected_raw);
        if alternatives.is_empty() {
            continue;
        }
        if let Some(filter) = only_category {
            if category != filter {
                continue;
            }
        }
        cases.push(SentenceCase {
            category,
            alternatives,
        });
    }
    Ok(cases)
}

/// Strip Chinese/fullwidth punctuation that isn't part of raw whole-sentence code comparison.
fn normalize_target_sentence(s: &str) -> String {
    s.chars()
        .filter(|&c| {
            !matches!(
                c,
                '，' | '。' | '！' | '？' | '、' | '；' | '：' | '“' | '”' | '‘' | '’'
                    | '（' | '）' | '《' | '》' | '【' | '】' | '—' | '…' | ',' | '.' | '!' | '?'
            )
        })
        .collect::<String>()
        .trim()
        .to_string()
}

fn is_cjk(c: char) -> bool {
    matches!(
        c as u32,
        0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x2EBEF
    )
}

/// Encode a target sentence into Tiger keystrokes under the requested `CodeMode`.
/// Returns `None` if any character cannot be encoded to pure ASCII keystrokes (OOV).
fn encode_sentence(
    engine: &Engine,
    sentence: &str,
    mode: CodeMode,
    stem2: bool,
) -> Option<String> {
    let encoded = match mode {
        CodeMode::Standard => engine.encode_sentence_hint(sentence, stem2),
        CodeMode::TwoCode | CodeMode::Full => {
            let mut out = String::new();
            let mut ascii_buf = String::new();
            let flush_ascii = |buf: &mut String, out: &mut String| {
                if !buf.is_empty() {
                    let hint = engine.encode_sentence_hint(buf, stem2);
                    out.push_str(&hint);
                    buf.clear();
                }
            };

            for ch in sentence.chars() {
                if is_cjk(ch) {
                    flush_ascii(&mut ascii_buf, &mut out);
                    let info = engine.lookup_chars(&ch.to_string(), true);
                    let codes = info.first().map(|i| &i.codes)?;
                    if codes.is_empty() {
                        return None;
                    }
                    let chosen = match mode {
                        CodeMode::TwoCode => {
                            // Prefer 2-char code (Primary2 / Stem2), else take first 2 letters of longest code.
                            if let Some(b) = codes.iter().find(|b| b.code.len() == 2) {
                                b.code.clone()
                            } else {
                                let base = &codes[0].code;
                                if base.len() >= 2 {
                                    base.chars().take(2).collect()
                                } else {
                                    base.clone()
                                }
                            }
                        }
                        CodeMode::Full => {
                            // Prefer longest non-Single1 code (full 4-code / 3-code / 2-code).
                            codes
                                .iter()
                                .filter(|b| b.tier != SpanKind::Single1)
                                .max_by_key(|b| b.code.len())
                                .unwrap_or(&codes[0])
                                .code
                                .clone()
                        }
                        CodeMode::Standard => unreachable!(),
                    };
                    out.push_str(&chosen);
                } else if ch == ' ' {
                    // Skip Pangu space next to CJK; keep inside ASCII runs
                    if !ascii_buf.is_empty() {
                        ascii_buf.push(ch);
                    }
                } else {
                    ascii_buf.push(ch);
                }
            }
            flush_ascii(&mut ascii_buf, &mut out);
            out
        }
    };

    if encoded.is_empty() || !encoded.is_ascii() {
        return None;
    }
    Some(encoded)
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

/// Wilson score 95% confidence interval (z = 1.959964) for binomial proportion.
fn wilson_95_ci(hits: usize, total: usize) -> (f64, f64) {
    if total == 0 {
        return (0.0, 0.0);
    }
    let n = total as f64;
    let p = hits as f64 / n;
    let z = 1.959963984540054f64;
    let z2 = z * z;
    let denom = 1.0 + z2 / n;
    let center = (p + z2 / (2.0 * n)) / denom;
    let margin = (z * ((p * (1.0 - p) + z2 / (4.0 * n)) / n).sqrt()) / denom;
    ((center - margin).max(0.0), (center + margin).min(1.0))
}

fn percentile_us(sorted_ns: &[u128], p: f64) -> f64 {
    if sorted_ns.is_empty() {
        return 0.0;
    }
    let idx = ((sorted_ns.len() as f64 - 1.0) * p).round() as usize;
    sorted_ns[idx.min(sorted_ns.len() - 1)] as f64 / 1000.0
}

#[derive(Debug, Default)]
struct GroupAccum {
    cases: usize,
    top1: usize,
    top1_ci_case: usize,
    top5: usize,
    total_chars: usize,
    edit_dist: usize,
    total_keys: usize,
}

#[derive(Debug, Serialize)]
struct GroupSummary {
    name: String,
    cases: usize,
    top1_hits: usize,
    top1_rate: f64,
    top1_case_insensitive_rate: f64,
    top5_rate: f64,
    char_accuracy: f64,
    kspc: f64,
}

impl GroupAccum {
    fn finalize(self, name: String) -> GroupSummary {
        let n = self.cases.max(1) as f64;
        let c = self.total_chars.max(1) as f64;
        let cer = self.edit_dist as f64 / c;
        GroupSummary {
            name,
            cases: self.cases,
            top1_hits: self.top1,
            top1_rate: self.top1 as f64 / n,
            top1_case_insensitive_rate: self.top1_ci_case as f64 / n,
            top5_rate: self.top5 as f64 / n,
            char_accuracy: (1.0 - cer).max(0.0),
            kspc: self.total_keys as f64 / c,
        }
    }
}

#[derive(Debug, Serialize)]
struct ErrorCase {
    category: String,
    expected: String,
    actual_top1: String,
    hit_rank: Option<usize>,
    keystrokes: String,
}

#[derive(Debug, Serialize)]
struct SentenceBenchReport {
    timestamp_unix: u64,
    tag: Option<String>,
    corpus: String,
    code_mode: String,
    app_profile: String,
    stem2: bool,
    has_fivegram: bool,
    total_loaded: usize,
    evaluated: usize,
    skipped_oov: usize,
    top1_hits: usize,
    top1_rate: f64,
    top1_wilson95_low: f64,
    top1_wilson95_high: f64,
    top1_case_insensitive_rate: f64,
    top5_hits: usize,
    top5_rate: f64,
    total_chars: usize,
    total_edit_distance: usize,
    cer: f64,
    char_accuracy: f64,
    total_keystrokes: usize,
    kspc: f64,
    key_p50_us: f64,
    key_p95_us: f64,
    key_p99_us: f64,
    sentence_p50_ms: f64,
    sentence_p95_ms: f64,
    sentence_p99_ms: f64,
    by_category: Vec<GroupSummary>,
    by_length: Vec<GroupSummary>,
    errors: Vec<ErrorCase>,
}

fn length_bucket(char_len: usize) -> &'static str {
    match char_len {
        0..=5 => "01..05 chars",
        6..=10 => "06..10 chars",
        11..=15 => "11..15 chars",
        16..=20 => "16..20 chars",
        21..=30 => "21..30 chars",
        _ => "31+ chars",
    }
}

fn strip_spaces(s: &str) -> String {
    s.chars().filter(|c| !c.is_whitespace()).collect()
}

fn evaluate_against_alternatives(
    alt_cmps: &[String],
    prefix: &str,
    cand_texts_full: &[String],
    top1_cmp: &str,
) -> (Option<usize>, bool, bool, bool, usize) {
    let hit_rank = if cand_texts_full.is_empty() {
        let prefix_cmp = strip_spaces(prefix);
        if alt_cmps.iter().any(|alt| *alt == prefix_cmp) {
            Some(1)
        } else {
            None
        }
    } else {
        cand_texts_full
            .iter()
            .take(5)
            .position(|c| {
                let cand_cmp = strip_spaces(c);
                alt_cmps.iter().any(|alt| *alt == cand_cmp)
            })
            .map(|idx| idx + 1)
    };

    let is_top1 = hit_rank == Some(1);
    let is_top1_ci = alt_cmps
        .iter()
        .any(|alt| top1_cmp.eq_ignore_ascii_case(alt));
    let is_top5 = hit_rank.is_some();
    let edit_dist = alt_cmps
        .iter()
        .map(|alt| levenshtein_chars(alt, top1_cmp))
        .min()
        .unwrap_or(0);

    (hit_rank, is_top1, is_top1_ci, is_top5, edit_dist)
}

fn print_human(r: &SentenceBenchReport, show_errors: usize) {
    println!("=== Tiger Mixed IME Sentence-Level Benchmark ===");
    println!(
        "Corpus       : {} (evaluated {}/{}, skipped OOV: {})",
        r.corpus, r.evaluated, r.total_loaded, r.skipped_oov
    );
    println!(
        "Config       : code_mode={}, profile={}, stem2={}, fivegram={}, learning=OFF (NOLEARN)",
        r.code_mode,
        r.app_profile,
        r.stem2,
        if r.has_fivegram { "ON" } else { "OFF" }
    );

    println!("\n--- Overall Sentence Metrics ---");
    println!(
        "Top-1 Exact  : {}/{} ({:.2}%)  [Wilson 95% CI: {:.2}% .. {:.2}%]",
        r.top1_hits,
        r.evaluated,
        r.top1_rate * 100.0,
        r.top1_wilson95_low * 100.0,
        r.top1_wilson95_high * 100.0
    );
    println!(
        "Top-1 (no-case): {:.2}%",
        r.top1_case_insensitive_rate * 100.0
    );
    println!(
        "Top-5 (Hit@5): {}/{} ({:.2}%)",
        r.top5_hits,
        r.evaluated,
        r.top5_rate * 100.0
    );
    println!(
        "Char Acc/CER : {:.2}% accuracy (CER {:.2}%, edit_dist={}/{})",
        r.char_accuracy * 100.0,
        r.cer * 100.0,
        r.total_edit_distance,
        r.total_chars
    );
    println!(
        "Avg Code Len : {:.3} keys/char ({} keys / {} chars)",
        r.kspc, r.total_keystrokes, r.total_chars
    );
    println!(
        "Key Latency  : p50={:.1} µs | p95={:.1} µs | p99={:.1} µs",
        r.key_p50_us, r.key_p95_us, r.key_p99_us
    );
    println!(
        "Sent Latency : p50={:.2} ms | p95={:.2} ms | p99={:.2} ms",
        r.sentence_p50_ms, r.sentence_p95_ms, r.sentence_p99_ms
    );

    if r.by_category.len() > 1 {
        println!("\n--- Breakdown by Category ---");
        println!(
            "{:<20} {:>5} {:>9} {:>8} {:>8} {:>7}",
            "Category", "N", "Top-1", "Hit@5", "CharAcc", "KSPC"
        );
        for g in &r.by_category {
            println!(
                "{:<20} {:>5} {:>8.2}% {:>7.2}% {:>7.2}% {:>7.2}",
                g.name,
                g.cases,
                g.top1_rate * 100.0,
                g.top5_rate * 100.0,
                g.char_accuracy * 100.0,
                g.kspc
            );
        }
    }

    println!("\n--- Breakdown by Sentence Length ---");
    println!(
        "{:<14} {:>5} {:>9} {:>8} {:>8} {:>7}",
        "Length", "N", "Top-1", "Hit@5", "CharAcc", "KSPC"
    );
    for g in &r.by_length {
        println!(
            "{:<14} {:>5} {:>8.2}% {:>7.2}% {:>7.2}% {:>7.2}",
            g.name,
            g.cases,
            g.top1_rate * 100.0,
            g.top5_rate * 100.0,
            g.char_accuracy * 100.0,
            g.kspc
        );
    }

    if show_errors > 0 && !r.errors.is_empty() {
        println!(
            "\n--- Error Analysis (showing {}/{}) ---",
            r.errors.len().min(show_errors),
            r.errors.len()
        );
        for e in r.errors.iter().take(show_errors) {
            let rk = e
                .hit_rank
                .map(|k| format!("#{k}"))
                .unwrap_or_else(|| "miss".to_string());
            println!(
                "  [{}] (rank: {}) exp={} | got={} | keys={}",
                e.category, rk, e.expected, e.actual_top1, e.keystrokes
            );
        }
    }
}

fn main() {
    let args = match Args::parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}\n");
            print_usage();
            std::process::exit(2);
        }
    };

    let engine = match Engine::load_from_dir(&args.data_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("failed to load engine from {}: {e}", args.data_dir.display());
            std::process::exit(1);
        }
    };

    let mut cases = match load_corpus(&args.corpus_path, args.only_category.as_deref()) {
        Ok(c) if !c.is_empty() => c,
        Ok(_) => {
            eprintln!("corpus {} yielded 0 sentences", args.corpus_path.display());
            std::process::exit(1);
        }
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };

    let total_loaded = cases.len();
    if let Some(limit) = args.limit {
        if limit < cases.len() {
            let mut rng = Rng64::new(args.seed);
            rng.shuffle(&mut cases);
            cases.truncate(limit);
        }
    }

    let mut cfg = DecodeConfig::default();
    cfg.app_profile = args.app_profile;
    cfg.enable_1jian_stem2 = args.stem2;
    // Objective baseline: disable SQLite user learning (like Hufu's NOLEARN=1)
    cfg.enable_user_learning = false;

    let mut evaluated = 0usize;
    let mut skipped_oov = 0usize;
    let mut top1_hits = 0usize;
    let mut top1_ci_case = 0usize;
    let mut top5_hits = 0usize;
    let mut total_chars = 0usize;
    let mut total_edit_distance = 0usize;
    let mut total_keystrokes = 0usize;

    let mut key_latencies_ns: Vec<u128> = Vec::new();
    let mut sent_latencies_ns: Vec<u128> = Vec::new();
    let mut by_cat: BTreeMap<String, GroupAccum> = BTreeMap::new();
    let mut by_len: BTreeMap<String, GroupAccum> = BTreeMap::new();
    let mut errors: Vec<ErrorCase> = Vec::new();

    for case in &cases {
        let norm_alts: Vec<String> = case
            .alternatives
            .iter()
            .map(|alt| normalize_target_sentence(alt))
            .filter(|alt| !alt.is_empty())
            .collect();
        let Some(target) = norm_alts.first() else {
            skipped_oov += 1;
            continue;
        };
        let Some(keystrokes) = encode_sentence(&engine, target, args.code_mode, args.stem2) else {
            skipped_oov += 1;
            continue;
        };

        evaluated += 1;
        let mut session = Session::new(cfg.clone());
        let mut snap = session.snapshot(&engine);
        let t_sent = Instant::now();
        for ch in keystrokes.chars() {
            let t_key = Instant::now();
            snap = session.handle_key(&engine, char_to_action(ch));
            key_latencies_ns.push(t_key.elapsed().as_nanos());
        }
        sent_latencies_ns.push(t_sent.elapsed().as_nanos());

        let alt_cmps: Vec<String> = norm_alts.iter().map(|alt| strip_spaces(alt)).collect();
        let target_cmp = &alt_cmps[0];
        let prefix = snap.committed_history.as_str();
        let full_cand_text = |c_text: &str| -> String {
            if prefix.is_empty() {
                c_text.to_string()
            } else {
                format!("{prefix}{c_text}")
            }
        };
        let top5_full: Vec<String> = snap
            .candidates
            .iter()
            .take(5)
            .map(|c| full_cand_text(&c.text))
            .collect();
        let top1_raw = top5_full
            .first()
            .cloned()
            .unwrap_or_else(|| prefix.to_string());
        let top1_cmp = strip_spaces(&top1_raw);

        let (hit_rank, is_top1, is_top1_ci, is_top5, edit_dist) = evaluate_against_alternatives(
            &alt_cmps,
            prefix,
            &top5_full,
            &top1_cmp,
        );

        let char_len = target_cmp.chars().count();
        let key_len = keystrokes.chars().count();

        if is_top1 {
            top1_hits += 1;
        } else {
            errors.push(ErrorCase {
                category: case.category.clone(),
                expected: norm_alts.join("|"),
                actual_top1: top1_raw,
                hit_rank,
                keystrokes: keystrokes.clone(),
            });
        }
        if is_top1_ci {
            top1_ci_case += 1;
        }
        if is_top5 {
            top5_hits += 1;
        }

        total_chars += char_len;
        total_edit_distance += edit_dist;
        total_keystrokes += key_len;

        for map_entry in [
            by_cat.entry(case.category.clone()).or_default(),
            by_len
                .entry(length_bucket(char_len).to_string())
                .or_default(),
        ] {
            map_entry.cases += 1;
            if is_top1 {
                map_entry.top1 += 1;
            }
            if is_top1_ci {
                map_entry.top1_ci_case += 1;
            }
            if is_top5 {
                map_entry.top5 += 1;
            }
            map_entry.total_chars += char_len;
            map_entry.edit_dist += edit_dist;
            map_entry.total_keys += key_len;
        }
    }

    key_latencies_ns.sort_unstable();
    sent_latencies_ns.sort_unstable();

    let n = evaluated.max(1) as f64;
    let c = total_chars.max(1) as f64;
    let cer = total_edit_distance as f64 / c;
    let (ci_lo, ci_hi) = wilson_95_ci(top1_hits, evaluated);
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let report = SentenceBenchReport {
        timestamp_unix: ts,
        tag: args.tag.clone(),
        corpus: args.corpus_path.display().to_string(),
        code_mode: args.code_mode.as_str().to_string(),
        app_profile: match args.app_profile {
            AppProfile::General => "general",
            AppProfile::Developer => "developer",
        }
        .to_string(),
        stem2: args.stem2,
        has_fivegram: engine.has_fivegram(),
        total_loaded,
        evaluated,
        skipped_oov,
        top1_hits,
        top1_rate: top1_hits as f64 / n,
        top1_wilson95_low: ci_lo,
        top1_wilson95_high: ci_hi,
        top1_case_insensitive_rate: top1_ci_case as f64 / n,
        top5_hits,
        top5_rate: top5_hits as f64 / n,
        total_chars,
        total_edit_distance,
        cer,
        char_accuracy: (1.0 - cer).max(0.0),
        total_keystrokes,
        kspc: total_keystrokes as f64 / c,
        key_p50_us: percentile_us(&key_latencies_ns, 0.50),
        key_p95_us: percentile_us(&key_latencies_ns, 0.95),
        key_p99_us: percentile_us(&key_latencies_ns, 0.99),
        sentence_p50_ms: percentile_us(&sent_latencies_ns, 0.50) / 1000.0,
        sentence_p95_ms: percentile_us(&sent_latencies_ns, 0.95) / 1000.0,
        sentence_p99_ms: percentile_us(&sent_latencies_ns, 0.99) / 1000.0,
        by_category: by_cat
            .into_iter()
            .map(|(k, v)| v.finalize(k))
            .collect(),
        by_length: by_len
            .into_iter()
            .map(|(k, v)| v.finalize(k))
            .collect(),
        errors,
    };

    if let Some(rec_path) = &args.record_path {
        if let Some(parent) = rec_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let line = serde_json::to_string(&report).unwrap();
        match OpenOptions::new().create(true).append(true).open(rec_path) {
            Ok(mut f) => {
                if let Err(e) = writeln!(f, "{line}") {
                    eprintln!("warning: failed appending to {}: {e}", rec_path.display());
                }
            }
            Err(e) => {
                eprintln!("warning: failed opening {}: {e}", rec_path.display());
            }
        }
    }

    if args.json_output {
        println!("{}", serde_json::to_string_pretty(&report).unwrap());
    } else {
        print_human(&report, args.show_errors);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pipe_alternatives_parsing_and_evaluation() {
        let alts = parse_pipe_alternatives(" |配置 Nginx 做反向代理 | 配置 nginx 做反向代理| ");
        assert_eq!(
            alts,
            vec!["配置 Nginx 做反向代理", "配置 nginx 做反向代理"]
        );

        let alt_cmps: Vec<String> = alts.iter().map(|a| strip_spaces(a)).collect();

        // Second alternative matches Top-1 -> Top-1 hit, Top-1 (no-case) hit, Hit@5 rank 1, edit_dist 0
        let cands_alt2 = vec!["配置 nginx 做反向代理".to_string()];
        let top1_cmp = strip_spaces(&cands_alt2[0]);
        let (rank, is_top1, is_top1_ci, is_top5, dist) =
            evaluate_against_alternatives(&alt_cmps, "", &cands_alt2, &top1_cmp);
        assert_eq!(rank, Some(1));
        assert!(is_top1);
        assert!(is_top1_ci);
        assert!(is_top5);
        assert_eq!(dist, 0);

        // Case-only difference on Top-1 (`NGINX`), exact match on #3 -> Hit@5 rank 3, Top-1 (no-case) hit
        let cands_rank3 = vec![
            "配置 NGINX 做反向代理".to_string(),
            "配置其他代理".to_string(),
            "配置 nginx 做反向代理".to_string(),
        ];
        let top1_upper = strip_spaces(&cands_rank3[0]);
        let (rank2, is_top1_2, is_top1_ci_2, is_top5_2, dist2) =
            evaluate_against_alternatives(&alt_cmps, "", &cands_rank3, &top1_upper);
        assert_eq!(rank2, Some(3));
        assert!(!is_top1_2);
        assert!(is_top1_ci_2);
        assert!(is_top5_2);
        assert_eq!(dist2, 4); // "NGINX" vs "Nginx" = 4 uppercase chars differ

        // Min edit distance picks closer alternative (`制定` vs `制订` against `制度`: both dist 1; against `制定方案` = dist 2 vs 3)
        let pair_cmps = vec!["制订".to_string(), "制定".to_string()];
        let cands_miss = vec!["制定了".to_string()];
        let (_, _, _, _, min_d) =
            evaluate_against_alternatives(&pair_cmps, "", &cands_miss, "制定了");
        assert_eq!(min_d, 1);
    }
}
