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
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde::Serialize;
use tiger_core::{Engine, Session, WaterfallStage};
use tiger_types::{AppProfile, CandidateView, DecodeConfig, KeyAction, SpanKind};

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
    beam_width: Option<usize>,
    freeze_horizon: Option<usize>,
    top_k: usize,
    dump_nbest: Option<PathBuf>,
    limit: Option<usize>,
    seed: u64,
    show_errors: usize,
    record_path: Option<PathBuf>,
    tag: Option<String>,
    json_output: bool,
    only_category: Option<String>,
    neural_path: Option<PathBuf>,
    no_neural: bool,
    neural_alpha: Option<f32>,
    neural_eos_w: Option<f32>,
    neural_gate: Option<f32>,
    neural_lambda: Option<f32>,
    neural_gamma: Option<f32>,
    neural_bo_gate: Option<f32>,
    waterfall: bool,
    respect_left_ctx: bool,
    fast_seq: bool,
}

impl Args {
    fn parse() -> Result<Self, String> {
        Self::parse_from(env::args().skip(1))
    }

    fn parse_from<I>(iter: I) -> Result<Self, String>
    where
        I: IntoIterator<Item = String>,
    {
        let mut data_dir = PathBuf::from("data");
        let mut corpus_path = PathBuf::from("benchmarks/sentences_suite.tsv");
        let mut code_mode = CodeMode::Standard;
        let mut app_profile = AppProfile::Developer;
        let mut stem2 = false;
        let mut beam_width = None;
        let mut freeze_horizon = None;
        let mut top_k_opt = None;
        let mut dump_nbest = None;
        let mut limit = None;
        let mut seed = 20261204u64;
        let mut show_errors = 15usize;
        let mut record_path = None;
        let mut tag = None;
        let mut json_output = false;
        let mut only_category = None;
        let mut neural_path = None;
        let mut no_neural = false;
        let mut neural_alpha = None;
        let mut neural_eos_w = None;
        let mut neural_gate = None;
        let mut neural_lambda = None;
        let mut neural_gamma = None;
        let mut neural_bo_gate = None;
        let mut waterfall = false;
        let mut respect_left_ctx = false;
        let mut fast_seq = false;

        let argv: Vec<String> = iter.into_iter().collect();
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
                "--beam-width" => {
                    i += 1;
                    let v = argv
                        .get(i)
                        .ok_or("--beam-width requires a positive integer")?;
                    let bw: usize = v
                        .parse()
                        .map_err(|_| format!("invalid --beam-width: {v}"))?;
                    if bw == 0 {
                        return Err("--beam-width must be >= 1".to_string());
                    }
                    beam_width = Some(bw);
                }
                "--freeze-horizon" => {
                    i += 1;
                    let v = argv
                        .get(i)
                        .ok_or("--freeze-horizon requires a non-negative integer")?;
                    let fh: usize = v
                        .parse()
                        .map_err(|_| format!("invalid --freeze-horizon: {v}"))?;
                    freeze_horizon = Some(fh);
                }
                "--top-k" => {
                    i += 1;
                    let v = argv.get(i).ok_or("--top-k requires a positive integer")?;
                    let k: usize = v.parse().map_err(|_| format!("invalid --top-k: {v}"))?;
                    if k == 0 {
                        return Err("--top-k must be >= 1".to_string());
                    }
                    top_k_opt = Some(k);
                }
                "--dump-nbest" => {
                    i += 1;
                    dump_nbest = Some(PathBuf::from(
                        argv.get(i).ok_or("--dump-nbest requires a path")?,
                    ));
                }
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
                "--neural" => {
                    i += 1;
                    neural_path = Some(PathBuf::from(
                        argv.get(i).ok_or("--neural requires a path")?,
                    ));
                    no_neural = false;
                }
                "--no-neural" => {
                    no_neural = true;
                    neural_path = None;
                }
                "--neural-alpha" => {
                    i += 1;
                    let v = argv.get(i).ok_or("--neural-alpha requires a float")?;
                    let a: f32 = v
                        .parse()
                        .map_err(|_| format!("invalid --neural-alpha: {v}"))?;
                    if !a.is_finite() {
                        return Err("--neural-alpha must be finite".to_string());
                    }
                    neural_alpha = Some(a);
                }
                "--neural-eos-w" => {
                    i += 1;
                    let v = argv.get(i).ok_or("--neural-eos-w requires a float")?;
                    let e: f32 = v
                        .parse()
                        .map_err(|_| format!("invalid --neural-eos-w: {v}"))?;
                    if !e.is_finite() {
                        return Err("--neural-eos-w must be finite".to_string());
                    }
                    neural_eos_w = Some(e);
                }
                "--neural-gate" => {
                    i += 1;
                    let v = argv.get(i).ok_or("--neural-gate requires a float")?;
                    let g: f32 = v
                        .parse()
                        .map_err(|_| format!("invalid --neural-gate: {v}"))?;
                    if !g.is_finite() {
                        return Err("--neural-gate must be finite".to_string());
                    }
                    neural_gate = Some(g);
                }
                "--neural-lambda" => {
                    i += 1;
                    let v = argv.get(i).ok_or("--neural-lambda requires a float")?;
                    let l: f32 = v
                        .parse()
                        .map_err(|_| format!("invalid --neural-lambda: {v}"))?;
                    if !l.is_finite() {
                        return Err("--neural-lambda must be finite".to_string());
                    }
                    neural_lambda = Some(l);
                }
                "--neural-gamma" => {
                    i += 1;
                    let v = argv.get(i).ok_or("--neural-gamma requires a float")?;
                    let g: f32 = v
                        .parse()
                        .map_err(|_| format!("invalid --neural-gamma: {v}"))?;
                    if !g.is_finite() {
                        return Err("--neural-gamma must be finite".to_string());
                    }
                    neural_gamma = Some(g);
                }
                "--neural-bo-gate" => {
                    i += 1;
                    let v = argv.get(i).ok_or("--neural-bo-gate requires a float")?;
                    let b: f32 = v
                        .parse()
                        .map_err(|_| format!("invalid --neural-bo-gate: {v}"))?;
                    if !b.is_finite() {
                        return Err("--neural-bo-gate must be finite".to_string());
                    }
                    neural_bo_gate = Some(b);
                }
                "--waterfall" => waterfall = true,
                "--respect-left-ctx" => respect_left_ctx = true,
                "--fast-seq" => fast_seq = true,
                other => return Err(format!("unknown argument: {other}")),
            }
            i += 1;
        }

        // In 2-code cruise mode, 1-jian stem2 must be enabled so 1-jian chars decode cleanly.
        if code_mode == CodeMode::TwoCode {
            stem2 = true;
        }

        let top_k = match top_k_opt {
            Some(k) => k,
            None if dump_nbest.is_some() => 16,
            None => 5,
        };

        Ok(Self {
            data_dir,
            corpus_path,
            code_mode,
            app_profile,
            stem2,
            beam_width,
            freeze_horizon,
            top_k,
            dump_nbest,
            limit,
            seed,
            show_errors,
            record_path,
            tag,
            json_output,
            only_category,
            neural_path,
            no_neural,
            neural_alpha,
            neural_eos_w,
            neural_gate,
            neural_lambda,
            neural_gamma,
            neural_bo_gate,
            waterfall,
            respect_left_ctx,
            fast_seq,
        })
    }
}

fn print_usage() {
    eprintln!(
        "\
sentence-bench — Sentence-Level Benchmark for tiger-mixed-ime

USAGE:
  cargo run --release --bin sentence-bench -- [OPTIONS]

OPTIONS:
  --data <dir>          Data directory (default: ./data)
  --corpus <path>       Corpus file: TSV (category\\tsentence or Chime 6-col TSV) or plain .txt
                        (default: benchmarks/sentences_suite.tsv)
  --code-mode <mode>    Tiger encoding mode: standard | 2code | full (default: standard)
  --app-profile <p>     Host app profile: general | developer (default: developer)
  --stem2               Enable 1-jian 2-code stem (auto-enabled for --code-mode 2code)
  --beam-width <N>      Override decoder beam width (default: 48)
  --freeze-horizon <N>  Override Chime-style freeze horizon keys (default: 8)
  --top-k <K>           Candidate pool depth K >= 1 for Hit@K & N-best export
                        (default: 5, or 16 when --dump-nbest is set)
  --dump-nbest <path>   Export per-sentence N-best candidates in tiger_nbest_v1 JSONL format
  --limit <N>           Randomly sample N sentences (deterministic via --seed)
  --seed <S>            PRNG seed for --limit sampling (default: 20261204)
  --category <name>     Only evaluate sentences matching this category
  --show-errors <N>     Number of error cases to print (default: 15, 0 to hide)
  --record <path>       Append summary JSON line to a history.jsonl ledger
  --tag <label>         Optional label stored in --record output
  --neural <path>       Load a TGRNN01 neural reranker binary (sets TIGER_NEURAL_BIN)
  --no-neural           Disable neural reranker (sets TIGER_NEURAL_BIN=/nonexistent)
  --neural-alpha <f32>  Override neural reranker candidate log-prob weight
  --neural-eos-w <f32>  Override neural reranker <eos> log-prob weight
  --neural-gate <f32>   Override neural reranker Stage-1 margin gate threshold
  --neural-lambda <f32> Override Stage-1 pure LM interpolation weight lambda_s1 in [0, 1]
  --neural-gamma <f32>  Override per-CJK-char SNLM length compensation weight
  --neural-bo-gate <f32> Override 5-gram backoff margin gate boost (nats)
  --waterfall           Enable stage-by-stage counterfactual waterfall error attribution
  --respect-left-ctx    Sync Chime TSV cols[3] left_ctx into session history before decoding
  --fast-seq            Use Session::handle_sequence_fast instead of key-by-key handle_key
  --json                Print full report as JSON
  -h, --help            Show this help message"
    );
}

#[derive(Debug, Clone)]
struct SentenceCase {
    category: String,
    left_ctx: String,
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
        let (category, left_ctx, expected_raw) = if cols.len() >= 6 {
            // Chime TSV: category, scheme, app, left_ctx, keys, expected (supports `alt1|alt2`)
            (
                cols[0].trim().to_string(),
                cols[3].trim().to_string(),
                cols[5].trim(),
            )
        } else if cols.len() >= 2 {
            // Standard 2-col TSV: category, sentence (also supports `alt1|alt2`)
            (cols[0].trim().to_string(), String::new(), cols[1].trim())
        } else {
            // Plain text (Hufu format): one sentence per line
            ("general".to_string(), String::new(), trimmed)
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
            left_ctx,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    stage: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stage1_rank: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    score_deficit: Option<f64>,
}

#[derive(Debug, Serialize)]
struct WaterfallBucketSummary {
    stage: String,
    count: usize,
    share_of_errors_pct: f64,
    error_rate_pp: f64,
}

#[derive(Debug, Serialize)]
struct WaterfallSummary {
    encode_oov_skipped: usize,
    evaluated: usize,
    top1_hits: usize,
    total_errors: usize,
    freeze_active_cases: usize,
    freeze_active_pct: f64,
    neural_escalated_cases: usize,
    neural_escalated_pct: f64,
    neural_rescues: usize,
    neural_regressions: usize,
    neural_net_gain: isize,
    buckets: Vec<WaterfallBucketSummary>,
}

fn build_waterfall_summary(
    encode_oov_skipped: usize,
    evaluated: usize,
    top1_hits: usize,
    freeze_active_cases: usize,
    neural_escalated_cases: usize,
    neural_rescues: usize,
    neural_regressions: usize,
    stage_counts: &BTreeMap<WaterfallStage, usize>,
) -> WaterfallSummary {
    let total_errors = evaluated.saturating_sub(top1_hits);
    let eval_denom = evaluated.max(1) as f64;
    let err_denom = total_errors.max(1) as f64;
    let buckets: Vec<WaterfallBucketSummary> = WaterfallStage::ALL
        .iter()
        .map(|&stage| {
            let count = stage_counts.get(&stage).copied().unwrap_or(0);
            WaterfallBucketSummary {
                stage: stage.as_str().to_string(),
                count,
                share_of_errors_pct: if total_errors > 0 {
                    (count as f64) * 100.0 / err_denom
                } else {
                    0.0
                },
                error_rate_pp: (count as f64) * 100.0 / eval_denom,
            }
        })
        .collect();
    assert_eq!(
        buckets.iter().map(|b| b.count).sum::<usize>(),
        total_errors,
        "waterfall bucket counts must sum to total_errors"
    );
    WaterfallSummary {
        encode_oov_skipped,
        evaluated,
        top1_hits,
        total_errors,
        freeze_active_cases,
        freeze_active_pct: (freeze_active_cases as f64) * 100.0 / eval_denom,
        neural_escalated_cases,
        neural_escalated_pct: (neural_escalated_cases as f64) * 100.0 / eval_denom,
        neural_rescues,
        neural_regressions,
        neural_net_gain: (neural_rescues as isize) - (neural_regressions as isize),
        buckets,
    }
}

#[derive(Debug, Clone, Serialize)]
struct NbestCandidate {
    rank: usize,
    text: String,
    cand_suffix: String,
    total_score: f64,
    lm_score: f64,
    pure_lm1_score: f64,
    s_chan_and_seg: f64,
    user_score: f64,
    channel_score: f64,
    has_incomplete_tail: bool,
    span_kinds: Vec<SpanKind>,
}

#[derive(Debug, Serialize)]
struct NbestRecord<'a> {
    schema: &'static str,
    index: usize,
    category: &'a str,
    expected: &'a [String],
    keystrokes: &'a str,
    code_mode: &'static str,
    app_profile: &'static str,
    stem2: bool,
    has_fivegram: bool,
    #[serde(default)]
    has_neural: bool,
    beam_width: usize,
    freeze_horizon_keys: usize,
    top_k: usize,
    left_context: &'a str,
    committed_prefix: &'a str,
    hit_rank: Option<usize>,
    candidates: Vec<NbestCandidate>,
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
    #[serde(default)]
    has_neural: bool,
    #[serde(default)]
    beam_width: usize,
    #[serde(default)]
    freeze_horizon_keys: usize,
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
    #[serde(default)]
    topk_k: usize,
    #[serde(default)]
    topk_hits: usize,
    #[serde(default)]
    topk_rate: f64,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    waterfall: Option<WaterfallSummary>,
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

fn filter_full_candidates(
    candidates: &[CandidateView],
    active_key_count: usize,
) -> Vec<&CandidateView> {
    candidates
        .iter()
        .filter(|c| active_key_count == 0 || c.consumed_keys == active_key_count)
        .collect()
}

fn build_nbest_candidates(
    full_cands: &[&CandidateView],
    ortho_scores: &[(f64, f64)],
    prefix: &str,
    top_k: usize,
) -> Vec<NbestCandidate> {
    full_cands
        .iter()
        .take(top_k)
        .enumerate()
        .map(|(idx, c)| {
            let cand_suffix = c.text.clone();
            let text = if prefix.is_empty() {
                cand_suffix.clone()
            } else {
                format!("{prefix}{cand_suffix}")
            };
            let total_score = c.score;
            let channel_score: f64 = c
                .spans
                .iter()
                .map(|sp| sp.total_span_score - sp.lm_score)
                .sum();
            let lm_score = total_score - channel_score;
            let (pure_lm1_score, user_score) = ortho_scores
                .get(idx)
                .copied()
                .unwrap_or((lm_score, 0.0));
            let s_chan_and_seg = (total_score - user_score) - pure_lm1_score;
            let has_incomplete_tail = c
                .spans
                .last()
                .is_some_and(|sp| sp.kind == SpanKind::IncompleteTail);
            let span_kinds = c.spans.iter().map(|sp| sp.kind).collect();
            NbestCandidate {
                rank: idx + 1,
                text,
                cand_suffix,
                total_score,
                lm_score,
                pure_lm1_score,
                s_chan_and_seg,
                user_score,
                channel_score,
                has_incomplete_tail,
                span_kinds,
            }
        })
        .collect()
}

fn evaluate_against_alternatives_pool(
    alt_cmps: &[String],
    prefix: &str,
    cand_texts_full: &[String],
    top1_cmp: &str,
    top_k: usize,
) -> (Option<usize>, bool, bool, bool, bool, usize) {
    let hit_rank = if cand_texts_full.is_empty() {
        let prefix_cmp = strip_spaces(prefix);
        if alt_cmps.contains(&prefix_cmp) {
            Some(1)
        } else {
            None
        }
    } else {
        cand_texts_full
            .iter()
            .take(top_k.max(5))
            .position(|c| {
                let cand_cmp = strip_spaces(c);
                alt_cmps.contains(&cand_cmp)
            })
            .map(|idx| idx + 1)
    };

    let is_top1 = hit_rank == Some(1);
    let is_top1_ci = alt_cmps
        .iter()
        .any(|alt| top1_cmp.eq_ignore_ascii_case(alt));
    let is_top5 = hit_rank.is_some_and(|r| r <= 5);
    let is_topk = hit_rank.is_some_and(|r| r <= top_k);
    let edit_dist = alt_cmps
        .iter()
        .map(|alt| levenshtein_chars(alt, top1_cmp))
        .min()
        .unwrap_or(0);

    (hit_rank, is_top1, is_top1_ci, is_top5, is_topk, edit_dist)
}

#[cfg(test)]
fn evaluate_against_alternatives(
    alt_cmps: &[String],
    prefix: &str,
    cand_texts_full: &[String],
    top1_cmp: &str,
) -> (Option<usize>, bool, bool, bool, usize) {
    let (hit_rank, is_top1, is_top1_ci, is_top5, _, edit_dist) =
        evaluate_against_alternatives_pool(alt_cmps, prefix, cand_texts_full, top1_cmp, 5);
    (hit_rank, is_top1, is_top1_ci, is_top5, edit_dist)
}

fn print_human(r: &SentenceBenchReport, show_errors: usize) {
    println!("=== tiger-mixed-ime Sentence-Level Benchmark ===");
    println!(
        "Corpus       : {} (evaluated {}/{}, skipped OOV: {})",
        r.corpus, r.evaluated, r.total_loaded, r.skipped_oov
    );
    println!(
        "Config       : code_mode={}, profile={}, stem2={}, fivegram={}, neural={}, beam={}, freeze={}, learning=OFF (NOLEARN)",
        r.code_mode,
        r.app_profile,
        r.stem2,
        if r.has_fivegram { "ON" } else { "OFF" },
        if r.has_neural { "ON" } else { "OFF" },
        r.beam_width,
        r.freeze_horizon_keys,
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
    if r.topk_k != 5 {
        println!(
            "Top-{} (Hit@{}): {}/{} ({:.2}%)",
            r.topk_k,
            r.topk_k,
            r.topk_hits,
            r.evaluated,
            r.topk_rate * 100.0
        );
    }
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

    if let Some(ref wf) = r.waterfall {
        println!("\n--- Pipeline Waterfall Attribution ---");
        if wf.freeze_active_cases > 0 {
            println!(
                "Freeze Active: {}/{} ({:.2}%)",
                wf.freeze_active_cases, wf.evaluated, wf.freeze_active_pct
            );
        }
        if r.has_neural {
            println!(
                "Neural Stage2: escalated {}/{} ({:.2}%) | rescues={} | regressions={} | net={:+}",
                wf.neural_escalated_cases,
                wf.evaluated,
                wf.neural_escalated_pct,
                wf.neural_rescues,
                wf.neural_regressions,
                wf.neural_net_gain
            );
        }
        println!(
            "{:<24} {:>6} {:>12} {:>10}",
            "Stage", "Count", "% of Errors", "Corpus pp"
        );
        for b in &wf.buckets {
            if b.count > 0 {
                println!(
                    "{:<24} {:>6} {:>11.2}% {:>9.2}pp",
                    b.stage, b.count, b.share_of_errors_pct, b.error_rate_pp
                );
            }
        }
        let err_pp = (wf.total_errors as f64) * 100.0 / (wf.evaluated.max(1) as f64);
        println!(
            "{:<24} {:>6} {:>11.2}% {:>9.2}pp",
            "Total Errors",
            wf.total_errors,
            if wf.total_errors > 0 { 100.0 } else { 0.0 },
            err_pp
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
            if let Some(ref st) = e.stage {
                let s1 = e
                    .stage1_rank
                    .map(|k| format!("#{k}"))
                    .unwrap_or_else(|| "miss".to_string());
                let deficit_str = e
                    .score_deficit
                    .map(|d| format!(", Δ={d:.2}"))
                    .unwrap_or_default();
                println!(
                    "  [{}] (rank: {}) [stage={st}, s1={s1}{deficit_str}] exp={} | got={} | keys={}",
                    e.category, rk, e.expected, e.actual_top1, e.keystrokes
                );
            } else {
                println!(
                    "  [{}] (rank: {}) exp={} | got={} | keys={}",
                    e.category, rk, e.expected, e.actual_top1, e.keystrokes
                );
            }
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

    if args.no_neural {
        env::set_var("TIGER_NEURAL_BIN", "/nonexistent");
    } else if let Some(ref nn_path) = args.neural_path {
        if !nn_path.is_file() {
            eprintln!("error: --neural file not found: {}", nn_path.display());
            std::process::exit(1);
        }
        env::set_var("TIGER_NEURAL_BIN", nn_path);
    }

    let mut engine = match Engine::load_from_dir(&args.data_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("failed to load engine from {}: {e}", args.data_dir.display());
            std::process::exit(1);
        }
    };
    engine.override_neural_params(args.neural_alpha, args.neural_eos_w, args.neural_gate);
    engine.override_neural_fusion_params(
        args.neural_lambda,
        args.neural_gamma,
        args.neural_bo_gate,
    );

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

    // Objective baseline: disable SQLite user learning (like Hufu's NOLEARN=1)
    let mut cfg = DecodeConfig {
        app_profile: args.app_profile,
        enable_1jian_stem2: args.stem2,
        enable_user_learning: false,
        page_size: args.top_k.max(8),
        ..DecodeConfig::default()
    };
    if let Some(bw) = args.beam_width {
        cfg.beam_width = bw;
    }
    if let Some(fh) = args.freeze_horizon {
        cfg.freeze_horizon_keys = fh;
    }

    let app_profile_str = match args.app_profile {
        AppProfile::General => "general",
        AppProfile::Developer => "developer",
    };
    let has_fivegram = engine.has_fivegram();
    let has_neural = engine.has_neural();

    let mut nbest_writer: Option<BufWriter<File>> = match &args.dump_nbest {
        Some(path) => {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    if let Err(e) = fs::create_dir_all(parent) {
                        eprintln!(
                            "failed creating parent directory for {}: {e}",
                            path.display()
                        );
                        std::process::exit(1);
                    }
                }
            }
            match File::create(path) {
                Ok(f) => Some(BufWriter::new(f)),
                Err(e) => {
                    eprintln!("failed creating --dump-nbest {}: {e}", path.display());
                    std::process::exit(1);
                }
            }
        }
        None => None,
    };

    let mut evaluated = 0usize;
    let mut skipped_oov = 0usize;
    let mut top1_hits = 0usize;
    let mut top1_ci_case = 0usize;
    let mut top5_hits = 0usize;
    let mut topk_hits = 0usize;
    let mut total_chars = 0usize;
    let mut total_edit_distance = 0usize;
    let mut total_keystrokes = 0usize;

    let mut key_latencies_ns: Vec<u128> = Vec::new();
    let mut sent_latencies_ns: Vec<u128> = Vec::new();
    let mut by_cat: BTreeMap<String, GroupAccum> = BTreeMap::new();
    let mut by_len: BTreeMap<String, GroupAccum> = BTreeMap::new();
    let mut errors: Vec<ErrorCase> = Vec::new();
    let mut freeze_active_cases = 0usize;
    let mut neural_escalated_cases = 0usize;
    let mut neural_rescues = 0usize;
    let mut neural_regressions = 0usize;
    let mut stage_counts: BTreeMap<WaterfallStage, usize> = BTreeMap::new();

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

        let eval_idx = evaluated;
        evaluated += 1;
        let mut session = Session::new(cfg.clone());
        let initial_hist = if args.respect_left_ctx && !case.left_ctx.is_empty() {
            session.sync_context(&case.left_ctx);
            session.snapshot(&engine).committed_history
        } else {
            String::new()
        };
        let t_sent = Instant::now();
        let snap = if args.fast_seq {
            let t_key = Instant::now();
            let s = session.handle_sequence_fast(&engine, &keystrokes);
            key_latencies_ns.push(t_key.elapsed().as_nanos());
            s
        } else {
            let mut s = session.snapshot(&engine);
            for ch in keystrokes.chars() {
                let t_key = Instant::now();
                s = session.handle_key(&engine, char_to_action(ch));
                key_latencies_ns.push(t_key.elapsed().as_nanos());
            }
            s
        };
        sent_latencies_ns.push(t_sent.elapsed().as_nanos());

        let alt_cmps: Vec<String> = norm_alts.iter().map(|alt| strip_spaces(alt)).collect();
        let target_cmp = &alt_cmps[0];
        let prefix = if initial_hist.is_empty() {
            snap.committed_history.as_str()
        } else {
            snap.committed_history
                .strip_prefix(initial_hist.as_str())
                .unwrap_or("")
                .trim_start()
        };
        let full_cand_text = |c_text: &str| -> String {
            if prefix.is_empty() {
                c_text.to_string()
            } else {
                format!("{prefix}{c_text}")
            }
        };
        let full_cands = filter_full_candidates(&snap.candidates, snap.active_key_count);
        let pool_depth = args.top_k.max(5);
        let eval_pool_full: Vec<String> = full_cands
            .iter()
            .take(pool_depth)
            .map(|c| full_cand_text(&c.text))
            .collect();
        let top1_raw = eval_pool_full
            .first()
            .cloned()
            .unwrap_or_else(|| prefix.to_string());
        let top1_cmp = strip_spaces(&top1_raw);

        let (hit_rank, is_top1, is_top1_ci, is_top5, is_topk, edit_dist) =
            evaluate_against_alternatives_pool(
                &alt_cmps,
                prefix,
                &eval_pool_full,
                &top1_cmp,
                args.top_k,
            );

        if let Some(writer) = nbest_writer.as_mut() {
            let ortho_scores = session.last_candidate_orthogonal_scores();
            let nbest_cands = build_nbest_candidates(&full_cands, ortho_scores, prefix, args.top_k);
            let nbest_hit_rank = nbest_cands
                .iter()
                .position(|cand| {
                    let cand_cmp = strip_spaces(&cand.text);
                    alt_cmps.contains(&cand_cmp)
                })
                .map(|idx| idx + 1);
            let rec = NbestRecord {
                schema: "tiger_nbest_v1",
                index: eval_idx,
                category: &case.category,
                expected: &norm_alts,
                keystrokes: &keystrokes,
                code_mode: args.code_mode.as_str(),
                app_profile: app_profile_str,
                stem2: args.stem2,
                has_fivegram,
                has_neural,
                beam_width: cfg.beam_width,
                freeze_horizon_keys: cfg.freeze_horizon_keys,
                top_k: args.top_k,
                left_context: initial_hist.as_str(),
                committed_prefix: prefix,
                hit_rank: nbest_hit_rank,
                candidates: nbest_cands,
            };
            let json_line = serde_json::to_string(&rec).expect("serialize NbestRecord");
            if let Err(e) = writeln!(writer, "{json_line}") {
                eprintln!("failed writing --dump-nbest line: {e}");
                std::process::exit(1);
            }
        }

        let char_len = target_cmp.chars().count();
        let key_len = keystrokes.chars().count();

        if args.waterfall {
            let (neural_escalated, stage1_top1_opt, _stage1_gap, frozen_len) =
                session.last_step_telemetry();
            if frozen_len > 0 {
                freeze_active_cases += 1;
            }
            if neural_escalated {
                neural_escalated_cases += 1;
            }
            if let Some(s1_text) = stage1_top1_opt {
                let s1_cmp = strip_spaces(&full_cand_text(s1_text));
                let s1_hit = alt_cmps.contains(&s1_cmp);
                if !s1_hit && is_top1 {
                    neural_rescues += 1;
                } else if s1_hit && !is_top1 {
                    neural_regressions += 1;
                }
            }
        }

        if is_top1 {
            top1_hits += 1;
        } else {
            let (stage, stage1_rank, score_deficit) = if args.waterfall {
                let wf_alts: Vec<String> = if initial_hist.is_empty() {
                    alt_cmps.clone()
                } else {
                    let init_cmp = strip_spaces(&initial_hist);
                    alt_cmps.iter().map(|a| format!("{init_cmp}{a}")).collect()
                };
                let diag =
                    engine.diagnose_waterfall(&keystrokes, &wf_alts, &cfg, Some(&session));
                *stage_counts.entry(diag.stage).or_insert(0) += 1;
                (
                    Some(diag.stage.as_str().to_string()),
                    diag.stage1_rank,
                    diag.score_deficit,
                )
            } else {
                (None, None, None)
            };
            errors.push(ErrorCase {
                category: case.category.clone(),
                expected: norm_alts.join("|"),
                actual_top1: top1_raw,
                hit_rank,
                keystrokes: keystrokes.clone(),
                stage,
                stage1_rank,
                score_deficit,
            });
        }
        if is_top1_ci {
            top1_ci_case += 1;
        }
        if is_top5 {
            top5_hits += 1;
        }
        if is_topk {
            topk_hits += 1;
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

    if let Some(mut writer) = nbest_writer {
        if let Err(e) = writer.flush() {
            eprintln!("failed flushing --dump-nbest output: {e}");
            std::process::exit(1);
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
        app_profile: app_profile_str.to_string(),
        stem2: args.stem2,
        has_fivegram,
        has_neural,
        beam_width: cfg.beam_width,
        freeze_horizon_keys: cfg.freeze_horizon_keys,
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
        topk_k: args.top_k,
        topk_hits,
        topk_rate: topk_hits as f64 / n,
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
        waterfall: if args.waterfall {
            Some(build_waterfall_summary(
                skipped_oov,
                evaluated,
                top1_hits,
                freeze_active_cases,
                neural_escalated_cases,
                neural_rescues,
                neural_regressions,
                &stage_counts,
            ))
        } else {
            None
        },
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

    #[test]
    fn test_cli_flags_and_nbest_decomposition() {
        use tiger_types::SpanDebug;

        // Default top_k is 5 without --dump-nbest, and 16 with --dump-nbest when --top-k omitted.
        let a_default = Args::parse_from(Vec::<String>::new()).expect("default args");
        assert_eq!(a_default.top_k, 5);
        assert_eq!(a_default.beam_width, None);
        assert_eq!(a_default.freeze_horizon, None);

        let a_dump = Args::parse_from(vec![
            "--dump-nbest".to_string(),
            "/tmp/out.jsonl".to_string(),
            "--beam-width".to_string(),
            "128".to_string(),
            "--freeze-horizon".to_string(),
            "999".to_string(),
        ])
        .expect("dump args");
        assert_eq!(a_dump.top_k, 16);
        assert_eq!(a_dump.beam_width, Some(128));
        assert_eq!(a_dump.freeze_horizon, Some(999));

        let a_override = Args::parse_from(vec![
            "--dump-nbest".to_string(),
            "/tmp/out.jsonl".to_string(),
            "--top-k".to_string(),
            "8".to_string(),
            "--neural".to_string(),
            "/tmp/model.tgrnn".to_string(),
            "--neural-alpha".to_string(),
            "0.42".to_string(),
            "--neural-eos-w".to_string(),
            "0.12".to_string(),
            "--neural-gate".to_string(),
            "2.5".to_string(),
            "--neural-lambda".to_string(),
            "0.28".to_string(),
            "--neural-gamma".to_string(),
            "0.08".to_string(),
            "--neural-bo-gate".to_string(),
            "1.6".to_string(),
        ])
        .expect("override top-k and neural flags");
        assert_eq!(a_override.top_k, 8);
        assert_eq!(a_override.neural_path, Some(PathBuf::from("/tmp/model.tgrnn")));
        assert!(!a_override.no_neural);
        assert_eq!(a_override.neural_alpha, Some(0.42));
        assert_eq!(a_override.neural_eos_w, Some(0.12));
        assert_eq!(a_override.neural_gate, Some(2.5));
        assert_eq!(a_override.neural_lambda, Some(0.28));
        assert_eq!(a_override.neural_gamma, Some(0.08));
        assert_eq!(a_override.neural_bo_gate, Some(1.6));

        let a_no_neural = Args::parse_from(vec!["--no-neural".to_string()]).expect("no-neural");
        assert!(a_no_neural.no_neural);
        assert_eq!(a_no_neural.neural_path, None);

        // Partial candidates (`consumed_keys < active_key_count`) are excluded; score decomposition sums to total_score.
        let full_cand = CandidateView {
            text: "测试".to_string(),
            score: -8.35,
            confidence: 0.8,
            comment: None,
            spans: vec![
                SpanDebug {
                    raw_code: "ko".to_string(),
                    surface: "测".to_string(),
                    kind: SpanKind::Primary2,
                    dict_rank: 1,
                    locked_rank: None,
                    is_frozen: false,
                    lm_score: -6.4,
                    tier_delta: 0.0,
                    rank_penalty: 0.0,
                    cs_delta: 0.0,
                    user_delta: 0.0,
                    annotation: None,
                    total_span_score: -4.8,
                },
                SpanDebug {
                    raw_code: "sp".to_string(),
                    surface: "试".to_string(),
                    kind: SpanKind::IncompleteTail,
                    dict_rank: 1,
                    locked_rank: None,
                    is_frozen: false,
                    lm_score: -5.2,
                    tier_delta: 0.0,
                    rank_penalty: 0.0,
                    cs_delta: 0.0,
                    user_delta: 0.0,
                    annotation: None,
                    total_span_score: -3.6,
                },
            ],
            consumed_keys: 4,
        };
        let partial_cand = CandidateView {
            text: "测".to_string(),
            score: -9.35,
            confidence: 0.0,
            comment: Some("前段上屏".to_string()),
            spans: vec![full_cand.spans[0].clone()],
            consumed_keys: 2,
        };
        let raw_cands = vec![full_cand, partial_cand];
        let filtered = filter_full_candidates(&raw_cands, 4);
        assert_eq!(filtered.len(), 1);

        let ortho = vec![(-10.1, 0.25)];
        let nbest = build_nbest_candidates(&filtered, &ortho, "已", 16);
        assert_eq!(nbest.len(), 1);
        assert_eq!(nbest[0].rank, 1);
        assert_eq!(nbest[0].text, "已测试");
        assert_eq!(nbest[0].cand_suffix, "测试");
        assert!((nbest[0].pure_lm1_score - (-10.1)).abs() < 1e-12);
        assert!((nbest[0].user_score - 0.25).abs() < 1e-12);
        assert!(
            ((nbest[0].pure_lm1_score + nbest[0].s_chan_and_seg + nbest[0].user_score)
                - nbest[0].total_score)
                .abs()
                < 1e-12
        );
        assert!(nbest[0].has_incomplete_tail);
        assert_eq!(
            nbest[0].span_kinds,
            vec![SpanKind::Primary2, SpanKind::IncompleteTail]
        );
        assert!(((nbest[0].lm_score + nbest[0].channel_score) - nbest[0].total_score).abs() < 1e-12);
    }

    #[test]
    fn test_waterfall_flag_and_bucket_sum_invariant() {
        let a_default = Args::parse_from(Vec::<String>::new()).expect("default args");
        assert!(!a_default.waterfall);
        let a_wf = Args::parse_from(vec!["--waterfall".to_string()]).expect("waterfall flag");
        assert!(a_wf.waterfall);

        let mut counts = BTreeMap::new();
        counts.insert(WaterfallStage::DictOrGateMiss, 2);
        counts.insert(WaterfallStage::FreezeLockMiss, 1);
        counts.insert(WaterfallStage::HomocodeSymmetryTie, 3);
        counts.insert(WaterfallStage::ModelRankMiss, 4);

        let wf = build_waterfall_summary(1, 100, 90, 12, 25, 7, 2, &counts);
        assert_eq!(wf.total_errors, 10);
        assert_eq!(wf.buckets.len(), WaterfallStage::ALL.len());
        assert_eq!(wf.buckets.iter().map(|b| b.count).sum::<usize>(), wf.total_errors);
        assert_eq!(wf.neural_net_gain, 5);
        assert!((wf.freeze_active_pct - 12.0).abs() < 1e-9);
        assert!((wf.neural_escalated_pct - 25.0).abs() < 1e-9);

        let total_share: f64 = wf.buckets.iter().map(|b| b.share_of_errors_pct).sum();
        assert!((total_share - 100.0).abs() < 1e-9);
    }

    #[test]
    fn test_respect_left_ctx_and_fast_seq_cli_flags_and_chime_tsv_left_ctx_parse() {
        let a_default = Args::parse_from(Vec::<String>::new()).expect("default args");
        assert!(!a_default.respect_left_ctx);
        assert!(!a_default.fast_seq);

        let a_flags = Args::parse_from(vec![
            "--respect-left-ctx".to_string(),
            "--fast-seq".to_string(),
        ])
        .expect("left-ctx and fast-seq flags");
        assert!(a_flags.respect_left_ctx);
        assert!(a_flags.fast_seq);

        let tmp_path = std::env::temp_dir().join("tiger_sentence_bench_left_ctx_test.tsv");
        let sample = "\
# comment line
context_homophones\tpinyin\tchat\t依法保障公民的合法\tquanli\t权利
general\t今天天气真好
";
        fs::write(&tmp_path, sample).expect("write temp corpus");
        let cases = load_corpus(&tmp_path, None).expect("load temp corpus");
        let _ = fs::remove_file(&tmp_path);

        assert_eq!(cases.len(), 2);
        assert_eq!(cases[0].category, "context_homophones");
        assert_eq!(cases[0].left_ctx, "依法保障公民的合法");
        assert_eq!(cases[0].alternatives, vec!["权利"]);
        assert_eq!(cases[1].category, "general");
        assert_eq!(cases[1].left_ctx, "");
        assert_eq!(cases[1].alternatives, vec!["今天天气真好"]);
    }
}
