#![forbid(unsafe_code)]

mod bench_common;

use std::collections::BTreeMap;
use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use bench_common::{char_to_action, levenshtein_chars, percentile_us, ArgCursor};
use serde::Serialize;
use tiger_core::{CandidateGateMeta, Engine, Session, WaterfallStage};
use tiger_types::{CandidateView, DecodeConfig, InputScheme, SpanKind};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CodeMode { Standard, TwoCode, Full }

impl CodeMode {
    fn as_str(self) -> &'static str {
        match self { Self::Standard => "standard", Self::TwoCode => "2code", Self::Full => "full" }
    }
    fn parse(s: &str) -> Result<Self, String> {
        match s {
            "standard" | "std" | "234" => Ok(Self::Standard),
            "2code" | "two" | "2" => Ok(Self::TwoCode),
            "full" | "4code" | "4" => Ok(Self::Full),
            _ => Err(format!("invalid --code-mode '{s}' (expected: standard | 2code | full)")),
        }
    }
}

#[derive(Debug, Clone)]
struct Args {
    data_dir: PathBuf, corpus_path: PathBuf, scheme: InputScheme, code_mode: CodeMode,
    beam_width: Option<usize>, freeze_horizon: Option<usize>, top_k: usize,
    dump_nbest: Option<PathBuf>, limit: Option<usize>, seed: u64, show_errors: usize,
    record_path: Option<PathBuf>, tag: Option<String>, json_output: bool, only_category: Option<String>,
    neural_path: Option<PathBuf>, no_neural: bool,
    neural_alpha: Option<f32>, neural_eos_w: Option<f32>, neural_gate: Option<f32>,
    neural_lambda: Option<f32>, neural_gamma: Option<f32>, neural_bo_gate: Option<f32>,
    waterfall: bool, respect_left_ctx: bool, fast_seq: bool, packs: Vec<String>,
}

impl Args {
    fn parse() -> Result<Self, String> { Self::parse_from(env::args().skip(1)) }

    fn parse_from<I: IntoIterator<Item = String>>(iter: I) -> Result<Self, String> {
        let (mut data_dir, mut corpus_path) = (PathBuf::from("data"), PathBuf::from("benchmarks/sentences_suite.tsv"));
        let mut scheme = InputScheme::Tiger;
        let mut code_mode = CodeMode::Standard;
        let (mut json_output, mut no_neural, mut waterfall, mut respect_left_ctx, mut fast_seq) = (false, false, false, false, false);
        let (mut beam_width, mut freeze_horizon, mut top_k_opt, mut limit) = (None, None, None, None);
        let (mut dump_nbest, mut record_path, mut neural_path, mut tag, mut only_category) = (None, None, None, None, None);
        let (mut seed, mut show_errors) = (20261204u64, 15usize);
        let (mut neural_alpha, mut neural_eos_w, mut neural_gate) = (None, None, None);
        let (mut neural_lambda, mut neural_gamma, mut neural_bo_gate) = (None, None, None);
        let mut packs: Vec<String> = Vec::new();

        let mut cur = ArgCursor::new(iter);
        while let Some(flag) = cur.next_flag() {
            match flag {
                "-h" | "--help" => { print_usage(); std::process::exit(0); }
                "--data" => data_dir = cur.path("--data")?,
                "--corpus" => corpus_path = cur.path("--corpus")?,
                "--scheme" => {
                    let v = cur.val("--scheme")?;
                    scheme = InputScheme::parse(v)
                        .ok_or_else(|| format!("invalid --scheme '{v}' (expected: tiger | mohu-zrm)"))?;
                }
                "--code-mode" => code_mode = CodeMode::parse(cur.val("--code-mode")?)?,
                "--beam-width" => beam_width = cur.pos_usize("--beam-width")?,
                "--freeze-horizon" => freeze_horizon = Some(cur.parse_val("--freeze-horizon")?),
                "--top-k" => top_k_opt = cur.pos_usize("--top-k")?,
                "--dump-nbest" => dump_nbest = Some(cur.path("--dump-nbest")?),
                "--limit" => limit = Some(cur.parse_val("--limit")?),
                "--seed" => seed = cur.parse_val("--seed")?,
                "--show-errors" => show_errors = cur.parse_val("--show-errors")?,
                "--record" => record_path = Some(cur.path("--record")?),
                "--tag" => tag = Some(cur.val("--tag")?.to_string()),
                "--category" => only_category = Some(cur.val("--category")?.to_string()),
                "--json" => json_output = true,
                "--neural" => { neural_path = Some(cur.path("--neural")?); no_neural = false; }
                "--no-neural" => { no_neural = true; neural_path = None; }
                "--neural-alpha" => neural_alpha = cur.finite_f32("--neural-alpha")?,
                "--neural-eos-w" => neural_eos_w = cur.finite_f32("--neural-eos-w")?,
                "--neural-gate" => neural_gate = cur.finite_f32("--neural-gate")?,
                "--neural-lambda" => neural_lambda = cur.finite_f32("--neural-lambda")?,
                "--neural-gamma" => neural_gamma = cur.finite_f32("--neural-gamma")?,
                "--neural-bo-gate" => neural_bo_gate = cur.finite_f32("--neural-bo-gate")?,
                "--waterfall" => waterfall = true,
                "--respect-left-ctx" => respect_left_ctx = true,
                "--fast-seq" => fast_seq = true,
                "--pack" => {
                    let pack_id = cur.val("--pack")?.trim();
                    if pack_id.is_empty() { return Err("--pack requires a non-empty pack id".to_string()); }
                    packs.push(pack_id.to_string());
                }
                other => return Err(format!("unknown argument: {other}")),
            }
        }
        let top_k = top_k_opt.unwrap_or(if dump_nbest.is_some() { 16 } else { 5 });
        Ok(Self {
            data_dir, corpus_path, scheme, code_mode, beam_width, freeze_horizon, top_k, dump_nbest,
            limit, seed, show_errors, record_path, tag, json_output, only_category, neural_path, no_neural,
            neural_alpha, neural_eos_w, neural_gate, neural_lambda, neural_gamma, neural_bo_gate,
            waterfall, respect_left_ctx, fast_seq, packs,
        })
    }
}

fn print_usage() {
    eprintln!(
        "sentence-bench — Sentence-Level Benchmark for tiger-mixed-ime\n\n\
USAGE:\n  cargo run --release --bin sentence-bench -- [OPTIONS]\n\n\
OPTIONS:\n\
  --data <dir>           Data directory (default: ./data)\n\
  --corpus <path>        Corpus file: TSV or plain .txt (default: benchmarks/sentences_suite.tsv)\n\
  --scheme <scheme>      Input scheme: tiger | mohu-zrm (default: tiger)\n\
  --code-mode <mode>     Encoding mode: standard | 2code | full (default: standard)\n\
  --pack <id>            Enable an extra dictionary pack (repeatable, e.g. --pack developer)\n\
  --beam-width <N>       Override decoder beam width (default: 48)\n\
  --freeze-horizon <N>   Override Chime-style freeze horizon keys (default: 8)\n\
  --top-k <K>            Candidate pool depth K >= 1 (default: 5, or 16 with --dump-nbest)\n\
  --dump-nbest <path>    Export per-sentence N-best candidates in tiger_nbest_v1 JSONL format\n\
  --limit <N>            Randomly sample N sentences (deterministic via --seed)\n\
  --seed <S>             PRNG seed for --limit sampling (default: 20261204)\n\
  --category <name>      Only evaluate sentences matching this category\n\
  --show-errors <N>      Number of error cases to print (default: 15, 0 to hide)\n\
  --record <path>        Append summary JSON line to a history.jsonl ledger\n\
  --tag <label>          Optional label stored in --record output\n\
  --neural <path>        Load a neural reranker binary (sets TIGER_NEURAL_BIN)\n\
  --no-neural            Disable neural reranker (sets TIGER_NEURAL_BIN=/nonexistent)\n\
  --neural-alpha <f32>   Override neural reranker candidate log-prob weight\n\
  --neural-eos-w <f32>   Override neural reranker <eos> log-prob weight\n\
  --neural-gate <f32>    Override neural reranker Stage-1 margin gate threshold\n\
  --neural-lambda <f32>  Override Stage-1 pure LM interpolation weight lambda_s1 in [0, 1]\n\
  --neural-gamma <f32>   Override per-CJK-char SNLM length compensation weight\n\
  --neural-bo-gate <f32> Override 5-gram backoff margin gate boost (nats)\n\
  --waterfall            Enable stage-by-stage counterfactual waterfall error attribution\n\
  --respect-left-ctx     Sync Chime TSV cols[3] left_ctx into session history before decoding\n\
  --fast-seq             Use Session::handle_sequence_fast instead of key-by-key handle_key\n\
  --json                 Print full report as JSON\n\
  -h, --help             Show this help message"
    );
}

#[derive(Debug, Clone)]
struct SentenceCase { category: String, left_ctx: String, alternatives: Vec<String> }

struct Rng64(u64);
impl Rng64 {
    fn new(seed: u64) -> Self { Self(if seed == 0 { 0x9e3779b97f4a7c15 } else { seed }) }
    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let mut x = self.0;
            x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
            self.0 = x;
            slice.swap(i, (x.wrapping_mul(0x2545F4914F6CDD1D) as usize) % (i + 1));
        }
    }
}

fn parse_pipe_alternatives(expected_col: &str) -> Vec<String> {
    expected_col.split('|').map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).collect()
}

fn load_corpus(path: &Path, only_category: Option<&str>) -> Result<Vec<SentenceCase>, String> {
    let raw = fs::read_to_string(path).map_err(|e| format!("failed reading corpus {}: {e}", path.display()))?;
    let mut cases = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') { continue; }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        let (category, left_ctx, expected_raw) = if cols.len() >= 6 {
            (cols[0].trim().to_string(), cols[3].trim().to_string(), cols[5].trim())
        } else if cols.len() >= 2 {
            (cols[0].trim().to_string(), String::new(), cols[1].trim())
        } else {
            ("general".to_string(), String::new(), trimmed)
        };
        let alternatives = parse_pipe_alternatives(expected_raw);
        if !alternatives.is_empty() && !only_category.is_some_and(|f| category != f) {
            cases.push(SentenceCase { category, left_ctx, alternatives });
        }
    }
    Ok(cases)
}

fn normalize_target_sentence(s: &str) -> String {
    s.chars().filter(|&c| {
        !matches!(c, '，' | '。' | '！' | '？' | '、' | '；' | '：' | '“' | '”' | '‘' | '’' | '（' | '）' | '《' | '》' | '【' | '】' | '—' | '…' | ',' | '.' | '!' | '?')
    }).collect::<String>().trim().to_string()
}

fn is_cjk(c: char) -> bool {
    matches!(c as u32, 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x2EBEF)
}

fn encode_sentence(engine: &Engine, sentence: &str, mode: CodeMode, scheme: InputScheme) -> Option<String> {
    let encoded = match mode {
        CodeMode::Standard => engine.encode_sentence_hint_for_scheme(sentence, false, scheme),
        CodeMode::TwoCode | CodeMode::Full => {
            let (mut out, mut ascii_buf) = (String::new(), String::new());
            let flush_ascii = |buf: &mut String, out: &mut String, before_cjk: bool| {
                let trimmed = buf.trim_end();
                if !trimmed.is_empty() {
                    let encoded_ascii = engine.encode_sentence_hint_for_scheme(trimmed, false, scheme);
                    out.push_str(&encoded_ascii);
                    if before_cjk && !encoded_ascii.ends_with('\'') {
                        if let Some(last_tok) = trimmed.split_whitespace().last() {
                            let is_open_cap = last_tok.chars().next().is_some_and(|c| c.is_ascii_uppercase())
                                && last_tok.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'));
                            if is_open_cap {
                                out.push('\'');
                            }
                        }
                    }
                }
                buf.clear();
            };
            for ch in sentence.chars() {
                if is_cjk(ch) {
                    flush_ascii(&mut ascii_buf, &mut out, true);
                    let info = engine.lookup_chars_for_scheme(&ch.to_string(), true, scheme);
                    let codes = info.first().map(|i| &i.codes).filter(|c| !c.is_empty())?;
                    let chosen = if mode == CodeMode::TwoCode {
                        codes.iter().find(|b| b.code.len() == 2).map_or_else(|| codes[0].code.chars().take(2).collect(), |b| b.code.clone())
                    } else if scheme == InputScheme::MohuZrm {
                        // In MohuZrm, `codes` is sorted by (reading_weight DESC, len ASC), so pick the FIRST longest code
                        // (preserving primary reading and canonical Huma radical keys rather than the last rare alias).
                        let max_len = codes.iter().filter(|b| b.tier != SpanKind::Single1).map(|b| b.code.len()).max().unwrap_or(0);
                        codes.iter().find(|b| b.tier != SpanKind::Single1 && b.code.len() == max_len).unwrap_or(&codes[0]).code.clone()
                    } else {
                        codes.iter().filter(|b| b.tier != SpanKind::Single1).max_by_key(|b| b.code.len()).unwrap_or(&codes[0]).code.clone()
                    };
                    out.push_str(&chosen);
                } else if ch != ' ' || !ascii_buf.is_empty() {
                    ascii_buf.push(ch);
                }
            }
            flush_ascii(&mut ascii_buf, &mut out, false);
            out
        }
    };
    (!encoded.is_empty() && encoded.is_ascii()).then_some(encoded)
}

fn wilson_95_ci(hits: usize, total: usize) -> (f64, f64) {
    if total == 0 { return (0.0, 0.0); }
    let (n, p, z) = (total as f64, hits as f64 / total as f64, 1.959963984540054f64);
    let z2 = z * z;
    let denom = 1.0 + z2 / n;
    let center = (p + z2 / (2.0 * n)) / denom;
    let margin = (z * ((p * (1.0 - p) + z2 / (4.0 * n)) / n).sqrt()) / denom;
    ((center - margin).max(0.0), (center + margin).min(1.0))
}

#[derive(Debug, Default)]
struct GroupAccum {
    cases: usize, top1: usize, top1_ci_case: usize, top5: usize,
    total_chars: usize, edit_dist: usize, total_keys: usize,
}

#[derive(Debug, Serialize)]
struct GroupSummary {
    name: String, cases: usize, top1_hits: usize, top1_rate: f64,
    top1_case_insensitive_rate: f64, top5_rate: f64, char_accuracy: f64, kspc: f64,
}

impl GroupAccum {
    fn finalize(self, name: String) -> GroupSummary {
        let (n, c) = (self.cases.max(1) as f64, self.total_chars.max(1) as f64);
        GroupSummary {
            name, cases: self.cases, top1_hits: self.top1, top1_rate: self.top1 as f64 / n,
            top1_case_insensitive_rate: self.top1_ci_case as f64 / n, top5_rate: self.top5 as f64 / n,
            char_accuracy: (1.0 - self.edit_dist as f64 / c).max(0.0), kspc: self.total_keys as f64 / c,
        }
    }
}

#[derive(Debug, Serialize)]
struct ErrorCase {
    category: String, expected: String, actual_top1: String, hit_rank: Option<usize>, keystrokes: String,
    #[serde(skip_serializing_if = "Option::is_none")] stage: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")] stage1_rank: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")] score_deficit: Option<f64>,
}

#[derive(Debug, Serialize)]
struct WaterfallBucketSummary { stage: String, count: usize, share_of_errors_pct: f64, error_rate_pp: f64 }

#[derive(Debug, Serialize)]
struct WaterfallSummary {
    encode_oov_skipped: usize, evaluated: usize, top1_hits: usize, total_errors: usize,
    freeze_active_cases: usize, freeze_active_pct: f64, neural_escalated_cases: usize, neural_escalated_pct: f64,
    neural_rescues: usize, neural_regressions: usize, neural_net_gain: isize, buckets: Vec<WaterfallBucketSummary>,
}

#[allow(clippy::too_many_arguments)]
fn build_waterfall_summary(
    encode_oov_skipped: usize, evaluated: usize, top1_hits: usize, freeze_active_cases: usize,
    neural_escalated_cases: usize, neural_rescues: usize, neural_regressions: usize,
    stage_counts: &BTreeMap<WaterfallStage, usize>,
) -> WaterfallSummary {
    let total_errors = evaluated.saturating_sub(top1_hits);
    let (eval_denom, err_denom) = (evaluated.max(1) as f64, total_errors.max(1) as f64);
    let buckets: Vec<WaterfallBucketSummary> = WaterfallStage::ALL.iter().map(|&stage| {
        let count = stage_counts.get(&stage).copied().unwrap_or(0);
        WaterfallBucketSummary {
            stage: stage.as_str().to_string(), count,
            share_of_errors_pct: if total_errors > 0 { (count as f64) * 100.0 / err_denom } else { 0.0 },
            error_rate_pp: (count as f64) * 100.0 / eval_denom,
        }
    }).collect();
    assert_eq!(buckets.iter().map(|b| b.count).sum::<usize>(), total_errors);
    WaterfallSummary {
        encode_oov_skipped, evaluated, top1_hits, total_errors, freeze_active_cases,
        freeze_active_pct: (freeze_active_cases as f64) * 100.0 / eval_denom,
        neural_escalated_cases, neural_escalated_pct: (neural_escalated_cases as f64) * 100.0 / eval_denom,
        neural_rescues, neural_regressions, neural_net_gain: (neural_rescues as isize) - (neural_regressions as isize),
        buckets,
    }
}

#[derive(Debug, Clone, Serialize)]
struct NbestCandidate {
    rank: usize, text: String, cand_suffix: String, total_score: f64, lm_score: f64,
    pure_lm1_score: f64, s_chan_and_seg: f64, user_score: f64, channel_score: f64,
    has_incomplete_tail: bool, span_kinds: Vec<SpanKind>,
    last_matched_word_w: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    min_fg_order: Option<u8>,
}

#[derive(Debug, Serialize)]
struct NbestRecord<'a> {
    schema: &'static str, index: usize, category: &'a str, expected: &'a [String],
    keystrokes: &'a str, scheme: &'static str, code_mode: &'static str, has_fivegram: bool,
    #[serde(default)] has_neural: bool,
    beam_width: usize, freeze_horizon_keys: usize, top_k: usize,
    left_context: &'a str, committed_prefix: &'a str, hit_rank: Option<usize>,
    bo_boost_mult: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    top0_isolated_2char_w: Option<f64>,
    candidates: Vec<NbestCandidate>,
}

#[derive(Debug, Serialize)]
struct SentenceBenchReport {
    timestamp_unix: u64, tag: Option<String>, corpus: String, scheme: String, code_mode: String, has_fivegram: bool,
    #[serde(default)] has_neural: bool,
    #[serde(default)] beam_width: usize,
    #[serde(default)] freeze_horizon_keys: usize,
    #[serde(default)] enabled_packs: Vec<String>,
    total_loaded: usize, evaluated: usize, skipped_oov: usize,
    top1_hits: usize, top1_rate: f64, top1_wilson95_low: f64, top1_wilson95_high: f64,
    top1_case_insensitive_rate: f64, top5_hits: usize, top5_rate: f64,
    #[serde(default)] topk_k: usize,
    #[serde(default)] topk_hits: usize,
    #[serde(default)] topk_rate: f64,
    total_chars: usize, total_edit_distance: usize, cer: f64, char_accuracy: f64,
    total_keystrokes: usize, kspc: f64,
    key_p50_us: f64, key_p95_us: f64, key_p99_us: f64,
    sentence_p50_ms: f64, sentence_p95_ms: f64, sentence_p99_ms: f64,
    by_category: Vec<GroupSummary>, by_length: Vec<GroupSummary>,
    #[serde(skip_serializing_if = "Option::is_none")] waterfall: Option<WaterfallSummary>,
    errors: Vec<ErrorCase>,
}

fn length_bucket(char_len: usize) -> &'static str {
    match char_len {
        0..=5 => "01..05 chars", 6..=10 => "06..10 chars", 11..=15 => "11..15 chars",
        16..=20 => "16..20 chars", 21..=30 => "21..30 chars", _ => "31+ chars",
    }
}

fn strip_spaces(s: &str) -> String { s.chars().filter(|c| !c.is_whitespace()).collect() }

fn filter_full_candidates(candidates: &[CandidateView], active_key_count: usize) -> Vec<&CandidateView> {
    candidates.iter().filter(|c| active_key_count == 0 || c.consumed_keys == active_key_count).collect()
}

fn build_nbest_candidates(
    full_cands: &[&CandidateView],
    ortho_scores: &[(f64, f64)],
    gate_meta: &[CandidateGateMeta],
    prefix: &str,
    top_k: usize,
) -> Vec<NbestCandidate> {
    full_cands.iter().take(top_k).enumerate().map(|(idx, c)| {
        let cand_suffix = c.text.clone();
        let text = if prefix.is_empty() { cand_suffix.clone() } else { format!("{prefix}{cand_suffix}") };
        let total_score = c.score;
        let channel_score: f64 = c.spans.iter().map(|sp| sp.total_span_score - sp.lm_score).sum();
        let lm_score = total_score - channel_score;
        let (pure_lm1_score, user_score) = ortho_scores.get(idx).copied().unwrap_or((lm_score, 0.0));
        let meta = gate_meta.get(idx).copied().unwrap_or_default();
        NbestCandidate {
            rank: idx + 1, text, cand_suffix, total_score, lm_score, pure_lm1_score,
            s_chan_and_seg: (total_score - user_score) - pure_lm1_score, user_score, channel_score,
            has_incomplete_tail: c.spans.last().is_some_and(|sp| sp.kind == SpanKind::IncompleteTail),
            span_kinds: c.spans.iter().map(|sp| sp.kind).collect(),
            last_matched_word_w: meta.last_matched_word_w,
            min_fg_order: meta.min_fg_order,
        }
    }).collect()
}

fn evaluate_against_alternatives_pool(
    alt_cmps: &[String], prefix: &str, cand_texts_full: &[String], top1_cmp: &str, top_k: usize,
) -> (Option<usize>, bool, bool, bool, bool, usize) {
    let hit_rank = if cand_texts_full.is_empty() {
        alt_cmps.contains(&strip_spaces(prefix)).then_some(1)
    } else {
        cand_texts_full.iter().take(top_k.max(5)).position(|c| alt_cmps.contains(&strip_spaces(c))).map(|i| i + 1)
    };
    let is_top1_ci = alt_cmps.iter().any(|alt| top1_cmp.eq_ignore_ascii_case(alt));
    let edit_dist = alt_cmps.iter().map(|alt| levenshtein_chars(alt, top1_cmp)).min().unwrap_or(0);
    (hit_rank, hit_rank == Some(1), is_top1_ci, hit_rank.is_some_and(|r| r <= 5), hit_rank.is_some_and(|r| r <= top_k), edit_dist)
}

fn print_group_table(title: &str, col_name: &str, width: usize, groups: &[GroupSummary]) {
    println!("\n--- {title} ---");
    println!("{:<width$} {:>5} {:>9} {:>8} {:>8} {:>7}", col_name, "N", "Top-1", "Hit@5", "CharAcc", "KSPC");
    for g in groups {
        println!("{:<width$} {:>5} {:>8.2}% {:>7.2}% {:>7.2}% {:>7.2}", g.name, g.cases, g.top1_rate * 100.0, g.top5_rate * 100.0, g.char_accuracy * 100.0, g.kspc);
    }
}

fn print_human(r: &SentenceBenchReport, show_errors: usize) {
    println!("=== tiger-mixed-ime Sentence-Level Benchmark ===");
    println!("Corpus       : {} (evaluated {}/{}, skipped OOV: {})", r.corpus, r.evaluated, r.total_loaded, r.skipped_oov);
    let packs_label = if r.enabled_packs.is_empty() { "none".to_string() } else { r.enabled_packs.join(",") };
    println!(
        "Config       : scheme={}, code_mode={}, packs=[{}], fivegram={}, neural={}, beam={}, freeze={}, learning=OFF (NOLEARN)",
        r.scheme, r.code_mode, packs_label, if r.has_fivegram { "ON" } else { "OFF" },
        if r.has_neural { "ON" } else { "OFF" }, r.beam_width, r.freeze_horizon_keys,
    );

    println!("\n--- Overall Sentence Metrics ---");
    println!("Top-1 Exact  : {}/{} ({:.2}%)  [Wilson 95% CI: {:.2}% .. {:.2}%]", r.top1_hits, r.evaluated, r.top1_rate * 100.0, r.top1_wilson95_low * 100.0, r.top1_wilson95_high * 100.0);
    println!("Top-1 (no-case): {:.2}%", r.top1_case_insensitive_rate * 100.0);
    println!("Top-5 (Hit@5): {}/{} ({:.2}%)", r.top5_hits, r.evaluated, r.top5_rate * 100.0);
    if r.topk_k != 5 {
        println!("Top-{} (Hit@{}): {}/{} ({:.2}%)", r.topk_k, r.topk_k, r.topk_hits, r.evaluated, r.topk_rate * 100.0);
    }
    println!("Char Acc/CER : {:.2}% accuracy (CER {:.2}%, edit_dist={}/{})", r.char_accuracy * 100.0, r.cer * 100.0, r.total_edit_distance, r.total_chars);
    println!("Avg Code Len : {:.3} keys/char ({} keys / {} chars)", r.kspc, r.total_keystrokes, r.total_chars);
    println!("Key Latency  : p50={:.1} µs | p95={:.1} µs | p99={:.1} µs", r.key_p50_us, r.key_p95_us, r.key_p99_us);
    println!("Sent Latency : p50={:.2} ms | p95={:.2} ms | p99={:.2} ms", r.sentence_p50_ms, r.sentence_p95_ms, r.sentence_p99_ms);

    if r.by_category.len() > 1 { print_group_table("Breakdown by Category", "Category", 20, &r.by_category); }
    print_group_table("Breakdown by Sentence Length", "Length", 14, &r.by_length);

    if let Some(ref wf) = r.waterfall {
        println!("\n--- Pipeline Waterfall Attribution ---");
        if wf.freeze_active_cases > 0 {
            println!("Freeze Active: {}/{} ({:.2}%)", wf.freeze_active_cases, wf.evaluated, wf.freeze_active_pct);
        }
        if r.has_neural {
            println!(
                "Neural Stage2: escalated {}/{} ({:.2}%) | rescues={} | regressions={} | net={:+}",
                wf.neural_escalated_cases, wf.evaluated, wf.neural_escalated_pct, wf.neural_rescues, wf.neural_regressions, wf.neural_net_gain
            );
        }
        println!("{:<24} {:>6} {:>12} {:>10}", "Stage", "Count", "% of Errors", "Corpus pp");
        for b in wf.buckets.iter().filter(|b| b.count > 0) {
            println!("{:<24} {:>6} {:>11.2}% {:>9.2}pp", b.stage, b.count, b.share_of_errors_pct, b.error_rate_pp);
        }
        println!("{:<24} {:>6} {:>11.2}% {:>9.2}pp", "Total Errors", wf.total_errors, if wf.total_errors > 0 { 100.0 } else { 0.0 }, (wf.total_errors as f64) * 100.0 / (wf.evaluated.max(1) as f64));
    }

    if show_errors > 0 && !r.errors.is_empty() {
        println!("\n--- Error Analysis (showing {}/{}) ---", r.errors.len().min(show_errors), r.errors.len());
        for e in r.errors.iter().take(show_errors) {
            let rk = e.hit_rank.map_or_else(|| "miss".to_string(), |k| format!("#{k}"));
            if let Some(ref st) = e.stage {
                let s1 = e.stage1_rank.map_or_else(|| "miss".to_string(), |k| format!("#{k}"));
                let deficit_str = e.score_deficit.map(|d| format!(", Δ={d:.2}")).unwrap_or_default();
                println!("  [{}] (rank: {rk}) [stage={st}, s1={s1}{deficit_str}] exp={} | got={} | keys={}", e.category, e.expected, e.actual_top1, e.keystrokes);
            } else {
                println!("  [{}] (rank: {rk}) exp={} | got={} | keys={}", e.category, e.expected, e.actual_top1, e.keystrokes);
            }
        }
    }
}

fn main() {
    let args = Args::parse().unwrap_or_else(|e| { eprintln!("error: {e}\n"); print_usage(); std::process::exit(2); });

    if args.no_neural {
        env::set_var("TIGER_NEURAL_BIN", "/nonexistent");
    } else if let Some(ref nn_path) = args.neural_path {
        if !nn_path.is_file() { eprintln!("error: --neural file not found: {}", nn_path.display()); std::process::exit(1); }
        env::set_var("TIGER_NEURAL_BIN", nn_path);
    }

    let mut engine = Engine::load_from_dir(&args.data_dir).unwrap_or_else(|e| {
        eprintln!("failed to load engine from {}: {e}", args.data_dir.display());
        std::process::exit(1);
    });
    if !engine.has_scheme(args.scheme) {
        eprintln!(
            "error: scheme '{}' dictionary not found in {} (run `python3 tools/build_mohu_zrm_dict.py` to generate data/mohu_zrm.dict.yaml)",
            args.scheme.as_str(),
            args.data_dir.display()
        );
        std::process::exit(1);
    }
    engine.override_neural_params(args.neural_alpha, args.neural_eos_w, args.neural_gate);
    engine.override_neural_fusion_params(args.neural_lambda, args.neural_gamma, args.neural_bo_gate);
    if !args.packs.is_empty() { engine.set_enabled_packs(&args.packs); }
    let enabled_packs = engine.enabled_packs();

    let mut cases = match load_corpus(&args.corpus_path, args.only_category.as_deref()) {
        Ok(c) if !c.is_empty() => c,
        Ok(_) => { eprintln!("corpus {} yielded 0 sentences", args.corpus_path.display()); std::process::exit(1); }
        Err(e) => { eprintln!("{e}"); std::process::exit(1); }
    };

    let total_loaded = cases.len();
    if let Some(limit) = args.limit.filter(|&l| l < cases.len()) {
        Rng64::new(args.seed).shuffle(&mut cases);
        cases.truncate(limit);
    }

    let mut cfg = DecodeConfig {
        enable_user_learning: false,
        enable_fast_phrases: false,
        input_scheme: args.scheme,
        page_size: args.top_k.max(8), enabled_packs: enabled_packs.clone(), ..DecodeConfig::default()
    };
    if let Some(bw) = args.beam_width { cfg.beam_width = bw; }
    if let Some(fh) = args.freeze_horizon { cfg.freeze_horizon_keys = fh; }

    let (has_fivegram, has_neural) = (engine.has_fivegram(), engine.has_neural());
    let mut nbest_writer: Option<BufWriter<File>> = args.dump_nbest.as_ref().map(|path| {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent).unwrap_or_else(|e| { eprintln!("failed creating parent directory for {}: {e}", path.display()); std::process::exit(1); });
        }
        File::create(path).map(BufWriter::new).unwrap_or_else(|e| { eprintln!("failed creating --dump-nbest {}: {e}", path.display()); std::process::exit(1); })
    });

    let (mut evaluated, mut skipped_oov, mut top1_hits, mut top1_ci_case, mut top5_hits, mut topk_hits) = (0, 0, 0, 0, 0, 0);
    let (mut total_chars, mut total_edit_distance, mut total_keystrokes) = (0usize, 0usize, 0usize);
    let (mut key_latencies_ns, mut sent_latencies_ns) = (Vec::new(), Vec::new());
    let (mut by_cat, mut by_len) = (BTreeMap::<String, GroupAccum>::new(), BTreeMap::<String, GroupAccum>::new());
    let mut errors: Vec<ErrorCase> = Vec::new();
    let (mut freeze_active_cases, mut neural_escalated_cases, mut neural_rescues, mut neural_regressions) = (0, 0, 0, 0);
    let mut stage_counts: BTreeMap<WaterfallStage, usize> = BTreeMap::new();

    for case in &cases {
        let norm_alts: Vec<String> = case.alternatives.iter().map(|alt| normalize_target_sentence(alt)).filter(|alt| !alt.is_empty()).collect();
        let Some(keystrokes) = norm_alts.first().and_then(|target| encode_sentence(&engine, target, args.code_mode, args.scheme)) else {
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
        let prefix = if initial_hist.is_empty() {
            snap.committed_history.as_str()
        } else {
            snap.committed_history.strip_prefix(initial_hist.as_str()).unwrap_or("").trim_start()
        };
        let full_cand_text = |c_text: &str| if prefix.is_empty() { c_text.to_string() } else { format!("{prefix}{c_text}") };
        let full_cands = filter_full_candidates(&snap.candidates, snap.active_key_count);
        let eval_pool_full: Vec<String> = full_cands.iter().take(args.top_k.max(5)).map(|c| full_cand_text(&c.text)).collect();
        let top1_raw = eval_pool_full.first().cloned().unwrap_or_else(|| prefix.to_string());
        let top1_cmp = strip_spaces(&top1_raw);

        let (hit_rank, is_top1, is_top1_ci, is_top5, is_topk, edit_dist) =
            evaluate_against_alternatives_pool(&alt_cmps, prefix, &eval_pool_full, &top1_cmp, args.top_k);

        if let Some(writer) = nbest_writer.as_mut() {
            let telem = engine.session_step_telemetry(&session);
            let nbest_cands = build_nbest_candidates(
                &full_cands, &telem.candidate_orthogonal_scores, &telem.candidate_gate_meta, prefix, args.top_k,
            );
            let nbest_hit_rank = nbest_cands.iter().position(|cand| alt_cmps.contains(&strip_spaces(&cand.text))).map(|idx| idx + 1);
            let rec = NbestRecord {
                schema: "tiger_nbest_v1", index: eval_idx, category: &case.category, expected: &norm_alts,
                keystrokes: &keystrokes, scheme: args.scheme.as_str(), code_mode: args.code_mode.as_str(),
                has_fivegram, has_neural, beam_width: cfg.beam_width, freeze_horizon_keys: cfg.freeze_horizon_keys,
                top_k: args.top_k, left_context: initial_hist.as_str(), committed_prefix: prefix,
                hit_rank: nbest_hit_rank,
                bo_boost_mult: telem.stage2_bo_boost_mult,
                top0_isolated_2char_w: telem.stage2_top0_isolated_2char_w,
                candidates: nbest_cands,
            };
            if let Err(e) = writeln!(writer, "{}", serde_json::to_string(&rec).unwrap()) {
                eprintln!("failed writing --dump-nbest line: {e}");
                std::process::exit(1);
            }
        }

        let (char_len, key_len) = (alt_cmps[0].chars().count(), keystrokes.chars().count());
        if args.waterfall {
            let (neural_escalated, stage1_top1_opt, _, frozen_len) = session.last_step_telemetry();
            freeze_active_cases += usize::from(frozen_len > 0);
            neural_escalated_cases += usize::from(neural_escalated);
            if let Some(s1_text) = stage1_top1_opt {
                let s1_hit = alt_cmps.contains(&strip_spaces(&full_cand_text(s1_text)));
                neural_rescues += usize::from(!s1_hit && is_top1);
                neural_regressions += usize::from(s1_hit && !is_top1);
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
                let diag = engine.diagnose_waterfall(&keystrokes, &wf_alts, &cfg, Some(&session));
                *stage_counts.entry(diag.stage).or_insert(0) += 1;
                (Some(diag.stage.as_str().to_string()), diag.stage1_rank, diag.score_deficit)
            } else {
                (None, None, None)
            };
            errors.push(ErrorCase {
                category: case.category.clone(), expected: norm_alts.join("|"), actual_top1: top1_raw,
                hit_rank, keystrokes, stage, stage1_rank, score_deficit,
            });
        }
        top1_ci_case += usize::from(is_top1_ci);
        top5_hits += usize::from(is_top5);
        topk_hits += usize::from(is_topk);
        total_chars += char_len;
        total_edit_distance += edit_dist;
        total_keystrokes += key_len;

        for entry in [by_cat.entry(case.category.clone()).or_default(), by_len.entry(length_bucket(char_len).to_string()).or_default()] {
            entry.cases += 1;
            entry.top1 += usize::from(is_top1);
            entry.top1_ci_case += usize::from(is_top1_ci);
            entry.top5 += usize::from(is_top5);
            entry.total_chars += char_len;
            entry.edit_dist += edit_dist;
            entry.total_keys += key_len;
        }
    }

    if let Some(mut writer) = nbest_writer {
        writer.flush().unwrap_or_else(|e| { eprintln!("failed flushing --dump-nbest output: {e}"); std::process::exit(1); });
    }

    key_latencies_ns.sort_unstable();
    sent_latencies_ns.sort_unstable();
    let (n, c) = (evaluated.max(1) as f64, total_chars.max(1) as f64);
    let cer = total_edit_distance as f64 / c;
    let (ci_lo, ci_hi) = wilson_95_ci(top1_hits, evaluated);
    let timestamp_unix = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());

    let report = SentenceBenchReport {
        timestamp_unix, tag: args.tag.clone(), corpus: args.corpus_path.display().to_string(),
        scheme: args.scheme.as_str().to_string(), code_mode: args.code_mode.as_str().to_string(), has_fivegram, has_neural,
        beam_width: cfg.beam_width, freeze_horizon_keys: cfg.freeze_horizon_keys, enabled_packs,
        total_loaded, evaluated, skipped_oov, top1_hits, top1_rate: top1_hits as f64 / n,
        top1_wilson95_low: ci_lo, top1_wilson95_high: ci_hi, top1_case_insensitive_rate: top1_ci_case as f64 / n,
        top5_hits, top5_rate: top5_hits as f64 / n, topk_k: args.top_k, topk_hits, topk_rate: topk_hits as f64 / n,
        total_chars, total_edit_distance, cer, char_accuracy: (1.0 - cer).max(0.0),
        total_keystrokes, kspc: total_keystrokes as f64 / c,
        key_p50_us: percentile_us(&key_latencies_ns, 0.50),
        key_p95_us: percentile_us(&key_latencies_ns, 0.95),
        key_p99_us: percentile_us(&key_latencies_ns, 0.99),
        sentence_p50_ms: percentile_us(&sent_latencies_ns, 0.50) / 1000.0,
        sentence_p95_ms: percentile_us(&sent_latencies_ns, 0.95) / 1000.0,
        sentence_p99_ms: percentile_us(&sent_latencies_ns, 0.99) / 1000.0,
        by_category: by_cat.into_iter().map(|(k, v)| v.finalize(k)).collect(),
        by_length: by_len.into_iter().map(|(k, v)| v.finalize(k)).collect(),
        waterfall: args.waterfall.then(|| {
            build_waterfall_summary(skipped_oov, evaluated, top1_hits, freeze_active_cases, neural_escalated_cases, neural_rescues, neural_regressions, &stage_counts)
        }),
        errors,
    };

    if let Some(rec_path) = &args.record_path {
        if let Some(parent) = rec_path.parent() { let _ = fs::create_dir_all(parent); }
        let line = serde_json::to_string(&report).unwrap();
        match OpenOptions::new().create(true).append(true).open(rec_path) {
            Ok(mut f) => if let Err(e) = writeln!(f, "{line}") { eprintln!("warning: failed appending to {}: {e}", rec_path.display()); },
            Err(e) => eprintln!("warning: failed opening {}: {e}", rec_path.display()),
        }
    }

    if args.json_output { println!("{}", serde_json::to_string_pretty(&report).unwrap()); }
    else { print_human(&report, args.show_errors); }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tiger_types::SpanDebug;

    #[test]
    fn test_pipe_alternatives_parsing_and_evaluation() {
        let alts = parse_pipe_alternatives(" |配置 Nginx 做反向代理 | 配置 nginx 做反向代理| ");
        assert_eq!(alts, vec!["配置 Nginx 做反向代理", "配置 nginx 做反向代理"]);
        let alt_cmps: Vec<String> = alts.iter().map(|a| strip_spaces(a)).collect();

        let cands_alt2 = vec!["配置 nginx 做反向代理".to_string()];
        let (rank, is_top1, is_top1_ci, is_top5, _, dist) = evaluate_against_alternatives_pool(&alt_cmps, "", &cands_alt2, &strip_spaces(&cands_alt2[0]), 5);
        assert_eq!((rank, is_top1, is_top1_ci, is_top5, dist), (Some(1), true, true, true, 0));

        let cands_rank3 = vec!["配置 NGINX 做反向代理".into(), "配置其他代理".into(), "配置 nginx 做反向代理".into()];
        let (rank2, is_top1_2, is_top1_ci_2, is_top5_2, _, dist2) = evaluate_against_alternatives_pool(&alt_cmps, "", &cands_rank3, &strip_spaces(&cands_rank3[0]), 5);
        assert_eq!((rank2, is_top1_2, is_top1_ci_2, is_top5_2, dist2), (Some(3), false, true, true, 4));

        let (_, _, _, _, _, min_d) = evaluate_against_alternatives_pool(&["制订".into(), "制定".into()], "", &["制定了".into()], "制定了", 5);
        assert_eq!(min_d, 1);
    }

    #[test]
    fn test_cli_flags_and_nbest_decomposition() {
        let a_default = Args::parse_from(Vec::<String>::new()).unwrap();
        assert_eq!((a_default.top_k, a_default.beam_width, a_default.freeze_horizon), (5, None, None));
        let a_two_code = Args::parse_from(["--code-mode", "2code"].map(str::to_string)).unwrap();
        assert_eq!(a_two_code.code_mode, CodeMode::TwoCode);

        let parse = |xs: &[&str]| Args::parse_from(xs.iter().map(|s| s.to_string())).unwrap();
        let a_dump = parse(&["--dump-nbest", "/tmp/out.jsonl", "--beam-width", "128", "--freeze-horizon", "999"]);
        assert_eq!((a_dump.top_k, a_dump.beam_width, a_dump.freeze_horizon), (16, Some(128), Some(999)));

        let a_ov = parse(&[
            "--dump-nbest", "/tmp/out.jsonl", "--top-k", "8", "--neural", "/tmp/model.tgrnn",
            "--neural-alpha", "0.42", "--neural-eos-w", "0.12", "--neural-gate", "2.5",
            "--neural-lambda", "0.28", "--neural-gamma", "0.08", "--neural-bo-gate", "1.6",
        ]);
        assert_eq!((a_ov.top_k, a_ov.neural_path, a_ov.no_neural), (8, Some(PathBuf::from("/tmp/model.tgrnn")), false));
        assert_eq!((a_ov.neural_alpha, a_ov.neural_eos_w, a_ov.neural_gate, a_ov.neural_lambda, a_ov.neural_gamma, a_ov.neural_bo_gate), (Some(0.42), Some(0.12), Some(2.5), Some(0.28), Some(0.08), Some(1.6)));

        let a_nn = parse(&["--no-neural"]);
        assert!(a_nn.no_neural && a_nn.neural_path.is_none());

        let mk_span = |raw: &str, surf: &str, kind: SpanKind, lm: f64, tot: f64| SpanDebug {
            raw_code: raw.into(), surface: surf.into(), kind, dict_rank: 1, is_frozen: false,
            lm_score: lm, tier_delta: 0.0, rank_penalty: 0.0, cs_delta: 0.0, user_delta: 0.0, annotation: None, total_span_score: tot,
        };
        let s0 = mk_span("ko", "测", SpanKind::Primary2, -6.4, -4.8);
        let raw_cands = vec![
            CandidateView { text: "测试".into(), score: -8.35, confidence: 0.8, comment: None, spans: vec![s0.clone(), mk_span("sp", "试", SpanKind::IncompleteTail, -5.2, -3.6)], consumed_keys: 4 },
            CandidateView { text: "测".into(), score: -9.35, confidence: 0.0, comment: Some("前段上屏".into()), spans: vec![s0], consumed_keys: 2 },
        ];
        let filtered = filter_full_candidates(&raw_cands, 4);
        assert_eq!(filtered.len(), 1);

        let nbest = build_nbest_candidates(
            &filtered,
            &[(-10.1, 0.25)],
            &[CandidateGateMeta { last_matched_word_w: 1.35, min_fg_order: Some(3) }],
            "已",
            16,
        );
        assert_eq!((nbest.len(), nbest[0].rank, nbest[0].text.as_str(), nbest[0].cand_suffix.as_str()), (1, 1, "已测试", "测试"));
        assert!((nbest[0].pure_lm1_score - (-10.1)).abs() < 1e-12 && (nbest[0].user_score - 0.25).abs() < 1e-12);
        assert!(((nbest[0].pure_lm1_score + nbest[0].s_chan_and_seg + nbest[0].user_score) - nbest[0].total_score).abs() < 1e-12);
        assert!(nbest[0].has_incomplete_tail && nbest[0].span_kinds == vec![SpanKind::Primary2, SpanKind::IncompleteTail]);
        assert!(((nbest[0].lm_score + nbest[0].channel_score) - nbest[0].total_score).abs() < 1e-12);
        assert!((nbest[0].last_matched_word_w - 1.35).abs() < 1e-12 && nbest[0].min_fg_order == Some(3));
        let rec = NbestRecord {
            schema: "tiger_nbest_v1", index: 0, category: "test", expected: &["已测试".to_string()],
            keystrokes: "kosp", scheme: "tiger", code_mode: "standard", has_fivegram: true, has_neural: false,
            beam_width: 64, freeze_horizon_keys: 24, top_k: 16, left_context: "", committed_prefix: "已",
            hit_rank: Some(1), bo_boost_mult: 0.5, top0_isolated_2char_w: Some(0.95), candidates: nbest,
        };
        let rec_json = serde_json::to_string(&rec).unwrap();
        assert!(rec_json.contains("\"bo_boost_mult\":0.5") && rec_json.contains("\"top0_isolated_2char_w\":0.95"));
        assert!(rec_json.contains("\"last_matched_word_w\":1.35") && rec_json.contains("\"min_fg_order\":3"));
    }

    #[test]
    fn test_waterfall_flag_and_bucket_sum_invariant() {
        assert!(!Args::parse_from(Vec::<String>::new()).unwrap().waterfall);
        assert!(Args::parse_from(vec!["--waterfall".to_string()]).unwrap().waterfall);

        let counts = BTreeMap::from([
            (WaterfallStage::DictOrGateMiss, 2), (WaterfallStage::FreezeLockMiss, 1),
            (WaterfallStage::HomocodeSymmetryTie, 3), (WaterfallStage::ModelRankMiss, 4),
        ]);
        let wf = build_waterfall_summary(1, 100, 90, 12, 25, 7, 2, &counts);
        assert_eq!((wf.total_errors, wf.buckets.len(), wf.neural_net_gain), (10, WaterfallStage::ALL.len(), 5));
        assert_eq!(wf.buckets.iter().map(|b| b.count).sum::<usize>(), wf.total_errors);
        assert!((wf.freeze_active_pct - 12.0).abs() < 1e-9 && (wf.neural_escalated_pct - 25.0).abs() < 1e-9);
        assert!((wf.buckets.iter().map(|b| b.share_of_errors_pct).sum::<f64>() - 100.0).abs() < 1e-9);
    }

    #[test]
    fn test_respect_left_ctx_and_fast_seq_cli_flags_and_chime_tsv_left_ctx_parse() {
        let a_def = Args::parse_from(Vec::<String>::new()).unwrap();
        assert!(!a_def.respect_left_ctx && !a_def.fast_seq && a_def.packs.is_empty());

        let a_flags = Args::parse_from(["--respect-left-ctx", "--fast-seq", "--pack", "developer", "--pack", "medical"].into_iter().map(str::to_string)).unwrap();
        assert!(a_flags.respect_left_ctx && a_flags.fast_seq && a_flags.packs == vec!["developer", "medical"]);

        let tmp_path = std::env::temp_dir().join("tiger_sentence_bench_left_ctx_test.tsv");
        fs::write(&tmp_path, "# comment line\ncontext_homophones\tpinyin\tchat\t依法保障公民的合法\tquanli\t权利\ngeneral\t今天天气真好\n").unwrap();
        let cases = load_corpus(&tmp_path, None).unwrap();
        let _ = fs::remove_file(&tmp_path);
        assert_eq!(cases.len(), 2);
        assert_eq!((cases[0].category.as_str(), cases[0].left_ctx.as_str(), &cases[0].alternatives), ("context_homophones", "依法保障公民的合法", &vec!["权利".to_string()]));
        assert_eq!((cases[1].category.as_str(), cases[1].left_ctx.as_str(), &cases[1].alternatives), ("general", "", &vec!["今天天气真好".to_string()]));
    }
}
