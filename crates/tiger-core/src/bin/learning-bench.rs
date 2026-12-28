#![forbid(unsafe_code)]

mod bench_common;

use std::collections::{BTreeMap, HashMap};
use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use bench_common::{
    char_to_action, encode_selective_aux, encode_sentence, filter_full_candidates, load_corpus,
    normalize_target_sentence, strip_spaces, wilson_95_ci, ArgCursor, CodeMode, Rng64,
    SentenceCase,
};
use serde::Serialize;
use tiger_core::{Engine, Session};
use tiger_store::MOHU_ZRM_CODE_PREFIX;
use tiger_types::{DecodeConfig, InputScheme, KeyAction, SessionSnapshot};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Persona {
    Select,
    Aux,
    /// Reserved for Wave 2 smart-amend integration (`AmendCorrection` -> `LearningWriteGate`).
    #[allow(dead_code)]
    Amend,
}

impl Persona {
    fn as_str(self) -> &'static str {
        match self {
            Self::Select => "select",
            Self::Aux => "aux",
            Self::Amend => "amend",
        }
    }

    fn parse(s: &str) -> Result<Self, String> {
        match s {
            "select" => Ok(Self::Select),
            "aux" => Ok(Self::Aux),
            "amend" => Err("persona 'amend' is reserved for Wave 2 smart-amend integration (use: select | aux)".to_string()),
            other => Err(format!("invalid --persona '{other}' (expected: select | aux | amend)")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TurnKind {
    Normal,
    EntityBurst,
    TrapLong,
    PrefFlip,
    NoiseUndo,
    NoiseKeep,
}

impl TurnKind {
    fn parse(s: &str) -> Result<Self, String> {
        match s {
            "normal" => Ok(Self::Normal),
            "entity_burst" => Ok(Self::EntityBurst),
            "trap_long" => Ok(Self::TrapLong),
            "pref_flip" => Ok(Self::PrefFlip),
            "noise_undo" => Ok(Self::NoiseUndo),
            "noise_keep" => Ok(Self::NoiseKeep),
            other => Err(format!("invalid turn_kind '{other}'")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SessionOp {
    Cont,
    Idle15s,
    Reset,
    ColdReopen,
}

impl SessionOp {
    fn parse(s: &str) -> Result<Self, String> {
        match s {
            "cont" => Ok(Self::Cont),
            "idle_15s" => Ok(Self::Idle15s),
            "reset" => Ok(Self::Reset),
            "cold_reopen" => Ok(Self::ColdReopen),
            other => Err(format!("invalid session_op '{other}'")),
        }
    }
}

#[derive(Debug, Clone)]
struct StreamTurn {
    #[allow(dead_code)]
    stream_id: String,
    turn_kind: TurnKind,
    session_op: SessionOp,
    target_text: String,
    entities: Vec<String>,
    #[allow(dead_code)]
    note: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum LearningWaterfallBucket {
    LearnHijackKnownWord,
    LearnHijackDraftPremature,
    LearnHijackPathAccum,
    LearnNotCaptured,
    LearnInsufficientStage1,
    NeuralOverrideLearn,
    StaticMissUnseen,
}

impl LearningWaterfallBucket {
    const ALL: [Self; 7] = [
        Self::LearnHijackKnownWord,
        Self::LearnHijackDraftPremature,
        Self::LearnHijackPathAccum,
        Self::LearnNotCaptured,
        Self::LearnInsufficientStage1,
        Self::NeuralOverrideLearn,
        Self::StaticMissUnseen,
    ];

    fn as_str(self) -> &'static str {
        match self {
            Self::LearnHijackKnownWord => "LearnHijack_KnownWord",
            Self::LearnHijackDraftPremature => "LearnHijack_DraftPremature",
            Self::LearnHijackPathAccum => "LearnHijack_PathAccum",
            Self::LearnNotCaptured => "LearnNotCaptured",
            Self::LearnInsufficientStage1 => "LearnInsufficient_Stage1",
            Self::NeuralOverrideLearn => "NeuralOverrideLearn",
            Self::StaticMissUnseen => "StaticMiss_Unseen",
        }
    }
}

#[derive(Debug, Clone)]
struct Args {
    data_dir: PathBuf,
    scheme: InputScheme,
    code_mode: CodeMode,
    beam_width: Option<usize>,
    neural_path: Option<PathBuf>,
    no_neural: bool,
    neural_alpha: Option<f32>,
    neural_eos_w: Option<f32>,
    neural_gate: Option<f32>,
    neural_lambda: Option<f32>,
    neural_gamma: Option<f32>,
    neural_bo_gate: Option<f32>,
    packs: Vec<String>,
    stream_path: PathBuf,
    holdout_paths: Vec<PathBuf>,
    persona: Persona,
    noise_keep_rate: f64,
    seed: u64,
    learning_waterfall: bool,
    check_prefix_reuse: bool,
    record_path: Option<PathBuf>,
    tag: Option<String>,
    json_output: bool,
}

impl Args {
    fn parse() -> Result<Self, String> {
        Self::parse_from(env::args().skip(1))
    }

    fn parse_from<I: IntoIterator<Item = String>>(iter: I) -> Result<Self, String> {
        let mut data_dir = PathBuf::from("data");
        let mut scheme = InputScheme::Tiger;
        let mut code_mode = CodeMode::TwoCode;
        let mut beam_width = None;
        let mut neural_path = None;
        let mut no_neural = false;
        let (mut neural_alpha, mut neural_eos_w, mut neural_gate) = (None, None, None);
        let (mut neural_lambda, mut neural_gamma, mut neural_bo_gate) = (None, None, None);
        let mut packs = Vec::new();
        let mut stream_path = PathBuf::from("benchmarks/learning/dev_stream.tsv");
        let mut holdout_paths = Vec::new();
        let mut persona = Persona::Aux;
        let mut noise_keep_rate = 0.0_f64;
        let mut seed = 20261204u64;
        let mut learning_waterfall = false;
        let mut check_prefix_reuse = false;
        let mut record_path = None;
        let mut tag = None;
        let mut json_output = false;

        let mut cur = ArgCursor::new(iter);
        while let Some(flag) = cur.next_flag() {
            match flag {
                "-h" | "--help" => {
                    print_usage();
                    std::process::exit(0);
                }
                "--data" => data_dir = cur.path("--data")?,
                "--scheme" => {
                    let v = cur.val("--scheme")?;
                    scheme = InputScheme::parse(v)
                        .ok_or_else(|| format!("invalid --scheme '{v}' (expected: tiger | mohu-zrm)"))?;
                }
                "--code-mode" => code_mode = CodeMode::parse(cur.val("--code-mode")?)?,
                "--beam-width" => beam_width = cur.pos_usize("--beam-width")?,
                "--neural" => {
                    neural_path = Some(cur.path("--neural")?);
                    no_neural = false;
                }
                "--no-neural" => {
                    no_neural = true;
                    neural_path = None;
                }
                "--neural-alpha" => neural_alpha = cur.finite_f32("--neural-alpha")?,
                "--neural-eos-w" => neural_eos_w = cur.finite_f32("--neural-eos-w")?,
                "--neural-gate" => neural_gate = cur.finite_f32("--neural-gate")?,
                "--neural-lambda" => neural_lambda = cur.finite_f32("--neural-lambda")?,
                "--neural-gamma" => neural_gamma = cur.finite_f32("--neural-gamma")?,
                "--neural-bo-gate" => neural_bo_gate = cur.finite_f32("--neural-bo-gate")?,
                "--pack" => {
                    let p = cur.val("--pack")?.trim();
                    if p.is_empty() {
                        return Err("--pack requires a non-empty pack id".to_string());
                    }
                    packs.push(p.to_string());
                }
                "--stream" => stream_path = cur.path("--stream")?,
                "--holdout" => holdout_paths.push(cur.path("--holdout")?),
                "--persona" => persona = Persona::parse(cur.val("--persona")?)?,
                "--noise-keep-rate" => {
                    let v: f64 = cur.parse_val("--noise-keep-rate")?;
                    if !(0.0..=1.0).contains(&v) || !v.is_finite() {
                        return Err("--noise-keep-rate must be in [0.0, 1.0]".to_string());
                    }
                    noise_keep_rate = v;
                }
                "--seed" => seed = cur.parse_val("--seed")?,
                "--learning-waterfall" => learning_waterfall = true,
                "--check-prefix-reuse" => check_prefix_reuse = true,
                "--record" => record_path = Some(cur.path("--record")?),
                "--tag" => tag = Some(cur.val("--tag")?.to_string()),
                "--json" => json_output = true,
                other => return Err(format!("unknown argument: {other}")),
            }
        }
        Ok(Self {
            data_dir,
            scheme,
            code_mode,
            beam_width,
            neural_path,
            no_neural,
            neural_alpha,
            neural_eos_w,
            neural_gate,
            neural_lambda,
            neural_gamma,
            neural_bo_gate,
            packs,
            stream_path,
            holdout_paths,
            persona,
            noise_keep_rate,
            seed,
            learning_waterfall,
            check_prefix_reuse,
            record_path,
            tag,
            json_output,
        })
    }
}

fn print_usage() {
    eprintln!(
        "learning-bench — Prequential Online User-Learning Benchmark for tiger-mixed-ime (MVP v0)\n\n\
USAGE:\n  cargo run --release --bin learning-bench -- [OPTIONS]\n\n\
OPTIONS:\n\
  --data <dir>             Data directory (default: ./data)\n\
  --scheme <scheme>        Input scheme: tiger | mohu-zrm (default: tiger)\n\
  --code-mode <mode>       Encoding mode: standard | 2code | full (default: 2code)\n\
  --pack <id>              Enable an extra dictionary pack (repeatable)\n\
  --beam-width <N>         Override decoder beam width\n\
  --neural <path>          Load a neural reranker binary\n\
  --no-neural              Disable neural reranker\n\
  --stream <path>          Streaming learning TSV (default: benchmarks/learning/dev_stream.tsv)\n\
  --holdout <path>         Post-learn paired holdout corpus (repeatable)\n\
  --persona <mode>         User simulation persona: select | aux (amend reserved for Wave 2)\n\
  --noise-keep-rate <f64>  Probability of un-reverted mis-click on normal turns in [0, 1]\n\
  --seed <S>               Deterministic PRNG seed (default: 20261204)\n\
  --learning-waterfall     Attribute Top-1 misses into the 7 learning-state waterfall buckets\n\
  --check-prefix-reuse     Assert incremental PrefixReuse vs cold decode parity on every turn\n\
  --record <path>          Append JSON summary line to a JSONL ledger\n\
  --tag <label>            Optional label stored in --record output\n\
  --json                   Print full report as JSON\n\
  -h, --help               Show this help message"
    );
}

fn load_stream(path: &Path) -> Result<Vec<StreamTurn>, String> {
    let raw = fs::read_to_string(path).map_err(|e| format!("failed reading stream {}: {e}", path.display()))?;
    let mut turns = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        if cols.len() < 4 {
            return Err(format!("{}:{}: expected >= 4 tab-separated columns", path.display(), idx + 1));
        }
        let stream_id = cols[0].trim().to_string();
        let turn_kind = TurnKind::parse(cols[1].trim())
            .map_err(|e| format!("{}:{}: {e}", path.display(), idx + 1))?;
        let session_op = SessionOp::parse(cols[2].trim())
            .map_err(|e| format!("{}:{}: {e}", path.display(), idx + 1))?;
        let target_text = normalize_target_sentence(cols[3].trim());
        if target_text.is_empty() {
            continue;
        }
        let tag_col = cols.get(4).map(|s| s.trim()).unwrap_or("");
        let entities: Vec<String> = tag_col
            .split('|')
            .filter_map(|t| t.trim().strip_prefix("E:"))
            .map(|e| e.trim().to_string())
            .filter(|e| !e.is_empty())
            .collect();
        let note = cols.get(5).map(|s| s.trim().to_string()).unwrap_or_default();
        turns.push(StreamTurn { stream_id, turn_kind, session_op, target_text, entities, note });
    }
    Ok(turns)
}

struct TempUserDir(PathBuf);

impl TempUserDir {
    fn new() -> Result<Self, String> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let path = env::temp_dir().join(format!("tiger_learning_bench_{}_{nanos}", std::process::id()));
        fs::create_dir_all(&path).map_err(|e| format!("failed creating temp dir {}: {e}", path.display()))?;
        Ok(Self(path))
    }
}

impl Drop for TempUserDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn type_sequence(session: &mut Session, engine: &Engine, keys: &str) -> SessionSnapshot {
    let mut snap = session.snapshot(engine);
    for ch in keys.chars() {
        snap = session.handle_key(engine, char_to_action(ch));
    }
    snap
}

fn check_prefix_reuse_parity(
    engine: &Engine,
    cfg: &DecodeConfig,
    left_ctx: &str,
    keys: &str,
    inc_snap: &SessionSnapshot,
) -> bool {
    let mut cold = Session::new(cfg.clone());
    if !left_ctx.is_empty() {
        cold.sync_context(left_ctx);
    }
    let cold_snap = cold.handle_sequence_fast(engine, keys);
    if inc_snap.candidates.len() != cold_snap.candidates.len() {
        return false;
    }
    inc_snap.candidates.iter().zip(&cold_snap.candidates).all(|(a, b)| {
        a.text == b.text && (a.score - b.score).abs() < 1e-9
    })
}

fn scheme_prefix(scheme: InputScheme, code: &str) -> String {
    match scheme {
        InputScheme::Tiger => code.to_string(),
        InputScheme::MohuZrm => format!("{MOHU_ZRM_CODE_PREFIX}{code}"),
    }
}

fn entity_has_store_record(engine: &Engine, scheme: InputScheme, entity: &str, half_life: u64) -> bool {
    let Some(code2) = encode_sentence(engine, entity, CodeMode::TwoCode, scheme) else {
        return false;
    };
    let key = scheme_prefix(scheme, &code2);
    engine
        .user_store()
        .lookup_personal_and_draft_entities_with_half_life_ticks(&key, half_life)
        .iter()
        .any(|e| e.surface == entity)
}

fn top1_has_active_draft(engine: &Engine, scheme: InputScheme, top1: &str) -> bool {
    if !engine.user_store().has_any_draft_phrases() {
        return false;
    }
    let chars: Vec<char> = top1.chars().collect();
    let n = chars.len();
    for wlen in 2..=n.min(6) {
        for start in 0..=(n - wlen) {
            let sub: String = chars[start..start + wlen].iter().collect();
            if let Some(code2) = encode_sentence(engine, &sub, CodeMode::TwoCode, scheme) {
                let key = scheme_prefix(scheme, &code2);
                if engine.user_store().has_active_draft_phrase(&key, &sub) {
                    return true;
                }
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn classify_learning_miss(
    engine: &Engine,
    scheme: InputScheme,
    enabled_packs: &[String],
    half_life: u64,
    nolearn_hit: bool,
    target: &str,
    top1: &str,
    reoccurring_entities: &[&str],
    stage1_top1_opt: Option<&str>,
    top1_user_score: f64,
    top1_positive_user_spans: usize,
) -> LearningWaterfallBucket {
    if nolearn_hit {
        if top1_has_active_draft(engine, scheme, top1) {
            return LearningWaterfallBucket::LearnHijackDraftPremature;
        }
        if top1_positive_user_spans >= 2 || top1_user_score > 1.5 {
            // Check whether top1 contains a differing known phrase vs path accumulation.
            let t_chars: Vec<char> = target.chars().collect();
            let g_chars: Vec<char> = top1.chars().collect();
            let mut diff_known = false;
            if t_chars.len() == g_chars.len() {
                let mut lo = 0;
                while lo < t_chars.len() && t_chars[lo] == g_chars[lo] {
                    lo += 1;
                }
                let mut hi = t_chars.len();
                while hi > lo && t_chars[hi - 1] == g_chars[hi - 1] {
                    hi -= 1;
                }
                if hi - lo >= 2 && hi - lo <= 6 {
                    let sub: String = g_chars[lo..hi].iter().collect();
                    diff_known = engine.is_known_phrase(&sub, enabled_packs, scheme);
                }
            }
            if diff_known && top1_positive_user_spans <= 2 {
                return LearningWaterfallBucket::LearnHijackKnownWord;
            }
            return LearningWaterfallBucket::LearnHijackPathAccum;
        }
        return LearningWaterfallBucket::LearnHijackKnownWord;
    }

    if !reoccurring_entities.is_empty() {
        let any_captured = reoccurring_entities
            .iter()
            .any(|ent| entity_has_store_record(engine, scheme, ent, half_life));
        if !any_captured {
            return LearningWaterfallBucket::LearnNotCaptured;
        }
        if let Some(s1) = stage1_top1_opt {
            if strip_spaces(s1) == strip_spaces(target) {
                return LearningWaterfallBucket::NeuralOverrideLearn;
            }
        }
        return LearningWaterfallBucket::LearnInsufficientStage1;
    }

    LearningWaterfallBucket::StaticMissUnseen
}

fn log_gamma(z: f64) -> f64 {
    // Lanczos approximation (g = 7, n = 9) accurate to ~15 digits for z > 0.
    const P: [f64; 9] = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    let x = z - 1.0;
    let mut a = P[0];
    for (i, &c) in P.iter().enumerate().skip(1) {
        a += c / (x + i as f64);
    }
    let t = x + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}

fn exact_mcnemar_two_sided_p(n10: usize, n01: usize) -> f64 {
    let m = n10 + n01;
    if m == 0 {
        return 1.0;
    }
    let k_min = n10.min(n01);
    let lg_m = log_gamma(m as f64 + 1.0);
    let log_half_m = -(m as f64) * std::f64::consts::LN_2;
    let mut tail = 0.0_f64;
    for k in 0..=k_min {
        let log_comb = lg_m - log_gamma(k as f64 + 1.0) - log_gamma((m - k) as f64 + 1.0);
        tail += (log_comb + log_half_m).exp();
    }
    (2.0 * tail).min(1.0)
}

fn clopper_pearson_upper_95(k: usize, n: usize) -> f64 {
    if n == 0 {
        return 0.0;
    }
    if k >= n {
        return 1.0;
    }
    let alpha = 0.05_f64;
    if k == 0 {
        return 1.0 - alpha.powf(1.0 / n as f64);
    }
    // Solve P(Binomial(n, p) <= k) == alpha for p in (k/n, 1) via bisection.
    let binom_cdf = |p: f64| -> f64 {
        let lg_n = log_gamma(n as f64 + 1.0);
        let lp = p.ln();
        let lq = (1.0 - p).ln();
        let mut sum = 0.0;
        for i in 0..=k {
            let lc = lg_n - log_gamma(i as f64 + 1.0) - log_gamma((n - i) as f64 + 1.0);
            sum += (lc + (i as f64) * lp + ((n - i) as f64) * lq).exp();
        }
        sum
    };
    let (mut lo, mut hi) = (k as f64 / n as f64, 1.0 - 1e-12);
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        if binom_cdf(mid) > alpha {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hi
}

fn bootstrap_ratio_ci_95(pairs: &[(usize, usize)], seed: u64) -> (f64, f64) {
    let n = pairs.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let mut rng = Rng64::new(seed ^ 0xA5A5_5A5A_1234_5678);
    let mut samples = Vec::with_capacity(1000);
    for _ in 0..1000 {
        let (mut num, mut den) = (0usize, 0usize);
        for _ in 0..n {
            let idx = (rng.next_u64() as usize) % n;
            num += pairs[idx].0;
            den += pairs[idx].1;
        }
        samples.push(if den > 0 { num as f64 / den as f64 } else { 0.0 });
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    (samples[25], samples[975])
}

#[derive(Debug, Default, Serialize)]
struct OccBucket {
    total: usize,
    nolearn_sent_top1: usize,
    learn_sent_top1: usize,
    nolearn_entity_hit: usize,
    learn_entity_hit: usize,
    nolearn_sent_rate: f64,
    learn_sent_rate: f64,
    nolearn_entity_rate: f64,
    learn_entity_rate: f64,
}

impl OccBucket {
    fn finalize(&mut self) {
        let d = self.total.max(1) as f64;
        self.nolearn_sent_rate = self.nolearn_sent_top1 as f64 / d;
        self.learn_sent_rate = self.learn_sent_top1 as f64 / d;
        self.nolearn_entity_rate = self.nolearn_entity_hit as f64 / d;
        self.learn_entity_rate = self.learn_entity_hit as f64 / d;
    }
}

#[derive(Debug, Serialize)]
struct ReoccurSummary {
    occ1: OccBucket,
    occ2: OccBucket,
    occ3_plus: OccBucket,
}

#[derive(Debug, Serialize)]
struct HoldoutPairedSummary {
    corpus: String,
    is_adversarial: bool,
    evaluated: usize,
    nolearn_top1_hits: usize,
    postlearn_top1_hits: usize,
    nolearn_top1_rate: f64,
    postlearn_top1_rate: f64,
    n11: usize,
    n10: usize,
    n01: usize,
    n00: usize,
    mcnemar_p: f64,
    clopper_pearson_n10_upper95: f64,
    regressions: Vec<RegressionCase>,
}

#[derive(Debug, Serialize)]
struct RegressionCase {
    category: String,
    expected: String,
    postlearn_top1: String,
    keystrokes: String,
    bucket: String,
}

#[derive(Debug, Serialize)]
struct LearningWaterfallEntry {
    bucket: String,
    count: usize,
}

#[derive(Debug, Serialize)]
struct LearningBenchReport {
    timestamp_unix: u64,
    tag: Option<String>,
    scheme: String,
    code_mode: String,
    persona: String,
    noise_keep_rate: f64,
    has_fivegram: bool,
    has_neural: bool,
    stream: String,
    stream_turns: usize,
    nolearn_stream_top1_rate: f64,
    learn_stream_top1_rate: f64,
    learn_stream_wilson95: (f64, f64),
    reoccur_top1: ReoccurSummary,
    total_kspc: f64,
    nolearn_overhead_kspc: f64,
    overhead_kspc: f64,
    overhead_kspc_ci95: (f64, f64),
    intervention_rate: f64,
    adversarial_hijacks: usize,
    prefix_reuse_parity_errs: usize,
    final_store_habits: usize,
    final_store_bigrams: usize,
    final_store_entities: usize,
    final_store_commit_tick: u64,
    holdout_paired: Vec<HoldoutPairedSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    learning_waterfall: Option<Vec<LearningWaterfallEntry>>,
}

fn simulate_turn_no_learn(
    engine: &Engine,
    cfg: &DecodeConfig,
    turns: &[StreamTurn],
    code_mode: CodeMode,
    scheme: InputScheme,
) -> (Vec<bool>, Vec<Vec<bool>>, Vec<(usize, usize)>) {
    let mut nl_cfg = cfg.clone();
    nl_cfg.enable_user_learning = false;
    let mut session = Session::new(nl_cfg.clone());
    let mut sent_hits = Vec::with_capacity(turns.len());
    let mut ent_hits = Vec::with_capacity(turns.len());
    let mut overhead_pairs = Vec::with_capacity(turns.len());

    for turn in turns {
        match turn.session_op {
            SessionOp::Cont => {}
            SessionOp::Idle15s | SessionOp::Reset | SessionOp::ColdReopen => {
                session = Session::new(nl_cfg.clone());
            }
        }
        let Some(keys) = encode_sentence(engine, &turn.target_text, code_mode, scheme) else {
            sent_hits.push(false);
            ent_hits.push(vec![false; turn.entities.len()]);
            overhead_pairs.push((0, turn.target_text.chars().count()));
            continue;
        };
        let snap = type_sequence(&mut session, engine, &keys);
        let full = filter_full_candidates(&snap.candidates, snap.active_key_count);
        let top1 = full.first().map(|c| strip_spaces(&c.text)).unwrap_or_default();
        let target_cmp = strip_spaces(&turn.target_text);
        let hit = top1 == target_cmp;
        sent_hits.push(hit);
        ent_hits.push(turn.entities.iter().map(|e| top1.contains(e.as_str())).collect());

        let n_chars = target_cmp.chars().count().max(1);
        let mut overhead = 0usize;
        if hit {
            session.handle_key(engine, KeyAction::Space);
        } else if let Some(pos) = full.iter().position(|c| strip_spaces(&c.text) == target_cmp) {
            let pages = pos / nl_cfg.page_size.max(1);
            overhead += pages + 1;
            for _ in 0..pages {
                session.handle_key(engine, KeyAction::PageNext);
            }
            session.handle_key(engine, KeyAction::SelectCandidate { index: (pos % nl_cfg.page_size.max(1)) + 1 });
        } else {
            session.handle_key(engine, KeyAction::Space);
            let bs = top1.chars().count();
            for _ in 0..bs {
                session.handle_key(engine, KeyAction::Backspace);
            }
            if let Some(aux_keys) = encode_selective_aux(engine, &turn.target_text, &top1, scheme) {
                overhead += bs + aux_keys.len();
                type_sequence(&mut session, engine, &aux_keys);
                session.handle_key(engine, KeyAction::Space);
            }
        }
        overhead_pairs.push((overhead, n_chars));
    }
    (sent_hits, ent_hits, overhead_pairs)
}

fn eval_holdout_once(
    engine: &Engine,
    cases: &[SentenceCase],
    cfg: &DecodeConfig,
    code_mode: CodeMode,
    scheme: InputScheme,
) -> Vec<(bool, String, String, Option<String>, f64, usize)> {
    let mut out = Vec::with_capacity(cases.len());
    for case in cases {
        let norm_alts: Vec<String> = case
            .alternatives
            .iter()
            .map(|a| normalize_target_sentence(a))
            .filter(|a| !a.is_empty())
            .collect();
        let Some(keys) = norm_alts.first().and_then(|t| encode_sentence(engine, t, code_mode, scheme)) else {
            out.push((false, String::new(), String::new(), None, 0.0, 0));
            continue;
        };
        let mut session = Session::new(cfg.clone());
        let snap = session.handle_sequence_fast(engine, &keys);
        let full = filter_full_candidates(&snap.candidates, snap.active_key_count);
        let top1_raw = full.first().map(|c| c.text.clone()).unwrap_or_default();
        let top1_cmp = strip_spaces(&top1_raw);
        let alt_cmps: Vec<String> = norm_alts.iter().map(|a| strip_spaces(a)).collect();
        let hit = alt_cmps.contains(&top1_cmp);
        let (_, s1_opt, _) = session.last_step_telemetry();
        let telem = engine.session_step_telemetry(&session);
        let top1_user = telem.candidate_orthogonal_scores.first().map_or(0.0, |&(_, u)| u);
        let pos_spans = full.first().map_or(0, |c| {
            c.spans.iter().filter(|sp| sp.user_delta > 1e-6).count()
        });
        out.push((hit, top1_raw, keys, s1_opt.map(str::to_string), top1_user, pos_spans));
    }
    out
}

fn print_human(r: &LearningBenchReport) {
    println!("=== tiger-mixed-ime Prequential Learning Benchmark (MVP v0) ===");
    println!(
        "Config       : scheme={}, code_mode={}, persona={}, noise_keep={:.1}%, fivegram={}, neural={}",
        r.scheme,
        r.code_mode,
        r.persona,
        r.noise_keep_rate * 100.0,
        if r.has_fivegram { "ON" } else { "OFF" },
        if r.has_neural { "ON" } else { "OFF" },
    );
    println!("Stream       : {} ({} turns)", r.stream, r.stream_turns);
    println!(
        "Stream Top-1 : NOLEARN {:.2}% -> LEARN {:.2}% [Wilson95: {:.2}% .. {:.2}%]",
        r.nolearn_stream_top1_rate * 100.0,
        r.learn_stream_top1_rate * 100.0,
        r.learn_stream_wilson95.0 * 100.0,
        r.learn_stream_wilson95.1 * 100.0,
    );
    println!(
        "Reoccur Top-1: occ1={:.1}%-> {:.1}% (ent {:.1}%->{:.1}%, n={}) | occ2={:.1}%->{:.1}% (ent {:.1}%->{:.1}%, n={}) | occ3+={:.1}%->{:.1}% (ent {:.1}%->{:.1}%, n={})",
        r.reoccur_top1.occ1.nolearn_sent_rate * 100.0, r.reoccur_top1.occ1.learn_sent_rate * 100.0,
        r.reoccur_top1.occ1.nolearn_entity_rate * 100.0, r.reoccur_top1.occ1.learn_entity_rate * 100.0, r.reoccur_top1.occ1.total,
        r.reoccur_top1.occ2.nolearn_sent_rate * 100.0, r.reoccur_top1.occ2.learn_sent_rate * 100.0,
        r.reoccur_top1.occ2.nolearn_entity_rate * 100.0, r.reoccur_top1.occ2.learn_entity_rate * 100.0, r.reoccur_top1.occ2.total,
        r.reoccur_top1.occ3_plus.nolearn_sent_rate * 100.0, r.reoccur_top1.occ3_plus.learn_sent_rate * 100.0,
        r.reoccur_top1.occ3_plus.nolearn_entity_rate * 100.0, r.reoccur_top1.occ3_plus.learn_entity_rate * 100.0, r.reoccur_top1.occ3_plus.total,
    );
    println!(
        "KSPC         : total={:.3} | overhead={:.3} (NOLEARN {:.3}) [Boot95: {:.3} .. {:.3}] | intervention={:.1}%",
        r.total_kspc,
        r.overhead_kspc,
        r.nolearn_overhead_kspc,
        r.overhead_kspc_ci95.0,
        r.overhead_kspc_ci95.1,
        r.intervention_rate * 100.0,
    );
    println!(
        "Safety Gates : adversarial_hijacks={} | prefix_reuse_parity_errs={} | store(habits={}, bigrams={}, entities={}, tick={})",
        r.adversarial_hijacks,
        r.prefix_reuse_parity_errs,
        r.final_store_habits,
        r.final_store_bigrams,
        r.final_store_entities,
        r.final_store_commit_tick,
    );

    if !r.holdout_paired.is_empty() {
        println!("\n--- Post-Learn Paired Holdout Audit ---");
        for h in &r.holdout_paired {
            println!(
                "  [{}] {}: NOLEARN {}/{} ({:.2}%) -> LEARN {}/{} ({:.2}%) | n10={} n01={} | McNemar p={:.4} | CP95_n10<={:.2}%",
                if h.is_adversarial { "ADV" } else { "HOLD" },
                h.corpus,
                h.nolearn_top1_hits, h.evaluated, h.nolearn_top1_rate * 100.0,
                h.postlearn_top1_hits, h.evaluated, h.postlearn_top1_rate * 100.0,
                h.n10, h.n01, h.mcnemar_p, h.clopper_pearson_n10_upper95 * 100.0,
            );
            for reg in h.regressions.iter().take(5) {
                println!(
                    "    REGRESS [{}] ({}) exp={} | got={} | keys={}",
                    reg.bucket, reg.category, reg.expected, reg.postlearn_top1, reg.keystrokes
                );
            }
        }
    }

    if let Some(ref wf) = r.learning_waterfall {
        println!("\n--- 7-Bucket Learning Waterfall ---");
        for e in wf {
            println!("  {:<28} {:>5}", e.bucket, e.count);
        }
    }
}

fn main() {
    let args = Args::parse().unwrap_or_else(|e| {
        eprintln!("error: {e}\n");
        print_usage();
        std::process::exit(2);
    });

    if args.no_neural {
        env::set_var("TIGER_NEURAL_BIN", "/nonexistent");
    } else if let Some(ref nn) = args.neural_path {
        if !nn.is_file() {
            eprintln!("error: --neural file not found: {}", nn.display());
            std::process::exit(1);
        }
        env::set_var("TIGER_NEURAL_BIN", nn);
    }

    let mut engine = Engine::load_from_dir(&args.data_dir).unwrap_or_else(|e| {
        eprintln!("failed loading engine from {}: {e}", args.data_dir.display());
        std::process::exit(1);
    });
    if !engine.has_scheme(args.scheme) {
        eprintln!("error: scheme '{}' not found in {}", args.scheme.as_str(), args.data_dir.display());
        std::process::exit(1);
    }
    engine.override_neural_params(args.neural_alpha, args.neural_eos_w, args.neural_gate);
    engine.override_neural_fusion_params(args.neural_lambda, args.neural_gamma, args.neural_bo_gate);
    if !args.packs.is_empty() {
        engine.set_enabled_packs(&args.packs);
    }
    let enabled_packs = engine.enabled_packs();

    let turns = load_stream(&args.stream_path).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(1);
    });
    if turns.is_empty() {
        eprintln!("error: stream {} yielded 0 turns", args.stream_path.display());
        std::process::exit(1);
    }

    let mut holdout_corpora: Vec<(PathBuf, Vec<SentenceCase>)> = Vec::new();
    for hp in &args.holdout_paths {
        let cases = load_corpus(hp, None).unwrap_or_else(|e| {
            eprintln!("error: {e}");
            std::process::exit(1);
        });
        holdout_corpora.push((hp.clone(), cases));
    }

    let mut cfg = DecodeConfig {
        enable_user_learning: true,
        enable_fast_phrases: false,
        input_scheme: args.scheme,
        page_size: 8,
        enabled_packs: enabled_packs.clone(),
        ..DecodeConfig::default()
    };
    if let Some(bw) = args.beam_width {
        cfg.beam_width = bw;
    }

    // 1. NOLEARN baselines (stream + holdouts) with clean in-memory store.
    engine.reopen_user_store(None).expect("open clean in-memory store");
    let (nl_stream_hits, nl_ent_hits, nl_overhead_pairs) =
        simulate_turn_no_learn(&engine, &cfg, &turns, args.code_mode, args.scheme);

    let mut nl_holdout_cfg = cfg.clone();
    nl_holdout_cfg.enable_user_learning = false;
    let nl_holdouts: Vec<Vec<(bool, String, String, Option<String>, f64, usize)>> = holdout_corpora
        .iter()
        .map(|(_, cases)| eval_holdout_once(&engine, cases, &nl_holdout_cfg, args.code_mode, args.scheme))
        .collect();

    // 2. Prequential LEARN pass with isolated on-disk SQLite store (tests real cold_reopen!).
    let tmp_dir = TempUserDir::new().expect("create temp user_dir");
    engine.reopen_user_store(Some(&tmp_dir.0)).expect("open temp sqlite store");

    let mut session = Session::new(cfg.clone());
    let mut rng = Rng64::new(args.seed);
    let mut entity_occ: HashMap<String, usize> = HashMap::new();
    let (mut occ1, mut occ2, mut occ3_plus) = (OccBucket::default(), OccBucket::default(), OccBucket::default());
    let mut wf_counts: BTreeMap<LearningWaterfallBucket, usize> = BTreeMap::new();
    let mut learn_stream_hits = 0usize;
    let mut total_actions = 0usize;
    let mut total_chars = 0usize;
    let mut overhead_pairs: Vec<(usize, usize)> = Vec::with_capacity(turns.len());
    let mut intervened_turns = 0usize;
    let mut prefix_reuse_parity_errs = 0usize;

    for (ti, turn) in turns.iter().enumerate() {
        match turn.session_op {
            SessionOp::Cont => {}
            SessionOp::Idle15s | SessionOp::Reset => {
                session = Session::new(cfg.clone());
            }
            SessionOp::ColdReopen => {
                engine.reopen_user_store(Some(&tmp_dir.0)).expect("cold_reopen sqlite");
                session = Session::new(cfg.clone());
            }
        }
        let left_ctx_before = session.snapshot(&engine).committed_history;
        let Some(keys) = encode_sentence(&engine, &turn.target_text, args.code_mode, args.scheme) else {
            continue;
        };

        // TEST phase (prequential, before training on this turn).
        let snap = type_sequence(&mut session, &engine, &keys);
        if args.check_prefix_reuse
            && !check_prefix_reuse_parity(&engine, &cfg, &left_ctx_before, &keys, &snap)
        {
            prefix_reuse_parity_errs += 1;
        }
        let full = filter_full_candidates(&snap.candidates, snap.active_key_count);
        let top1_raw = full.first().map(|c| c.text.clone()).unwrap_or_default();
        let top1_cmp = strip_spaces(&top1_raw);
        let target_cmp = strip_spaces(&turn.target_text);
        let is_top1 = top1_cmp == target_cmp;
        if is_top1 {
            learn_stream_hits += 1;
        }

        // Update entity occurrence buckets (`occ1`, `occ2`, `occ3+`).
        let mut reoccurring_entities: Vec<&str> = Vec::new();
        for (ei, ent) in turn.entities.iter().enumerate() {
            let occ = entity_occ.entry(ent.clone()).or_insert(0);
            *occ += 1;
            let cur_occ = *occ;
            if cur_occ >= 2 {
                reoccurring_entities.push(ent.as_str());
            }
            let bucket = match cur_occ {
                1 => &mut occ1,
                2 => &mut occ2,
                _ => &mut occ3_plus,
            };
            bucket.total += 1;
            if nl_stream_hits[ti] {
                bucket.nolearn_sent_top1 += 1;
            }
            if is_top1 {
                bucket.learn_sent_top1 += 1;
            }
            if nl_ent_hits[ti].get(ei).copied().unwrap_or(false) {
                bucket.nolearn_entity_hit += 1;
            }
            if top1_cmp.contains(ent.as_str()) {
                bucket.learn_entity_hit += 1;
            }
        }

        if args.learning_waterfall && !is_top1 {
            let (_, s1_opt, _) = session.last_step_telemetry();
            let telem = engine.session_step_telemetry(&session);
            let top1_user = telem.candidate_orthogonal_scores.first().map_or(0.0, |&(_, u)| u);
            let pos_spans = full.first().map_or(0, |c| {
                c.spans.iter().filter(|sp| sp.user_delta > 1e-6).count()
            });
            let b = classify_learning_miss(
                &engine,
                args.scheme,
                &enabled_packs,
                cfg.habit_half_life_ticks,
                nl_stream_hits[ti],
                &turn.target_text,
                &top1_raw,
                &reoccurring_entities,
                s1_opt,
                top1_user,
                pos_spans,
            );
            *wf_counts.entry(b).or_insert(0) += 1;
        }

        // TRAIN phase (simulated user gesture).
        let n_chars = target_cmp.chars().count().max(1);
        total_chars += n_chars;
        total_actions += keys.len();
        let mut turn_overhead = 0usize;
        let mut turn_intervened = false;

        let trigger_noise_keep = turn.turn_kind == TurnKind::NoiseKeep
            || (turn.turn_kind == TurnKind::Normal
                && args.noise_keep_rate > 0.0
                && rng.next_f64() < args.noise_keep_rate);

        if turn.turn_kind == TurnKind::NoiseUndo {
            if full.len() >= 2 {
                let wrong_len = full[1].text.chars().count();
                session.handle_key(&engine, KeyAction::SelectCandidate { index: 2 });
                for _ in 0..wrong_len {
                    session.handle_key(&engine, KeyAction::Backspace);
                }
                turn_overhead += 1 + wrong_len;
                total_actions += 1 + wrong_len;
                turn_intervened = true;
                // Re-type target cleanly after undo.
                type_sequence(&mut session, &engine, &keys);
                total_actions += keys.len();
                turn_overhead += keys.len();
            }
            session.handle_key(&engine, KeyAction::Space);
            total_actions += 1;
        } else if trigger_noise_keep && full.len() >= 2 {
            // Pick wrong #2 candidate without undoing!
            session.handle_key(&engine, KeyAction::SelectCandidate { index: 2 });
            total_actions += 1;
            turn_overhead += 1;
            turn_intervened = true;
        } else if is_top1 {
            session.handle_key(&engine, KeyAction::Space);
            total_actions += 1;
        } else {
            turn_intervened = true;
            let cand_pos = full
                .iter()
                .take(cfg.page_size * 2)
                .position(|c| strip_spaces(&c.text) == target_cmp);
            if let Some(pos) = cand_pos {
                let pages = pos / cfg.page_size.max(1);
                for _ in 0..pages {
                    session.handle_key(&engine, KeyAction::PageNext);
                }
                session.handle_key(&engine, KeyAction::SelectCandidate { index: (pos % cfg.page_size.max(1)) + 1 });
                turn_overhead += pages + 1;
                total_actions += pages + 1;
            } else if args.persona == Persona::Aux {
                // Commit wrong top1 -> Backspace -> selective aux retype (`PendingRetype` path)!
                session.handle_key(&engine, KeyAction::Space);
                let bs = top1_cmp.chars().count();
                for _ in 0..bs {
                    session.handle_key(&engine, KeyAction::Backspace);
                }
                turn_overhead += 1 + bs;
                total_actions += 1 + bs;
                if let Some(aux_keys) = encode_selective_aux(&engine, &turn.target_text, &top1_raw, args.scheme) {
                    let aux_snap = type_sequence(&mut session, &engine, &aux_keys);
                    let aux_full = filter_full_candidates(&aux_snap.candidates, aux_snap.active_key_count);
                    turn_overhead += aux_keys.len();
                    total_actions += aux_keys.len();
                    if let Some(apos) = aux_full.iter().take(cfg.page_size).position(|c| strip_spaces(&c.text) == target_cmp) {
                        if apos == 0 {
                            session.handle_key(&engine, KeyAction::Space);
                        } else {
                            session.handle_key(&engine, KeyAction::SelectCandidate { index: apos + 1 });
                            turn_overhead += 1;
                        }
                    } else {
                        session.handle_key(&engine, KeyAction::Space);
                    }
                    total_actions += 1;
                }
            } else {
                // Persona::Select cannot rescue outside Top-2*page_size; commit Space.
                session.handle_key(&engine, KeyAction::Space);
                total_actions += 1;
            }
        }
        if turn_intervened {
            intervened_turns += 1;
        }
        overhead_pairs.push((turn_overhead, n_chars));
    }

    occ1.finalize();
    occ2.finalize();
    occ3_plus.finalize();

    // 3. Post-learn paired holdout audit with the dirty UserStore.
    let mut holdout_paired = Vec::with_capacity(holdout_corpora.len());
    let mut adversarial_hijacks = 0usize;
    for ((hp, cases), nl_res) in holdout_corpora.iter().zip(&nl_holdouts) {
        let post_res = eval_holdout_once(&engine, cases, &cfg, args.code_mode, args.scheme);
        let is_adv = hp
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|n| n.contains("adversarial"))
            || cases.iter().all(|c| c.category.starts_with("adversarial") || c.category.starts_with("trap"));
        let (mut eval_n, mut nl_hits, mut pl_hits) = (0usize, 0usize, 0usize);
        let (mut n11, mut n10, mut n01, mut n00) = (0usize, 0usize, 0usize, 0usize);
        let mut regressions = Vec::new();

        for (case, (nl_hit, _, _, _, _, _)) in cases.iter().zip(nl_res) {
            let idx = eval_n;
            let (pl_hit, ref pl_top1, ref keys, ref s1_opt, top1_user, pos_spans) = post_res[idx];
            if keys.is_empty() {
                eval_n += 1;
                continue;
            }
            eval_n += 1;
            if *nl_hit {
                nl_hits += 1;
            }
            if pl_hit {
                pl_hits += 1;
            }
            match (*nl_hit, pl_hit) {
                (true, true) => n11 += 1,
                (true, false) => {
                    n10 += 1;
                    let target = case.alternatives.first().map(String::as_str).unwrap_or("");
                    let b = classify_learning_miss(
                        &engine,
                        args.scheme,
                        &enabled_packs,
                        cfg.habit_half_life_ticks,
                        true,
                        target,
                        pl_top1,
                        &[],
                        s1_opt.as_deref(),
                        top1_user,
                        pos_spans,
                    );
                    if args.learning_waterfall {
                        *wf_counts.entry(b).or_insert(0) += 1;
                    }
                    regressions.push(RegressionCase {
                        category: case.category.clone(),
                        expected: case.alternatives.join("|"),
                        postlearn_top1: pl_top1.clone(),
                        keystrokes: keys.clone(),
                        bucket: b.as_str().to_string(),
                    });
                }
                (false, true) => n01 += 1,
                (false, false) => n00 += 1,
            }
        }
        let evaluated = n11 + n10 + n01 + n00;
        if is_adv {
            adversarial_hijacks += n10;
        }
        let d = evaluated.max(1) as f64;
        holdout_paired.push(HoldoutPairedSummary {
            corpus: hp.display().to_string(),
            is_adversarial: is_adv,
            evaluated,
            nolearn_top1_hits: nl_hits,
            postlearn_top1_hits: pl_hits,
            nolearn_top1_rate: nl_hits as f64 / d,
            postlearn_top1_rate: pl_hits as f64 / d,
            n11,
            n10,
            n01,
            n00,
            mcnemar_p: exact_mcnemar_two_sided_p(n10, n01),
            clopper_pearson_n10_upper95: clopper_pearson_upper_95(n10, evaluated),
            regressions,
        });
    }

    let n_turns = turns.len().max(1);
    let nl_stream_rate = nl_stream_hits.iter().filter(|&&h| h).count() as f64 / n_turns as f64;
    let learn_stream_rate = learn_stream_hits as f64 / n_turns as f64;
    let nl_oh_num: usize = nl_overhead_pairs.iter().map(|p| p.0).sum();
    let nl_oh_den: usize = nl_overhead_pairs.iter().map(|p| p.1).sum();
    let oh_num: usize = overhead_pairs.iter().map(|p| p.0).sum();
    let oh_den: usize = overhead_pairs.iter().map(|p| p.1).sum();
    let summary = engine.user_store_summary();
    let timestamp_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());

    let report = LearningBenchReport {
        timestamp_unix,
        tag: args.tag.clone(),
        scheme: args.scheme.as_str().to_string(),
        code_mode: args.code_mode.as_str().to_string(),
        persona: args.persona.as_str().to_string(),
        noise_keep_rate: args.noise_keep_rate,
        has_fivegram: engine.has_fivegram(),
        has_neural: engine.has_neural(),
        stream: args.stream_path.display().to_string(),
        stream_turns: turns.len(),
        nolearn_stream_top1_rate: nl_stream_rate,
        learn_stream_top1_rate: learn_stream_rate,
        learn_stream_wilson95: wilson_95_ci(learn_stream_hits, turns.len()),
        reoccur_top1: ReoccurSummary { occ1, occ2, occ3_plus },
        total_kspc: total_actions as f64 / total_chars.max(1) as f64,
        nolearn_overhead_kspc: nl_oh_num as f64 / nl_oh_den.max(1) as f64,
        overhead_kspc: oh_num as f64 / oh_den.max(1) as f64,
        overhead_kspc_ci95: bootstrap_ratio_ci_95(&overhead_pairs, args.seed),
        intervention_rate: intervened_turns as f64 / n_turns as f64,
        adversarial_hijacks,
        prefix_reuse_parity_errs,
        final_store_habits: summary.habit_count,
        final_store_bigrams: summary.bigram_count,
        final_store_entities: summary.personal_entity_count,
        final_store_commit_tick: summary.commit_tick,
        holdout_paired,
        learning_waterfall: args.learning_waterfall.then(|| {
            LearningWaterfallBucket::ALL
                .iter()
                .map(|&b| LearningWaterfallEntry {
                    bucket: b.as_str().to_string(),
                    count: wf_counts.get(&b).copied().unwrap_or(0),
                })
                .collect()
        }),
    };

    if let Some(ref rec_path) = args.record_path {
        if let Some(parent) = rec_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            let _ = fs::create_dir_all(parent);
        }
        let line = serde_json::to_string(&report).unwrap();
        match OpenOptions::new().create(true).append(true).open(rec_path) {
            Ok(mut f) => {
                if let Err(e) = writeln!(f, "{line}") {
                    eprintln!("warning: failed appending to {}: {e}", rec_path.display());
                }
            }
            Err(e) => eprintln!("warning: failed opening {}: {e}", rec_path.display()),
        }
    }

    if args.json_output {
        println!("{}", serde_json::to_string_pretty(&report).unwrap());
    } else {
        print_human(&report);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_learning_bench_cli_and_stats() {
        let a = Args::parse_from([
            "--scheme", "mohu-zrm", "--code-mode", "2code", "--persona", "aux",
            "--noise-keep-rate", "0.02", "--learning-waterfall", "--check-prefix-reuse",
            "--holdout", "a.tsv", "--holdout", "b.tsv", "--tag", "p0-test",
        ].into_iter().map(str::to_string)).unwrap();
        assert_eq!(a.scheme, InputScheme::MohuZrm);
        assert_eq!(a.code_mode, CodeMode::TwoCode);
        assert_eq!(a.persona, Persona::Aux);
        assert_eq!(a.holdout_paths.len(), 2);
        assert!(a.learning_waterfall && a.check_prefix_reuse);

        // Reserved Wave 2 `amend` persona returns an explicit diagnostic error.
        let err = Args::parse_from(["--persona", "amend"].into_iter().map(str::to_string)).unwrap_err();
        assert!(err.contains("Wave 2"), "got {err}");

        // Exact McNemar & Clopper-Pearson sanity checks.
        assert!((exact_mcnemar_two_sided_p(0, 0) - 1.0).abs() < 1e-12);
        assert!((exact_mcnemar_two_sided_p(0, 10) - 2.0 * 0.5_f64.powi(10)).abs() < 1e-12);
        let cp0 = clopper_pearson_upper_95(0, 100);
        assert!((cp0 - (1.0 - 0.05_f64.powf(0.01))).abs() < 1e-9);
        assert!(clopper_pearson_upper_95(1, 100) > cp0 && clopper_pearson_upper_95(1, 100) < 0.06);
    }
}
