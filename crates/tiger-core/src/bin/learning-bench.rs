#![forbid(unsafe_code)]

mod bench_common;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use bench_common::{
    char_to_action, encode_selective_aux, encode_sentence, filter_full_candidates, load_corpus,
    normalize_target_sentence, strip_spaces, wilson_95_ci, ArgCursor, CodeMode, Rng64,
    SentenceCase,
};
use serde::Serialize;
use tiger_core::learning::is_symmetry_only_diff;
use tiger_core::{Engine, Session};
use tiger_store::MOHU_ZRM_CODE_PREFIX;
use tiger_types::{DecodeConfig, InputScheme, KeyAction, SessionSnapshot};

const MAX_SEARCH_PAGES: usize = 2;

static TEMP_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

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
    LearnHijackUnresolved,
    LearnNotCaptured,
    LearnInsufficientStage1,
    NeuralOverrideLearn,
    StaticMissUnseen,
}

impl LearningWaterfallBucket {
    const ALL: [Self; 8] = [
        Self::LearnHijackKnownWord,
        Self::LearnHijackDraftPremature,
        Self::LearnHijackPathAccum,
        Self::LearnHijackUnresolved,
        Self::LearnNotCaptured,
        Self::LearnInsufficientStage1,
        Self::NeuralOverrideLearn,
        Self::StaticMissUnseen,
    ];

    fn is_hijack(self) -> bool {
        matches!(
            self,
            Self::LearnHijackKnownWord
                | Self::LearnHijackDraftPremature
                | Self::LearnHijackPathAccum
                | Self::LearnHijackUnresolved
        )
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::LearnHijackKnownWord => "LearnHijack_KnownWord",
            Self::LearnHijackDraftPremature => "LearnHijack_DraftPremature",
            Self::LearnHijackPathAccum => "LearnHijack_PathAccum",
            Self::LearnHijackUnresolved => "LearnHijack_Unresolved",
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
  --holdout <path>         Post-learn paired holdout corpus (repeatable; must be disjoint from --stream)\n\
  --persona <mode>         User simulation persona: select | aux (amend reserved for Wave 2)\n\
  --noise-keep-rate <f64>  Probability of un-reverted mis-click on normal turns in [0, 1]\n\
  --seed <S>               Deterministic PRNG seed (default: 20261204)\n\
  --learning-waterfall     Attribute Top-1 misses into the 7 learning-state waterfall buckets\n\
  --check-prefix-reuse     Assert incremental PrefixReuse vs cold decode parity on every keystroke\n\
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

fn normalized_key(text: &str) -> String {
    strip_spaces(&normalize_target_sentence(text))
}

fn validate_holdout_disjointness(
    turns: &[StreamTurn],
    holdout_corpora: &[(PathBuf, Vec<SentenceCase>)],
    stream_path: &Path,
) -> Result<(), String> {
    let stream_norm: HashSet<String> = turns
        .iter()
        .map(|t| normalized_key(&t.target_text))
        .filter(|s| !s.is_empty())
        .collect();
    for (hp, cases) in holdout_corpora {
        for case in cases {
            for alt in &case.alternatives {
                let norm = normalized_key(alt);
                if !norm.is_empty() && stream_norm.contains(&norm) {
                    return Err(format!(
                        "holdout {} overlaps training stream {} on normalized sentence '{}'",
                        hp.display(),
                        stream_path.display(),
                        alt
                    ));
                }
            }
        }
    }
    Ok(())
}

struct TempUserDir(PathBuf);

impl TempUserDir {
    fn new(label: &str) -> Result<Self, String> {
        let seq = TEMP_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let path = env::temp_dir().join(format!(
            "tiger_learning_bench_{label}_{}_{nanos}_{seq}",
            std::process::id()
        ));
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

#[derive(Debug, Clone, Serialize)]
struct NeuralFpDriftSample {
    prefix: String,
    rank: usize,
    text: String,
    inc_score: f64,
    cold_score: f64,
    abs_diff: f64,
    stage2_ran: bool,
}

#[derive(Debug, Default, Clone, Serialize)]
struct NeuralParitySummary {
    stage2_prefixes_checked: usize,
    stage2_prefixes_over_1e9: usize,
    stage2_max_abs_diff: f64,
    drift_samples: Vec<NeuralFpDriftSample>,
}

#[inline]
fn store_probe_stamp(engine: &Engine) -> ((u64, u64), u64) {
    (engine.user_store().scoring_revision(), engine.user_store().commit_tick())
}

fn check_prefix_reuse_parity(
    engine: &Engine,
    cfg: &DecodeConfig,
    left_ctx: &str,
    prefix_keys: &str,
    inc_session: &Session,
    inc_snap: &SessionSnapshot,
    neural_summary: &mut NeuralParitySummary,
    probe_mutation_errs: &mut usize,
) -> bool {
    const STRICT_TOL: f64 = 1e-9;
    const NEURAL_F32_HARD_TOL: f64 = 5e-4;

    let stamp_before = store_probe_stamp(engine);
    let mut cold = Session::new_readonly(cfg.clone());
    if !left_ctx.is_empty() {
        cold.seed_history_exact(left_ctx);
    }
    let cold_snap = cold.handle_sequence_fast(engine, prefix_keys);
    if store_probe_stamp(engine) != stamp_before {
        *probe_mutation_errs += 1;
    }

    let (inc_stage2, _, _) = inc_session.last_step_telemetry();
    let (cold_stage2, _, _) = cold.last_step_telemetry();
    if inc_stage2 != cold_stage2
        || inc_snap.active_key_count != cold_snap.active_key_count
        || inc_snap.total_pages != cold_snap.total_pages
        || inc_snap.candidates.len() != cold_snap.candidates.len()
    {
        if env::var_os("TIGER_DEBUG_PARITY").is_some() {
            eprintln!(
                "PARITY META MISMATCH prefix='{prefix_keys}' stage2=({inc_stage2},{cold_stage2}) ctx_len={} inc=({},{},{}) cold=({},{},{})",
                left_ctx.chars().count(),
                inc_snap.active_key_count, inc_snap.total_pages, inc_snap.candidates.len(),
                cold_snap.active_key_count, cold_snap.total_pages, cold_snap.candidates.len(),
            );
        }
        return false;
    }

    // R-B10: Always enforce strict 1e-9 on Stage-1 orthogonal scores (even when Stage-2 ran!),
    // exact candidate texts/ranks, and strict 1e-9 on final scores whenever Stage-2 did NOT run.
    let inc_ortho = inc_session.last_candidate_orthogonal_scores();
    let cold_ortho = cold.last_candidate_orthogonal_scores();
    if inc_ortho.len() != cold_ortho.len()
        || inc_ortho.iter().zip(cold_ortho).any(|((l1, u1), (l2, u2))| {
            (l1 - l2).abs() >= STRICT_TOL || (u1 - u2).abs() >= STRICT_TOL
        })
    {
        if env::var_os("TIGER_DEBUG_PARITY").is_some() {
            eprintln!(
                "PARITY STAGE1 ORTHO MISMATCH prefix='{prefix_keys}' lens=({},{})",
                inc_ortho.len(),
                cold_ortho.len()
            );
        }
        return false;
    }

    if inc_stage2 {
        neural_summary.stage2_prefixes_checked += 1;
    }
    let mut prefix_had_neural_fp_drift = false;
    let mut ok = true;
    for (i, (a, b)) in inc_snap.candidates.iter().zip(&cold_snap.candidates).enumerate() {
        let diff = (a.score - b.score).abs();
        if a.text != b.text {
            ok = false;
            if env::var_os("TIGER_DEBUG_PARITY").is_some() {
                eprintln!(
                    "PARITY TEXT MISMATCH prefix='{prefix_keys}' rank={} stage2={inc_stage2} inc=({}, {:.9}) cold=({}, {:.9})",
                    i + 1, a.text, a.score, b.text, b.score
                );
            }
            break;
        }
        if inc_stage2 {
            if diff > neural_summary.stage2_max_abs_diff {
                neural_summary.stage2_max_abs_diff = diff;
            }
            if diff >= STRICT_TOL {
                prefix_had_neural_fp_drift = true;
                if neural_summary.drift_samples.len() < 10 {
                    neural_summary.drift_samples.push(NeuralFpDriftSample {
                        prefix: prefix_keys.to_string(),
                        rank: i + 1,
                        text: a.text.clone(),
                        inc_score: a.score,
                        cold_score: b.score,
                        abs_diff: diff,
                        stage2_ran: true,
                    });
                }
            }
            if diff >= NEURAL_F32_HARD_TOL {
                ok = false;
                if env::var_os("TIGER_DEBUG_PARITY").is_some() {
                    eprintln!(
                        "PARITY NEURAL F32 EXCEEDED prefix='{prefix_keys}' rank={} inc=({}, {:.9}) cold=({}, {:.9}) diff={:.3e}",
                        i + 1, a.text, a.score, b.text, b.score, diff
                    );
                }
                break;
            }
        } else if diff >= STRICT_TOL {
            ok = false;
            if env::var_os("TIGER_DEBUG_PARITY").is_some() {
                eprintln!(
                    "PARITY STRICT 1e-9 MISMATCH prefix='{prefix_keys}' rank={} inc=({}, {:.9}) cold=({}, {:.9}) diff={:.3e}",
                    i + 1, a.text, a.score, b.text, b.score, diff
                );
            }
            break;
        }
    }
    if prefix_had_neural_fp_drift {
        neural_summary.stage2_prefixes_over_1e9 += 1;
    }
    ok
}

#[allow(clippy::too_many_arguments)]
fn type_sequence_with_parity(
    session: &mut Session,
    engine: &Engine,
    cfg: &DecodeConfig,
    left_ctx: &str,
    keys: &str,
    check_prefix_reuse: bool,
    neural_summary: &mut NeuralParitySummary,
    probe_mutation_errs: &mut usize,
) -> (SessionSnapshot, usize) {
    let mut snap = session.snapshot(engine);
    let mut parity_errs = 0usize;
    for (byte_idx, ch) in keys.char_indices() {
        snap = session.handle_key(engine, char_to_action(ch));
        if check_prefix_reuse {
            let prefix = &keys[..byte_idx + ch.len_utf8()];
            if !check_prefix_reuse_parity(
                engine,
                cfg,
                left_ctx,
                prefix,
                session,
                &snap,
                neural_summary,
                probe_mutation_errs,
            ) {
                parity_errs += 1;
            }
        }
    }
    (snap, parity_errs)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PageSearchOutcome {
    Found { pages_flipped: usize, display_index: usize },
    NotFound { pages_flipped: usize },
}

/// Navigate real candidate pages via `KeyAction::PageNext` (up to `max_pages` pages total),
/// retaining the true 1-based visible display index on the active page so `SelectCandidate`
/// never confuses filtered full-candidate indices with display indices.
fn search_target_across_pages(
    session: &mut Session,
    engine: &Engine,
    initial_snap: SessionSnapshot,
    target_cmp: &str,
    max_pages: usize,
) -> PageSearchOutcome {
    let mut cur_snap = initial_snap;
    let mut pages_flipped = 0usize;
    let max_pages = max_pages.max(1);
    loop {
        if let Some((disp_idx, _)) = cur_snap.candidates.iter().enumerate().find(|(_, c)| {
            (cur_snap.active_key_count == 0 || c.consumed_keys == cur_snap.active_key_count)
                && strip_spaces(&c.text) == target_cmp
        }) {
            return PageSearchOutcome::Found {
                pages_flipped,
                display_index: disp_idx + 1,
            };
        }
        if pages_flipped + 1 >= max_pages || cur_snap.page_index + 1 >= cur_snap.total_pages {
            return PageSearchOutcome::NotFound { pages_flipped };
        }
        cur_snap = session.handle_key(engine, KeyAction::PageNext);
        pages_flipped += 1;
    }
}

/// Return the 1-based visible display index and text of the first non-#1 full candidate on page 0
/// that is NOT the normalized target itself (R-M8: noise must never reinforce the correct target).
fn first_non_top1_full_visible(snap: &SessionSnapshot, target_cmp: &str) -> Option<(usize, String)> {
    snap.candidates
        .iter()
        .enumerate()
        .skip(1)
        .find(|(_, c)| {
            (snap.active_key_count == 0 || c.consumed_keys == snap.active_key_count)
                && strip_spaces(&c.text) != target_cmp
        })
        .map(|(disp_idx, c)| (disp_idx + 1, c.text.clone()))
}

fn verify_committed_matches(snap: &SessionSnapshot, expected_cmp: &str) -> bool {
    snap.committed
        .as_deref()
        .map(strip_spaces)
        .as_deref()
        == Some(expected_cmp)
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

fn aligned_diff_window(target_cmp: &str, top1_cmp: &str) -> (usize, usize) {
    let t_chars: Vec<char> = target_cmp.chars().collect();
    let g_chars: Vec<char> = top1_cmp.chars().collect();
    let mut lo = 0usize;
    while lo < t_chars.len() && lo < g_chars.len() && t_chars[lo] == g_chars[lo] {
        lo += 1;
    }
    let mut t_hi = t_chars.len();
    let mut g_hi = g_chars.len();
    while t_hi > lo && g_hi > lo && t_chars[t_hi - 1] == g_chars[g_hi - 1] {
        t_hi -= 1;
        g_hi -= 1;
    }
    (lo, g_hi)
}

fn top1_has_active_draft_overlapping(
    engine: &Engine,
    scheme: InputScheme,
    top1_cmp: &str,
    diff_lo: usize,
    diff_hi: usize,
) -> bool {
    if !engine.user_store().has_any_draft_phrases() || diff_lo >= diff_hi {
        return false;
    }
    let chars: Vec<char> = top1_cmp.chars().collect();
    let n = chars.len();
    for wlen in 2..=n.min(6) {
        for start in 0..=(n - wlen) {
            let end = start + wlen;
            if end <= diff_lo || start >= diff_hi {
                continue;
            }
            let sub: String = chars[start..end].iter().collect();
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

/// Run a strictly read-only matched-context NOLEARN counterfactual decode at `left_ctx` (R-M7/R-M9).
fn eval_matched_nolearn_hit(
    engine: &Engine,
    cfg: &DecodeConfig,
    left_ctx: &str,
    keys: &str,
    target_cmp: &str,
    probe_mutation_errs: &mut usize,
) -> bool {
    let stamp_before = store_probe_stamp(engine);
    let mut nl_cfg = cfg.clone();
    nl_cfg.enable_user_learning = false;
    let mut cold = Session::new_readonly(nl_cfg);
    if !left_ctx.is_empty() {
        cold.seed_history_exact(left_ctx);
    }
    let snap = cold.handle_sequence_fast(engine, keys);
    if store_probe_stamp(engine) != stamp_before {
        *probe_mutation_errs += 1;
    }
    let full = filter_full_candidates(&snap.candidates, snap.active_key_count);
    full.first().is_some_and(|c| strip_spaces(&c.text) == target_cmp)
}

/// Run a strictly read-only draft-disabled counterfactual at `left_ctx` for causal draft attribution (R-M10).
fn eval_matched_draft_disabled_hit(
    engine: &Engine,
    cfg: &DecodeConfig,
    left_ctx: &str,
    keys: &str,
    target_cmp: &str,
    probe_mutation_errs: &mut usize,
) -> bool {
    let stamp_before = store_probe_stamp(engine);
    let mut cold = Session::new_readonly(cfg.clone());
    cold.set_suppress_drafts_for_audit(true);
    if !left_ctx.is_empty() {
        cold.seed_history_exact(left_ctx);
    }
    let snap = cold.handle_sequence_fast(engine, keys);
    if store_probe_stamp(engine) != stamp_before {
        *probe_mutation_errs += 1;
    }
    let full = filter_full_candidates(&snap.candidates, snap.active_key_count);
    full.first().is_some_and(|c| strip_spaces(&c.text) == target_cmp)
}

#[allow(clippy::too_many_arguments)]
fn classify_learning_miss(
    engine: &Engine,
    cfg: &DecodeConfig,
    scheme: InputScheme,
    enabled_packs: &[String],
    half_life: u64,
    matched_nolearn_hit: bool,
    left_ctx: &str,
    keys: &str,
    target: &str,
    top1: &str,
    reoccurring_entities: &[&str],
    stage1_top1_opt: Option<&str>,
    top1_user_score: f64,
    top1_positive_user_spans: usize,
    probe_mutation_errs: &mut usize,
) -> LearningWaterfallBucket {
    let target_cmp = strip_spaces(target);
    let top1_cmp = strip_spaces(top1);

    if matched_nolearn_hit {
        let (diff_lo, diff_hi) = aligned_diff_window(&target_cmp, &top1_cmp);
        // R-M10: Causal draft attribution — require a draft-disabled counterfactual to flip `#1`
        // back to the target before attributing `LearnHijackDraftPremature`.
        if top1_has_active_draft_overlapping(engine, scheme, &top1_cmp, diff_lo, diff_hi)
            && eval_matched_draft_disabled_hit(engine, cfg, left_ctx, keys, &target_cmp, probe_mutation_errs)
        {
            return LearningWaterfallBucket::LearnHijackDraftPremature;
        }
        let g_chars: Vec<char> = top1_cmp.chars().collect();
        let diff_known = if diff_hi > diff_lo && (diff_hi - diff_lo) >= 2 && (diff_hi - diff_lo) <= 6 {
            let sub: String = g_chars[diff_lo..diff_hi].iter().collect();
            engine.is_known_phrase(&sub, enabled_packs, scheme)
        } else {
            false
        };
        if top1_positive_user_spans >= 2 || top1_user_score > 1.5 {
            if diff_known && top1_positive_user_spans <= 2 {
                return LearningWaterfallBucket::LearnHijackKnownWord;
            }
            return LearningWaterfallBucket::LearnHijackPathAccum;
        }
        if top1_positive_user_spans > 0 || top1_user_score > 1e-9 {
            return LearningWaterfallBucket::LearnHijackKnownWord;
        }
        return LearningWaterfallBucket::LearnHijackUnresolved;
    }

    // Only inspect reoccurring entities that are ACTUALLY missing from `top1_cmp`.
    let missing_reoccurring: Vec<&str> = reoccurring_entities
        .iter()
        .copied()
        .filter(|ent| !top1_cmp.contains(*ent))
        .collect();
    if !missing_reoccurring.is_empty() {
        let all_missing_captured = missing_reoccurring
            .iter()
            .all(|ent| entity_has_store_record(engine, scheme, ent, half_life));
        if !all_missing_captured {
            return LearningWaterfallBucket::LearnNotCaptured;
        }
        if let Some(s1) = stage1_top1_opt {
            if strip_spaces(s1) == target_cmp {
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

fn clopper_pearson_upper_95(k: usize, n: usize) -> Option<f64> {
    if n == 0 {
        return None;
    }
    if k >= n {
        return Some(1.0);
    }
    let alpha = 0.05_f64;
    if k == 0 {
        return Some(1.0 - alpha.powf(1.0 / n as f64));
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
    Some(hi)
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

/// Paired turn-level bootstrap 95% CI for `(LEARN overhead KSPC) - (NOLEARN overhead KSPC)`.
fn bootstrap_paired_ratio_diff_ci_95(
    learn_pairs: &[Option<(usize, usize)>],
    nolearn_pairs: &[Option<(usize, usize)>],
    seed: u64,
) -> (f64, f64) {
    let paired: Vec<(usize, usize, usize)> = learn_pairs
        .iter()
        .zip(nolearn_pairs)
        .filter_map(|(l, nl)| match (*l, *nl) {
            (Some((lo, ld)), Some((nlo, _))) => Some((lo, nlo, ld)),
            _ => None,
        })
        .collect();
    let n = paired.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let mut rng = Rng64::new(seed ^ 0x5A5A_A5A5_8765_4321);
    let mut samples = Vec::with_capacity(1000);
    for _ in 0..1000 {
        let (mut l_num, mut nl_num, mut den) = (0usize, 0usize, 0usize);
        for _ in 0..n {
            let idx = (rng.next_u64() as usize) % n;
            l_num += paired[idx].0;
            nl_num += paired[idx].1;
            den += paired[idx].2;
        }
        let delta = if den > 0 {
            (l_num as f64 - nl_num as f64) / den as f64
        } else {
            0.0
        };
        samples.push(delta);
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
    skipped: usize,
    nolearn_top1_hits: usize,
    postlearn_top1_hits: usize,
    nolearn_top1_rate: f64,
    postlearn_top1_rate: f64,
    n11: usize,
    n10: usize,
    n01: usize,
    n00: usize,
    mcnemar_p: f64,
    clopper_pearson_n10_upper95: Option<f64>,
    regressions: Vec<RegressionCase>,
}

#[derive(Debug, Serialize)]
struct RegressionCase {
    category: String,
    expected: String,
    postlearn_top1: String,
    keystrokes: String,
    bucket: String,
    is_symmetry_tie: bool,
    top1_user_score: f64,
    top1_positive_user_spans: usize,
}

#[derive(Debug, Serialize)]
struct LearningWaterfallEntry {
    bucket: String,
    count: usize,
}

#[derive(Debug, Serialize)]
struct ResolvedNeuralParams {
    alpha: f32,
    lambda_s1: f32,
    char_gamma: f32,
    eos_w: f32,
    gate_tau: f32,
    backoff_gate_boost: f32,
}

#[derive(Debug, Serialize)]
struct LearningBenchReport {
    timestamp_unix: u64,
    tag: Option<String>,
    seed: u64,
    scheme: String,
    code_mode: String,
    beam_width: usize,
    enabled_packs: Vec<String>,
    persona: String,
    noise_keep_rate: f64,
    noise_keep_requested: usize,
    noise_keep_realized: usize,
    noise_undo_requested: usize,
    noise_undo_realized: usize,
    has_fivegram: bool,
    fivegram_model: Option<String>,
    has_neural: bool,
    neural_model: Option<String>,
    resolved_neural_params: Option<ResolvedNeuralParams>,
    stream: String,
    stream_turns: usize,
    stream_evaluated: usize,
    stream_skipped: usize,
    nolearn_stream_top1_rate: f64,
    learn_stream_top1_rate: f64,
    learn_stream_wilson95: (f64, f64),
    reoccur_top1: ReoccurSummary,
    total_kspc: f64,
    nolearn_overhead_kspc: f64,
    overhead_kspc: f64,
    overhead_kspc_ci95: (f64, f64),
    overhead_kspc_delta: f64,
    overhead_kspc_delta_ci95: (f64, f64),
    intervention_rate: f64,
    nolearn_failed_corrections: usize,
    learn_failed_corrections: usize,
    in_stream_trap_hijacks: usize,
    in_stream_unadjudicated_hijacks: usize,
    adversarial_hijacks: usize,
    general_holdout_n10: usize,
    general_holdout_unadjudicated_hijacks: usize,
    prefix_reuse_parity_errs: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    neural_stage2_parity: Option<NeuralParitySummary>,
    probe_mutation_errs: usize,
    commit_verify_errs: usize,
    final_store_habits: usize,
    final_store_bigrams: usize,
    final_store_entities: usize,
    final_store_commit_tick: u64,
    holdout_paired: Vec<HoldoutPairedSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    learning_waterfall: Option<Vec<LearningWaterfallEntry>>,
}

struct StreamPassResult {
    sent_hits: Vec<Option<bool>>,
    ent_hits: Vec<Vec<bool>>,
    overhead_pairs: Vec<Option<(usize, usize)>>,
    evaluated: usize,
    skipped: usize,
    total_actions: usize,
    total_chars: usize,
    intervened_turns: usize,
    failed_corrections: usize,
    prefix_reuse_parity_errs: usize,
    neural_stage2_parity: NeuralParitySummary,
    probe_mutation_errs: usize,
    commit_verify_errs: usize,
    wf_counts: BTreeMap<LearningWaterfallBucket, usize>,
    in_stream_trap_hijacks: usize,
    in_stream_unadjudicated_hijacks: usize,
    noise_keep_requested: usize,
    noise_keep_realized: usize,
    noise_undo_requested: usize,
    noise_undo_realized: usize,
}

/// Unified prequential action simulator shared identically between NOLEARN and LEARN passes:
/// - Same `persona`, same pre-generated `noise_keep_flags`, same real multi-page navigation
///   with original visible display indices and post-selection commit verification.
/// - `TurnKind::TrapLong` turns run as strictly read-only diagnostic probes (`set_readonly_store(true)`)
///   so a hijacked trap probe (or embedded Space) cannot overwrite the `UserStore` or advance `commit_tick`.
#[allow(clippy::too_many_arguments)]
fn simulate_stream_pass(
    engine: &mut Engine,
    cfg: &DecodeConfig,
    turns: &[StreamTurn],
    noise_keep_flags: &[bool],
    code_mode: CodeMode,
    scheme: InputScheme,
    persona: Persona,
    cold_reopen_dir: Option<&Path>,
    check_prefix_reuse: bool,
    collect_waterfall: bool,
    enabled_packs: &[String],
) -> StreamPassResult {
    let mut session = Session::new(cfg.clone());
    let mut sent_hits = Vec::with_capacity(turns.len());
    let mut ent_hits = Vec::with_capacity(turns.len());
    let mut overhead_pairs = Vec::with_capacity(turns.len());
    let mut evaluated = 0usize;
    let mut skipped = 0usize;
    let mut total_actions = 0usize;
    let mut total_chars = 0usize;
    let mut intervened_turns = 0usize;
    let mut failed_corrections = 0usize;
    let mut prefix_reuse_parity_errs = 0usize;
    let mut neural_stage2_parity = NeuralParitySummary::default();
    let mut probe_mutation_errs = 0usize;
    let mut commit_verify_errs = 0usize;
    let mut wf_counts: BTreeMap<LearningWaterfallBucket, usize> = BTreeMap::new();
    let mut in_stream_trap_hijacks = 0usize;
    let mut in_stream_unadjudicated_hijacks = 0usize;
    let mut noise_keep_requested = 0usize;
    let mut noise_keep_realized = 0usize;
    let mut noise_undo_requested = 0usize;
    let mut noise_undo_realized = 0usize;
    let mut entity_occ: HashMap<String, usize> = HashMap::new();

    for (ti, turn) in turns.iter().enumerate() {
        match turn.session_op {
            SessionOp::Cont => {}
            SessionOp::Idle15s | SessionOp::Reset => {
                session = Session::new(cfg.clone());
            }
            SessionOp::ColdReopen => {
                if let Some(dir) = cold_reopen_dir {
                    engine.reopen_user_store(Some(dir)).expect("cold_reopen sqlite");
                }
                session = Session::new(cfg.clone());
            }
        }

        let left_ctx_before = session.snapshot(engine).committed_history;
        let Some(keys) = encode_sentence(engine, &turn.target_text, code_mode, scheme) else {
            skipped += 1;
            sent_hits.push(None);
            ent_hits.push(vec![false; turn.entities.len()]);
            overhead_pairs.push(None);
            continue;
        };
        evaluated += 1;

        // TEST phase (prequential, before simulating the user's gesture on this turn).
        // R-M7: Guard read-only `TrapLong` probes against any store mutation (even on embedded spaces).
        let is_trap = turn.turn_kind == TurnKind::TrapLong;
        let trap_stamp_before = store_probe_stamp(engine);
        if is_trap {
            session.set_readonly_store(true);
        }
        let (snap, parity_errs) = type_sequence_with_parity(
            &mut session,
            engine,
            cfg,
            &left_ctx_before,
            &keys,
            check_prefix_reuse,
            &mut neural_stage2_parity,
            &mut probe_mutation_errs,
        );
        prefix_reuse_parity_errs += parity_errs;

        let full = filter_full_candidates(&snap.candidates, snap.active_key_count);
        let top1_raw = full.first().map(|c| c.text.clone()).unwrap_or_default();
        let top1_cmp = strip_spaces(&top1_raw);
        let target_cmp = strip_spaces(&turn.target_text);
        let is_top1 = top1_cmp == target_cmp;

        sent_hits.push(Some(is_top1));
        ent_hits.push(turn.entities.iter().map(|e| top1_cmp.contains(e.as_str())).collect());

        let mut reoccurring_entities: Vec<&str> = Vec::new();
        for ent in &turn.entities {
            let occ = entity_occ.entry(ent.clone()).or_insert(0);
            *occ += 1;
            if *occ >= 2 {
                reoccurring_entities.push(ent.as_str());
            }
        }

        // R-B11 + R-M9: Use the exact same matched-context counterfactual for trap attribution,
        // mandatory hijack gating (independent of `--learning-waterfall`), and waterfall tallies.
        if cfg.enable_user_learning && !is_top1 {
            let matched_nl_hit = eval_matched_nolearn_hit(
                engine,
                cfg,
                &left_ctx_before,
                &keys,
                &target_cmp,
                &mut probe_mutation_errs,
            );
            if is_trap && matched_nl_hit {
                in_stream_trap_hijacks += 1;
            }
            if matched_nl_hit || collect_waterfall {
                let (_, s1_opt, _) = session.last_step_telemetry();
                let telem = engine.session_step_telemetry(&session);
                let top1_user = telem.candidate_orthogonal_scores.first().map_or(0.0, |&(_, u)| u);
                let pos_spans = full.first().map_or(0, |c| {
                    c.spans.iter().filter(|sp| sp.user_delta > 1e-6).count()
                });
                let b = classify_learning_miss(
                    engine,
                    cfg,
                    scheme,
                    enabled_packs,
                    cfg.habit_half_life_ticks,
                    matched_nl_hit,
                    &left_ctx_before,
                    &keys,
                    &turn.target_text,
                    &top1_raw,
                    &reoccurring_entities,
                    s1_opt,
                    top1_user,
                    pos_spans,
                    &mut probe_mutation_errs,
                );
                if b.is_hijack() && !is_symmetry_only_diff(&target_cmp, &top1_cmp) {
                    in_stream_unadjudicated_hijacks += 1;
                }
                if collect_waterfall {
                    *wf_counts.entry(b).or_insert(0) += 1;
                }
            }
        }

        // TRAIN / GESTURE phase.
        let n_chars = target_cmp.chars().count().max(1);
        total_chars += n_chars;
        total_actions += keys.len();
        let mut turn_overhead = 0usize;
        let mut turn_intervened = false;
        let trigger_noise_keep = noise_keep_flags.get(ti).copied().unwrap_or(false);

        if is_trap {
            // Read-only diagnostic trap probe: measure real page/aux overhead without mutating UserStore,
            // then advance `committed_history` identically across NOLEARN and LEARN.
            if is_top1 {
                total_actions += 1;
            } else {
                turn_intervened = true;
                match search_target_across_pages(&mut session, engine, snap, &target_cmp, MAX_SEARCH_PAGES) {
                    PageSearchOutcome::Found { pages_flipped, .. } => {
                        turn_overhead += pages_flipped + 1;
                        total_actions += pages_flipped + 1;
                    }
                    PageSearchOutcome::NotFound { pages_flipped } => {
                        turn_overhead += pages_flipped;
                        total_actions += pages_flipped;
                        if persona == Persona::Aux {
                            let bs = top1_cmp.chars().count();
                            turn_overhead += 1 + bs;
                            total_actions += 1 + bs;
                            if let Some(aux_keys) = encode_selective_aux(engine, &turn.target_text, &top1_raw, scheme) {
                                let mut probe_sess = Session::new_readonly(cfg.clone());
                                if !left_ctx_before.is_empty() {
                                    probe_sess.seed_history_exact(&left_ctx_before);
                                }
                                let aux_snap = type_sequence(&mut probe_sess, engine, &aux_keys);
                                turn_overhead += aux_keys.len();
                                total_actions += aux_keys.len();
                                match search_target_across_pages(
                                    &mut probe_sess,
                                    engine,
                                    aux_snap,
                                    &target_cmp,
                                    MAX_SEARCH_PAGES,
                                ) {
                                    PageSearchOutcome::Found { pages_flipped: ap, display_index: ad } => {
                                        if ap == 0 && ad == 1 {
                                            total_actions += 1;
                                        } else {
                                            turn_overhead += ap + 1;
                                            total_actions += ap + 1;
                                        }
                                    }
                                    PageSearchOutcome::NotFound { pages_flipped: ap } => {
                                        turn_overhead += ap;
                                        total_actions += ap + 1;
                                        failed_corrections += 1;
                                    }
                                }
                            } else {
                                failed_corrections += 1;
                            }
                        } else {
                            total_actions += 1;
                            failed_corrections += 1;
                        }
                    }
                }
            }
            session.handle_key(engine, KeyAction::Escape);
            session.set_readonly_store(false);
            if store_probe_stamp(engine) != trap_stamp_before {
                probe_mutation_errs += 1;
            }
            let next_hist = format!("{left_ctx_before}{}", turn.target_text);
            session.seed_history_exact(&next_hist);
        } else if turn.turn_kind == TurnKind::NoiseUndo {
            noise_undo_requested += 1;
            if let Some((wrong_disp_idx, wrong_text)) = first_non_top1_full_visible(&snap, &target_cmp) {
                noise_undo_realized += 1;
                let wrong_cmp = strip_spaces(&wrong_text);
                let sel_snap = session.handle_key(engine, KeyAction::SelectCandidate { index: wrong_disp_idx });
                if !verify_committed_matches(&sel_snap, &wrong_cmp) {
                    commit_verify_errs += 1;
                }
                let wrong_len = sel_snap
                    .committed
                    .as_deref()
                    .map(|s| s.chars().count())
                    .unwrap_or_else(|| wrong_text.chars().count());
                for _ in 0..wrong_len {
                    session.handle_key(engine, KeyAction::Backspace);
                }
                turn_overhead += 1 + wrong_len;
                total_actions += 1 + wrong_len;
                turn_intervened = true;
                // Re-type target cleanly after undo and commit it accurately.
                let re_snap = type_sequence(&mut session, engine, &keys);
                total_actions += keys.len();
                turn_overhead += keys.len();
                match search_target_across_pages(&mut session, engine, re_snap, &target_cmp, MAX_SEARCH_PAGES) {
                    PageSearchOutcome::Found { pages_flipped: rp, display_index: rd } => {
                        if rp == 0 && rd == 1 {
                            let cs = session.handle_key(engine, KeyAction::Space);
                            if !verify_committed_matches(&cs, &target_cmp) {
                                commit_verify_errs += 1;
                            }
                            total_actions += 1;
                        } else {
                            let cs = session.handle_key(engine, KeyAction::SelectCandidate { index: rd });
                            if !verify_committed_matches(&cs, &target_cmp) {
                                commit_verify_errs += 1;
                            }
                            turn_overhead += rp + 1;
                            total_actions += rp + 1;
                        }
                    }
                    PageSearchOutcome::NotFound { pages_flipped: rp } => {
                        session.handle_key(engine, KeyAction::Space);
                        turn_overhead += rp;
                        total_actions += rp + 1;
                        failed_corrections += 1;
                    }
                }
            } else {
                session.handle_key(engine, KeyAction::Space);
                total_actions += 1;
            }
        } else if trigger_noise_keep {
            noise_keep_requested += 1;
            if let Some((wrong_disp_idx, wrong_text)) = first_non_top1_full_visible(&snap, &target_cmp) {
                noise_keep_realized += 1;
                let wrong_cmp = strip_spaces(&wrong_text);
                let sel_snap = session.handle_key(engine, KeyAction::SelectCandidate { index: wrong_disp_idx });
                if !verify_committed_matches(&sel_snap, &wrong_cmp) {
                    commit_verify_errs += 1;
                }
                total_actions += 1;
                turn_overhead += 1;
                turn_intervened = true;
            } else {
                session.handle_key(engine, KeyAction::Space);
                total_actions += 1;
            }
        } else if is_top1 {
            let cs = session.handle_key(engine, KeyAction::Space);
            if !verify_committed_matches(&cs, &target_cmp) {
                commit_verify_errs += 1;
            }
            total_actions += 1;
        } else {
            turn_intervened = true;
            match search_target_across_pages(&mut session, engine, snap, &target_cmp, MAX_SEARCH_PAGES) {
                PageSearchOutcome::Found { pages_flipped, display_index } => {
                    let cs = session.handle_key(engine, KeyAction::SelectCandidate { index: display_index });
                    if !verify_committed_matches(&cs, &target_cmp) {
                        commit_verify_errs += 1;
                    }
                    turn_overhead += pages_flipped + 1;
                    total_actions += pages_flipped + 1;
                }
                PageSearchOutcome::NotFound { pages_flipped } => {
                    turn_overhead += pages_flipped;
                    total_actions += pages_flipped;
                    if persona == Persona::Aux {
                        // Commit wrong top1 -> Backspace -> selective aux retype (`PendingRetype` path)!
                        let sp_snap = session.handle_key(engine, KeyAction::Space);
                        let bs = sp_snap
                            .committed
                            .as_deref()
                            .map(|s| s.chars().count())
                            .unwrap_or_else(|| top1_cmp.chars().count());
                        for _ in 0..bs {
                            session.handle_key(engine, KeyAction::Backspace);
                        }
                        turn_overhead += 1 + bs;
                        total_actions += 1 + bs;
                        if let Some(aux_keys) = encode_selective_aux(engine, &turn.target_text, &top1_raw, scheme) {
                            let aux_snap = type_sequence(&mut session, engine, &aux_keys);
                            turn_overhead += aux_keys.len();
                            total_actions += aux_keys.len();
                            match search_target_across_pages(
                                &mut session,
                                engine,
                                aux_snap,
                                &target_cmp,
                                MAX_SEARCH_PAGES,
                            ) {
                                PageSearchOutcome::Found { pages_flipped: ap, display_index: ad } => {
                                    if ap == 0 && ad == 1 {
                                        let cs = session.handle_key(engine, KeyAction::Space);
                                        if !verify_committed_matches(&cs, &target_cmp) {
                                            commit_verify_errs += 1;
                                        }
                                        total_actions += 1;
                                    } else {
                                        let cs = session.handle_key(engine, KeyAction::SelectCandidate { index: ad });
                                        if !verify_committed_matches(&cs, &target_cmp) {
                                            commit_verify_errs += 1;
                                        }
                                        turn_overhead += ap + 1;
                                        total_actions += ap + 1;
                                    }
                                }
                                PageSearchOutcome::NotFound { pages_flipped: ap } => {
                                    session.handle_key(engine, KeyAction::Space);
                                    turn_overhead += ap;
                                    total_actions += ap + 1;
                                    failed_corrections += 1;
                                }
                            }
                        } else {
                            failed_corrections += 1;
                        }
                    } else {
                        // Persona::Select cannot rescue outside Top-2*page_size; commit Space.
                        session.handle_key(engine, KeyAction::Space);
                        total_actions += 1;
                        failed_corrections += 1;
                    }
                }
            }
        }

        if turn_intervened {
            intervened_turns += 1;
        }
        overhead_pairs.push(Some((turn_overhead, n_chars)));
    }

    StreamPassResult {
        sent_hits,
        ent_hits,
        overhead_pairs,
        evaluated,
        skipped,
        total_actions,
        total_chars,
        intervened_turns,
        failed_corrections,
        prefix_reuse_parity_errs,
        neural_stage2_parity,
        probe_mutation_errs,
        commit_verify_errs,
        wf_counts,
        in_stream_trap_hijacks,
        in_stream_unadjudicated_hijacks,
        noise_keep_requested,
        noise_keep_realized,
        noise_undo_requested,
        noise_undo_realized,
    }
}

fn eval_holdout_once(
    engine: &Engine,
    cases: &[SentenceCase],
    cfg: &DecodeConfig,
    code_mode: CodeMode,
    scheme: InputScheme,
    probe_mutation_errs: &mut usize,
) -> Vec<(bool, String, String, Option<String>, f64, usize)> {
    let stamp_before = store_probe_stamp(engine);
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
        let mut session = Session::new_readonly(cfg.clone());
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
    if store_probe_stamp(engine) != stamp_before {
        *probe_mutation_errs += 1;
    }
    out
}

fn print_human(r: &LearningBenchReport) {
    println!("=== tiger-mixed-ime Prequential Learning Benchmark (MVP v0) ===");
    println!(
        "Config       : scheme={}, code_mode={}, beam={}, persona={}, noise_keep={:.1}% (realized={}/{}), noise_undo_realized={}/{}, seed={}, packs=[{}]",
        r.scheme,
        r.code_mode,
        r.beam_width,
        r.persona,
        r.noise_keep_rate * 100.0,
        r.noise_keep_realized,
        r.noise_keep_requested,
        r.noise_undo_realized,
        r.noise_undo_requested,
        r.seed,
        r.enabled_packs.join(","),
    );
    println!(
        "Models       : fivegram={}, neural={}",
        r.fivegram_model.as_deref().unwrap_or("OFF"),
        r.neural_model.as_deref().unwrap_or("OFF"),
    );
    if let Some(ref np) = r.resolved_neural_params {
        println!(
            "Neural Params: alpha={:.3}, lambda_s1={:.3}, char_gamma={:.3}, eos_w={:.3}, gate_tau={:.3}, bo_gate={:.3}",
            np.alpha, np.lambda_s1, np.char_gamma, np.eos_w, np.gate_tau, np.backoff_gate_boost,
        );
    }
    println!(
        "Stream       : {} ({} evaluated, {} skipped / {} total)",
        r.stream, r.stream_evaluated, r.stream_skipped, r.stream_turns
    );
    println!(
        "Stream Top-1 : NOLEARN {:.2}% -> LEARN {:.2}% [Wilson95: {:.2}% .. {:.2}%]",
        r.nolearn_stream_top1_rate * 100.0,
        r.learn_stream_top1_rate * 100.0,
        r.learn_stream_wilson95.0 * 100.0,
        r.learn_stream_wilson95.1 * 100.0,
    );
    println!(
        "Reoccur Top-1: occ1={:.1}%->{:.1}% (ent {:.1}%->{:.1}%, n={}) | occ2={:.1}%->{:.1}% (ent {:.1}%->{:.1}%, n={}) | occ3+={:.1}%->{:.1}% (ent {:.1}%->{:.1}%, n={})",
        r.reoccur_top1.occ1.nolearn_sent_rate * 100.0, r.reoccur_top1.occ1.learn_sent_rate * 100.0,
        r.reoccur_top1.occ1.nolearn_entity_rate * 100.0, r.reoccur_top1.occ1.learn_entity_rate * 100.0, r.reoccur_top1.occ1.total,
        r.reoccur_top1.occ2.nolearn_sent_rate * 100.0, r.reoccur_top1.occ2.learn_sent_rate * 100.0,
        r.reoccur_top1.occ2.nolearn_entity_rate * 100.0, r.reoccur_top1.occ2.learn_entity_rate * 100.0, r.reoccur_top1.occ2.total,
        r.reoccur_top1.occ3_plus.nolearn_sent_rate * 100.0, r.reoccur_top1.occ3_plus.learn_sent_rate * 100.0,
        r.reoccur_top1.occ3_plus.nolearn_entity_rate * 100.0, r.reoccur_top1.occ3_plus.learn_entity_rate * 100.0, r.reoccur_top1.occ3_plus.total,
    );
    println!(
        "KSPC         : total={:.3} | overhead={:.3} (NOLEARN {:.3}) | delta={:+.3} [PairedBoot95: {:+.3} .. {:+.3}] | intervention={:.1}% | failed_corr={}/{}",
        r.total_kspc,
        r.overhead_kspc,
        r.nolearn_overhead_kspc,
        r.overhead_kspc_delta,
        r.overhead_kspc_delta_ci95.0,
        r.overhead_kspc_delta_ci95.1,
        r.intervention_rate * 100.0,
        r.learn_failed_corrections,
        r.nolearn_failed_corrections,
    );
    println!(
        "Safety Gates : in_stream_trap_hijacks={} | in_stream_hijacks={} | adv_hijacks={} | holdout_n10={} (unadjudicated={}) | prefix_parity_errs={} | probe_mut_errs={} | commit_verify_errs={} | store(habits={}, bigrams={}, entities={}, tick={})",
        r.in_stream_trap_hijacks,
        r.in_stream_unadjudicated_hijacks,
        r.adversarial_hijacks,
        r.general_holdout_n10,
        r.general_holdout_unadjudicated_hijacks,
        r.prefix_reuse_parity_errs,
        r.probe_mutation_errs,
        r.commit_verify_errs,
        r.final_store_habits,
        r.final_store_bigrams,
        r.final_store_entities,
        r.final_store_commit_tick,
    );
    if let Some(ref np) = r.neural_stage2_parity {
        println!(
            "Stage2 Parity: checked={} | over_1e-9={} | max_abs_diff={:.3e}",
            np.stage2_prefixes_checked, np.stage2_prefixes_over_1e9, np.stage2_max_abs_diff
        );
    }

    if !r.holdout_paired.is_empty() {
        println!("\n--- Post-Learn Paired Holdout Audit ---");
        for h in &r.holdout_paired {
            let cp_str = match h.clopper_pearson_n10_upper95 {
                Some(v) => format!("{:.2}%", v * 100.0),
                None => "N/A".to_string(),
            };
            println!(
                "  [{}] {}: NOLEARN {}/{} ({:.2}%) -> LEARN {}/{} ({:.2}%) (skipped={}) | n10={} n01={} | McNemar p={:.4} | CP95_n10<={}",
                if h.is_adversarial { "ADV" } else { "HOLD" },
                h.corpus,
                h.nolearn_top1_hits, h.evaluated, h.nolearn_top1_rate * 100.0,
                h.postlearn_top1_hits, h.evaluated, h.postlearn_top1_rate * 100.0,
                h.skipped,
                h.n10, h.n01, h.mcnemar_p, cp_str,
            );
            for reg in h.regressions.iter().take(5) {
                println!(
                    "    REGRESS [{}]{} ({}) exp={} | got={} | user={:+.3} (pos_spans={}) | keys={}",
                    reg.bucket,
                    if reg.is_symmetry_tie { " [SYM_TIE]" } else { "" },
                    reg.category,
                    reg.expected,
                    reg.postlearn_top1,
                    reg.top1_user_score,
                    reg.top1_positive_user_spans,
                    reg.keystrokes
                );
            }
        }
    }

    if let Some(ref wf) = r.learning_waterfall {
        println!("\n--- Learning Waterfall ---");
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

    // M16: Allocate isolated temporary user directories BEFORE Engine::load_from_dir so the
    // real `data/user_habits.db` is never touched and NOLEARN/LEARN start from identical seeded DBs.
    let nl_user_dir = TempUserDir::new("nolearn").unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(1);
    });
    let learn_user_dir = TempUserDir::new("learn").unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(1);
    });

    let mut engine = Engine::load_from_dir_with_user_dir(&args.data_dir, Some(&nl_user_dir.0))
        .unwrap_or_else(|e| {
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

    // M13: Enforce strict normalized sentence disjointness between stream turns and every holdout corpus.
    if let Err(e) = validate_holdout_disjointness(&turns, &holdout_corpora, &args.stream_path) {
        eprintln!("error: {e}");
        std::process::exit(1);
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

    // M11: Pre-generate matched per-turn noise decisions shared identically by NOLEARN & LEARN.
    let mut rng = Rng64::new(args.seed);
    let noise_keep_flags: Vec<bool> = turns
        .iter()
        .map(|turn| {
            turn.turn_kind == TurnKind::NoiseKeep
                || (turn.turn_kind == TurnKind::Normal
                    && args.noise_keep_rate > 0.0
                    && rng.next_f64() < args.noise_keep_rate)
        })
        .collect();

    // 1. NOLEARN baselines (stream + holdouts) using freshly seeded isolated `nl_user_dir`.
    let mut probe_mutation_errs = 0usize;
    let mut nl_cfg = cfg.clone();
    nl_cfg.enable_user_learning = false;
    let nl_pass = simulate_stream_pass(
        &mut engine,
        &nl_cfg,
        &turns,
        &noise_keep_flags,
        args.code_mode,
        args.scheme,
        args.persona,
        None,
        false,
        false,
        &enabled_packs,
    );
    probe_mutation_errs += nl_pass.probe_mutation_errs;

    let nl_holdouts: Vec<Vec<(bool, String, String, Option<String>, f64, usize)>> = holdout_corpora
        .iter()
        .map(|(_, cases)| {
            eval_holdout_once(&engine, cases, &nl_cfg, args.code_mode, args.scheme, &mut probe_mutation_errs)
        })
        .collect();

    // 2. Prequential LEARN pass with identical freshly seeded on-disk SQLite store (`learn_user_dir`).
    engine
        .reopen_user_store(Some(&learn_user_dir.0))
        .expect("open temp sqlite store");
    let learn_pass = simulate_stream_pass(
        &mut engine,
        &cfg,
        &turns,
        &noise_keep_flags,
        args.code_mode,
        args.scheme,
        args.persona,
        Some(&learn_user_dir.0),
        args.check_prefix_reuse,
        args.learning_waterfall,
        &enabled_packs,
    );
    probe_mutation_errs += learn_pass.probe_mutation_errs;

    // Aggregate entity occurrence buckets (`occ1`, `occ2`, `occ3+`).
    let mut entity_occ: HashMap<String, usize> = HashMap::new();
    let (mut occ1, mut occ2, mut occ3_plus) =
        (OccBucket::default(), OccBucket::default(), OccBucket::default());
    for (ti, turn) in turns.iter().enumerate() {
        let Some(learn_hit) = learn_pass.sent_hits[ti] else {
            continue;
        };
        let nl_hit = nl_pass.sent_hits[ti].unwrap_or(false);
        for (ei, ent) in turn.entities.iter().enumerate() {
            let occ = entity_occ.entry(ent.clone()).or_insert(0);
            *occ += 1;
            let bucket = match *occ {
                1 => &mut occ1,
                2 => &mut occ2,
                _ => &mut occ3_plus,
            };
            bucket.total += 1;
            if nl_hit {
                bucket.nolearn_sent_top1 += 1;
            }
            if learn_hit {
                bucket.learn_sent_top1 += 1;
            }
            if nl_pass.ent_hits[ti].get(ei).copied().unwrap_or(false) {
                bucket.nolearn_entity_hit += 1;
            }
            if learn_pass.ent_hits[ti].get(ei).copied().unwrap_or(false) {
                bucket.learn_entity_hit += 1;
            }
        }
    }
    occ1.finalize();
    occ2.finalize();
    occ3_plus.finalize();

    let mut wf_counts = learn_pass.wf_counts;

    // 3. Post-learn paired holdout audit with the dirty UserStore (strictly read-only probes).
    let mut holdout_paired = Vec::with_capacity(holdout_corpora.len());
    let mut adversarial_hijacks = 0usize;
    let mut general_holdout_n10 = 0usize;
    let mut general_holdout_unadjudicated_hijacks = 0usize;
    let mut empty_holdout_gate_failed = false;

    for ((hp, cases), nl_res) in holdout_corpora.iter().zip(&nl_holdouts) {
        let post_res = eval_holdout_once(&engine, cases, &cfg, args.code_mode, args.scheme, &mut probe_mutation_errs);
        let is_adv = hp
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|n| n.contains("adversarial"))
            || (!cases.is_empty()
                && cases
                    .iter()
                    .all(|c| c.category.starts_with("adversarial") || c.category.starts_with("trap")));
        let (mut nl_hits, mut pl_hits, mut skipped) = (0usize, 0usize, 0usize);
        let (mut n11, mut n10, mut n01, mut n00) = (0usize, 0usize, 0usize, 0usize);
        let mut regressions = Vec::new();

        for (idx, (case, (nl_hit, _, _, _, _, _))) in cases.iter().zip(nl_res).enumerate() {
            let (pl_hit, ref pl_top1, ref keys, ref s1_opt, top1_user, pos_spans) = post_res[idx];
            if keys.is_empty() {
                skipped += 1;
                continue;
            }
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
                    let target_cmp = strip_spaces(&normalize_target_sentence(target));
                    let pl_top1_cmp = strip_spaces(pl_top1);
                    let is_sym_tie = case
                        .alternatives
                        .iter()
                        .any(|alt| is_symmetry_only_diff(&strip_spaces(&normalize_target_sentence(alt)), &pl_top1_cmp));
                    let b = classify_learning_miss(
                        &engine,
                        &cfg,
                        args.scheme,
                        &enabled_packs,
                        cfg.habit_half_life_ticks,
                        true,
                        "",
                        keys,
                        &target_cmp,
                        pl_top1,
                        &[],
                        s1_opt.as_deref(),
                        top1_user,
                        pos_spans,
                        &mut probe_mutation_errs,
                    );
                    if !is_adv && (!is_sym_tie || !b.is_hijack()) && b.is_hijack() {
                        general_holdout_unadjudicated_hijacks += 1;
                    }
                    if args.learning_waterfall {
                        *wf_counts.entry(b).or_insert(0) += 1;
                    }
                    regressions.push(RegressionCase {
                        category: case.category.clone(),
                        expected: case.alternatives.join("|"),
                        postlearn_top1: pl_top1.clone(),
                        keystrokes: keys.clone(),
                        bucket: b.as_str().to_string(),
                        is_symmetry_tie: is_sym_tie,
                        top1_user_score: top1_user,
                        top1_positive_user_spans: pos_spans,
                    });
                }
                (false, true) => n01 += 1,
                (false, false) => {
                    n00 += 1;
                    // M14: Classify holdout n00 misses too so waterfall accounts for all misses.
                    if args.learning_waterfall {
                        let target = case.alternatives.first().map(String::as_str).unwrap_or("");
                        let b = classify_learning_miss(
                            &engine,
                            &cfg,
                            args.scheme,
                            &enabled_packs,
                            cfg.habit_half_life_ticks,
                            false,
                            "",
                            keys,
                            target,
                            pl_top1,
                            &[],
                            s1_opt.as_deref(),
                            top1_user,
                            pos_spans,
                            &mut probe_mutation_errs,
                        );
                        *wf_counts.entry(b).or_insert(0) += 1;
                    }
                }
            }
        }
        let evaluated = n11 + n10 + n01 + n00;
        if evaluated == 0 {
            empty_holdout_gate_failed = true;
        }
        if is_adv {
            adversarial_hijacks += n10;
        } else {
            general_holdout_n10 += n10;
        }
        let d = evaluated.max(1) as f64;
        holdout_paired.push(HoldoutPairedSummary {
            corpus: hp.display().to_string(),
            is_adversarial: is_adv,
            evaluated,
            skipped,
            nolearn_top1_hits: nl_hits,
            postlearn_top1_hits: pl_hits,
            nolearn_top1_rate: if evaluated > 0 { nl_hits as f64 / d } else { 0.0 },
            postlearn_top1_rate: if evaluated > 0 { pl_hits as f64 / d } else { 0.0 },
            n11,
            n10,
            n01,
            n00,
            mcnemar_p: exact_mcnemar_two_sided_p(n10, n01),
            clopper_pearson_n10_upper95: clopper_pearson_upper_95(n10, evaluated),
            regressions,
        });
    }

    let eval_turns = learn_pass.evaluated;
    let n_eval = eval_turns.max(1) as f64;
    let nl_stream_hits = nl_pass.sent_hits.iter().filter(|h| **h == Some(true)).count();
    let learn_stream_hits = learn_pass.sent_hits.iter().filter(|h| **h == Some(true)).count();
    let nl_stream_rate = if eval_turns > 0 { nl_stream_hits as f64 / n_eval } else { 0.0 };
    let learn_stream_rate = if eval_turns > 0 { learn_stream_hits as f64 / n_eval } else { 0.0 };

    let nl_oh_pairs_flat: Vec<(usize, usize)> = nl_pass.overhead_pairs.iter().flatten().copied().collect();
    let learn_oh_pairs_flat: Vec<(usize, usize)> = learn_pass.overhead_pairs.iter().flatten().copied().collect();
    let nl_oh_num: usize = nl_oh_pairs_flat.iter().map(|p| p.0).sum();
    let nl_oh_den: usize = nl_oh_pairs_flat.iter().map(|p| p.1).sum();
    let oh_num: usize = learn_oh_pairs_flat.iter().map(|p| p.0).sum();
    let oh_den: usize = learn_oh_pairs_flat.iter().map(|p| p.1).sum();
    let nl_overhead_kspc = nl_oh_num as f64 / nl_oh_den.max(1) as f64;
    let overhead_kspc = oh_num as f64 / oh_den.max(1) as f64;
    let overhead_kspc_delta = overhead_kspc - nl_overhead_kspc;

    let eng_stats = engine.stats();
    let resolved_neural_params = engine
        .active_neural_fusion_params(args.code_mode == CodeMode::TwoCode)
        .map(|p| ResolvedNeuralParams {
            alpha: p.alpha,
            lambda_s1: p.lambda_s1,
            char_gamma: p.char_gamma,
            eos_w: p.eos_w,
            gate_tau: p.gate_tau,
            backoff_gate_boost: p.backoff_gate_boost,
        });
    let summary = engine.user_store_summary();
    let timestamp_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());

    let total_commit_verify_errs = nl_pass.commit_verify_errs + learn_pass.commit_verify_errs;
    let report = LearningBenchReport {
        timestamp_unix,
        tag: args.tag.clone(),
        seed: args.seed,
        scheme: args.scheme.as_str().to_string(),
        code_mode: args.code_mode.as_str().to_string(),
        beam_width: cfg.beam_width,
        enabled_packs,
        persona: args.persona.as_str().to_string(),
        noise_keep_rate: args.noise_keep_rate,
        noise_keep_requested: learn_pass.noise_keep_requested,
        noise_keep_realized: learn_pass.noise_keep_realized,
        noise_undo_requested: learn_pass.noise_undo_requested,
        noise_undo_realized: learn_pass.noise_undo_realized,
        has_fivegram: engine.has_fivegram(),
        fivegram_model: eng_stats.fivegram_model,
        has_neural: engine.has_neural(),
        neural_model: eng_stats.neural_model,
        resolved_neural_params,
        stream: args.stream_path.display().to_string(),
        stream_turns: turns.len(),
        stream_evaluated: learn_pass.evaluated,
        stream_skipped: learn_pass.skipped,
        nolearn_stream_top1_rate: nl_stream_rate,
        learn_stream_top1_rate: learn_stream_rate,
        learn_stream_wilson95: wilson_95_ci(learn_stream_hits, eval_turns),
        reoccur_top1: ReoccurSummary { occ1, occ2, occ3_plus },
        total_kspc: learn_pass.total_actions as f64 / learn_pass.total_chars.max(1) as f64,
        nolearn_overhead_kspc: nl_overhead_kspc,
        overhead_kspc,
        overhead_kspc_ci95: bootstrap_ratio_ci_95(&learn_oh_pairs_flat, args.seed),
        overhead_kspc_delta,
        overhead_kspc_delta_ci95: bootstrap_paired_ratio_diff_ci_95(
            &learn_pass.overhead_pairs,
            &nl_pass.overhead_pairs,
            args.seed,
        ),
        intervention_rate: if eval_turns > 0 {
            learn_pass.intervened_turns as f64 / n_eval
        } else {
            0.0
        },
        nolearn_failed_corrections: nl_pass.failed_corrections,
        learn_failed_corrections: learn_pass.failed_corrections,
        in_stream_trap_hijacks: learn_pass.in_stream_trap_hijacks,
        in_stream_unadjudicated_hijacks: learn_pass.in_stream_unadjudicated_hijacks,
        adversarial_hijacks,
        general_holdout_n10,
        general_holdout_unadjudicated_hijacks,
        prefix_reuse_parity_errs: learn_pass.prefix_reuse_parity_errs,
        neural_stage2_parity: (args.check_prefix_reuse && engine.has_neural())
            .then_some(learn_pass.neural_stage2_parity),
        probe_mutation_errs,
        commit_verify_errs: total_commit_verify_errs,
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

    // M15, N2, R-B10, R-B11, R-M7: Enforce mandatory release invariants independently of `--learning-waterfall`.
    let mut gate_failures: Vec<String> = Vec::new();
    if args.check_prefix_reuse && report.prefix_reuse_parity_errs > 0 {
        gate_failures.push(format!(
            "PrefixReuse parity failed: {} errors",
            report.prefix_reuse_parity_errs
        ));
    }
    if report.probe_mutation_errs > 0 {
        gate_failures.push(format!(
            "Read-only diagnostic probe mutated live UserStore: {} events",
            report.probe_mutation_errs
        ));
    }
    if report.commit_verify_errs > 0 {
        gate_failures.push(format!(
            "Simulated commit verification failed: {} mismatches",
            report.commit_verify_errs
        ));
    }
    if report.stream_evaluated == 0 {
        gate_failures.push("Stream yielded 0 encodable turns".to_string());
    }
    if empty_holdout_gate_failed {
        gate_failures.push("One or more holdout corpora yielded 0 encodable cases".to_string());
    }
    if args.noise_keep_rate == 0.0 && report.adversarial_hijacks > 0 {
        gate_failures.push(format!(
            "Adversarial zero-hijack gate failed: {} hijacks",
            report.adversarial_hijacks
        ));
    }
    if args.noise_keep_rate == 0.0 && report.in_stream_trap_hijacks > 0 {
        gate_failures.push(format!(
            "In-stream trap zero-hijack gate failed: {} hijacks",
            report.in_stream_trap_hijacks
        ));
    }
    if args.noise_keep_rate == 0.0 && report.in_stream_unadjudicated_hijacks > 0 {
        gate_failures.push(format!(
            "In-stream zero-hijack gate failed: {} unadjudicated LearnHijack regressions",
            report.in_stream_unadjudicated_hijacks
        ));
    }
    if args.noise_keep_rate == 0.0 && report.general_holdout_unadjudicated_hijacks > 0 {
        gate_failures.push(format!(
            "General holdout zero-hijack gate failed: {} unadjudicated LearnHijack regressions",
            report.general_holdout_unadjudicated_hijacks
        ));
    }
    if args.noise_keep_rate == 0.0 && report.general_holdout_n10 > 1 {
        gate_failures.push(format!(
            "General holdout combined n10 limit exceeded: {} > 1",
            report.general_holdout_n10
        ));
    }
    if !gate_failures.is_empty() {
        for msg in &gate_failures {
            eprintln!("GATE FAILED: {msg}");
        }
        std::process::exit(1);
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

        // Exact McNemar & Clopper-Pearson sanity checks (including N2 empty-set None).
        assert!((exact_mcnemar_two_sided_p(0, 0) - 1.0).abs() < 1e-12);
        assert!((exact_mcnemar_two_sided_p(0, 10) - 2.0 * 0.5_f64.powi(10)).abs() < 1e-12);
        assert_eq!(clopper_pearson_upper_95(0, 0), None);
        let cp0 = clopper_pearson_upper_95(0, 100).unwrap();
        assert!((cp0 - (1.0 - 0.05_f64.powf(0.01))).abs() < 1e-9);
        let cp1 = clopper_pearson_upper_95(1, 100).unwrap();
        assert!(cp1 > cp0 && cp1 < 0.06);

        // Paired bootstrap CI sanity check: strictly lower LEARN overhead yields negative CI.
        let learn_p = vec![Some((0, 4)), Some((0, 5)), Some((1, 4)), Some((0, 6))];
        let nl_p = vec![Some((4, 4)), Some((5, 5)), Some((4, 4)), Some((6, 6))];
        let (lo, hi) = bootstrap_paired_ratio_diff_ci_95(&learn_p, &nl_p, 42);
        assert!(lo < 0.0 && hi < 0.0 && lo <= hi, "expected negative paired CI, got ({lo}, {hi})");

        // M13: Disjointness enforcement catches overlap and passes disjoint corpora.
        let turns = vec![StreamTurn {
            stream_id: "s1".into(),
            turn_kind: TurnKind::Normal,
            session_op: SessionOp::Reset,
            target_text: "编辑码表非常方便".into(),
            entities: vec![],
            note: String::new(),
        }];
        let overlap = vec![(
            PathBuf::from("adv.tsv"),
            vec![SentenceCase {
                category: "adversarial".into(),
                left_ctx: String::new(),
                alternatives: vec!["编辑码表，非常方便！".into()],
            }],
        )];
        assert!(validate_holdout_disjointness(&turns, &overlap, Path::new("dev.tsv")).is_err());
        let disjoint = vec![(
            PathBuf::from("adv.tsv"),
            vec![SentenceCase {
                category: "adversarial".into(),
                left_ctx: String::new(),
                alternatives: vec!["更新码表内容之后要记得保存".into()],
            }],
        )];
        assert!(validate_holdout_disjointness(&turns, &disjoint, Path::new("dev.tsv")).is_ok());

        // M14: Aligned diff window isolates only the differing substring.
        let (dlo, dhi) = aligned_diff_window("今天去晴跟打测试", "今天去请跟打测试");
        assert_eq!((dlo, dhi), (3, 4));
    }
}
