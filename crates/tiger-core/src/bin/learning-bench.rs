//! Prequential online user-learning benchmark (`learning-bench`).

mod bench_common;

use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use bench_common::{
    ArgCursor, CodeMode, Rng64, SentenceCase, encode_selective_aux, encode_sentence,
    filter_full_candidates, normalize_target_sentence, parse_corpus_bytes, strip_spaces,
    wilson_95_ci,
};
use serde::Serialize;
use tiger_core::{Engine, Session};
use tiger_types::{
    AmendPhase, DecodeConfig, InputScheme, KeyAction, SessionSnapshot, SpanKind,
};

static TEMP_DIR_SEQ: AtomicU64 = AtomicU64::new(0);
const MAX_SEARCH_PAGES: usize = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Persona {
    Select,
    Aux,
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
            "amend" => Ok(Self::Amend),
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
    turn_kind: TurnKind,
    session_op: SessionOp,
    target_text: String,
    entities: Vec<String>,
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
    exploratory_noise: bool,
    seed: u64,
    record_path: Option<PathBuf>,
    tag: Option<String>,
    json_output: bool,
    show_help: bool,
}

impl Args {
    fn parse() -> Result<Self, String> {
        let mut args = Self {
            data_dir: PathBuf::from("data"),
            scheme: InputScheme::Tiger,
            code_mode: CodeMode::TwoCode,
            beam_width: None,
            neural_path: None,
            no_neural: false,
            neural_alpha: None,
            neural_eos_w: None,
            neural_gate: None,
            neural_lambda: None,
            neural_gamma: None,
            neural_bo_gate: None,
            packs: Vec::new(),
            stream_path: PathBuf::from("benchmarks/learning/dev_stream.tsv"),
            holdout_paths: Vec::new(),
            persona: Persona::Aux,
            noise_keep_rate: 0.0,
            exploratory_noise: false,
            seed: 20261204,
            record_path: None,
            tag: None,
            json_output: false,
            show_help: false,
        };
        let mut cur = ArgCursor::new(env::args().skip(1));
        while let Some(flag) = cur.next_flag() {
            match flag {
                "-h" | "--help" => args.show_help = true,
                "--data" => args.data_dir = cur.path("--data")?,
                "--scheme" => {
                    let v = cur.val("--scheme")?;
                    args.scheme = InputScheme::parse(v)
                        .ok_or_else(|| format!("invalid --scheme '{v}' (expected: tiger | mohu-zrm)"))?;
                }
                "--code-mode" => args.code_mode = CodeMode::parse(cur.val("--code-mode")?)?,
                "--beam-width" => args.beam_width = cur.pos_usize("--beam-width")?,
                "--neural" => {
                    args.neural_path = Some(cur.path("--neural")?);
                    args.no_neural = false;
                }
                "--no-neural" => {
                    args.no_neural = true;
                    args.neural_path = None;
                }
                "--neural-alpha" => args.neural_alpha = cur.finite_f32("--neural-alpha")?,
                "--neural-eos-w" => args.neural_eos_w = cur.finite_f32("--neural-eos-w")?,
                "--neural-gate" => args.neural_gate = cur.finite_f32("--neural-gate")?,
                "--neural-lambda" => args.neural_lambda = cur.finite_f32("--neural-lambda")?,
                "--neural-gamma" => args.neural_gamma = cur.finite_f32("--neural-gamma")?,
                "--neural-bo-gate" => args.neural_bo_gate = cur.finite_f32("--neural-bo-gate")?,
                "--pack" => {
                    let p = cur.val("--pack")?.trim();
                    if p.is_empty() {
                        return Err("--pack requires a non-empty pack id".to_string());
                    }
                    args.packs.push(p.to_string());
                }
                "--stream" => args.stream_path = cur.path("--stream")?,
                "--holdout" => args.holdout_paths.push(cur.path("--holdout")?),
                "--persona" => args.persona = Persona::parse(cur.val("--persona")?)?,
                "--noise-keep-rate" => {
                    let v: f64 = cur.parse_val("--noise-keep-rate")?;
                    if !(0.0..=1.0).contains(&v) || !v.is_finite() {
                        return Err("--noise-keep-rate must be in [0.0, 1.0]".to_string());
                    }
                    args.noise_keep_rate = v;
                }
                "--exploratory-noise" => args.exploratory_noise = true,
                "--seed" => args.seed = cur.parse_val("--seed")?,
                "--record" => args.record_path = Some(cur.path("--record")?),
                "--tag" => args.tag = Some(cur.val("--tag")?.to_string()),
                "--json" => args.json_output = true,
                other => return Err(format!("unknown argument: {other}")),
            }
        }
        Ok(args)
    }
}

fn print_usage() {
    eprintln!(
        "learning-bench — Prequential Online User-Learning Benchmark for tiger-mixed-ime\n\n\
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
  --holdout <path>         Post-learn paired holdout corpus (repeatable; disjoint from --stream)\n\
  --persona <mode>         User simulation persona: select | aux | amend (default: aux)\n\
  --noise-keep-rate <f64>  Probability of un-reverted mis-click on normal turns in [0, 1]\n\
  --exploratory-noise      Mark run exploratory (relaxes hijack/n10 exit gates)\n\
  --seed <S>               Deterministic PRNG seed (default: 20261204)\n\
  --record <path>          Append JSON summary line to a JSONL ledger\n\
  --tag <label>            Optional label stored in --record output\n\
  --json                   Print full report as JSON\n\
  -h, --help               Show this help message"
    );
}

fn parse_stream_bytes(bytes: &[u8], source_label: &Path) -> Result<Vec<StreamTurn>, String> {
    let raw = std::str::from_utf8(bytes)
        .map_err(|e| format!("stream {} is not valid UTF-8: {e}", source_label.display()))?;
    let mut turns = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        if cols.len() < 4 {
            return Err(format!("{}:{}: expected >= 4 tab-separated columns", source_label.display(), idx + 1));
        }
        let turn_kind = TurnKind::parse(cols[1].trim())
            .map_err(|e| format!("{}:{}: {e}", source_label.display(), idx + 1))?;
        let session_op = SessionOp::parse(cols[2].trim())
            .map_err(|e| format!("{}:{}: {e}", source_label.display(), idx + 1))?;
        let target_text = normalize_target_sentence(cols[3].trim());
        if target_text.is_empty() {
            continue;
        }
        let entities = cols
            .get(4)
            .map(|s| s.trim())
            .unwrap_or("")
            .split('|')
            .filter_map(|t| t.trim().strip_prefix("E:"))
            .map(|e| e.trim().to_string())
            .filter(|e| !e.is_empty())
            .collect();
        turns.push(StreamTurn { turn_kind, session_op, target_text, entities });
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
    let stream_norm: std::collections::HashSet<String> = turns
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
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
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

#[inline]
fn aggregate_decoded_text(committed_history: &str, hist_before_len: usize, active_top1: &str) -> String {
    let prefix = committed_history.get(hist_before_len..).unwrap_or("");
    if prefix.is_empty() {
        active_top1.to_string()
    } else {
        format!("{prefix}{active_top1}")
    }
}

fn store_probe_stamp(engine: &Engine) -> (u64, u64, usize) {
    let s = engine.user_store_summary();
    (engine.user_store().revision(), s.commit_tick, s.habit_count + s.bigram_count + s.personal_entity_count)
}

fn active_target_after_prefix(committed_history: &str, hist_before_len: usize, target_cmp: &str) -> String {
    let prefix_cmp = strip_spaces(committed_history.get(hist_before_len..).unwrap_or(""));
    if !prefix_cmp.is_empty() && target_cmp.starts_with(&prefix_cmp) {
        target_cmp[prefix_cmp.len()..].to_string()
    } else {
        target_cmp.to_string()
    }
}

fn verify_committed(snap: &SessionSnapshot, hist_before_len: usize, expected_cmp: &str) -> bool {
    snap.committed_history.get(hist_before_len..).map(strip_spaces).as_deref() == Some(expected_cmp)
}

fn first_non_top1_full_visible(snap: &SessionSnapshot, target_cmp: &str) -> Option<(usize, String)> {
    snap.candidates
        .iter()
        .enumerate()
        .skip(1)
        .find(|(_, c)| {
            (snap.active_key_count == 0 || c.consumed_keys == snap.active_key_count)
                && strip_spaces(&c.text) != target_cmp
        })
        .map(|(i, c)| (i + 1, c.text.clone()))
}

enum PageSearch {
    Found { pages_flipped: usize, display_index: usize },
    NotFound { pages_flipped: usize },
}

fn search_target_across_pages(
    session: &mut Session,
    engine: &Engine,
    mut snap: SessionSnapshot,
    target_cmp: &str,
) -> PageSearch {
    for pages_flipped in 0..MAX_SEARCH_PAGES {
        if let Some((i, _)) = snap.candidates.iter().enumerate().find(|(_, c)| {
            (snap.active_key_count == 0 || c.consumed_keys == snap.active_key_count)
                && strip_spaces(&c.text) == target_cmp
        }) {
            return PageSearch::Found { pages_flipped, display_index: i + 1 };
        }
        if pages_flipped + 1 >= MAX_SEARCH_PAGES || snap.page_index + 1 >= snap.total_pages {
            return PageSearch::NotFound { pages_flipped };
        }
        snap = session.handle_key(engine, KeyAction::PageNext);
    }
    PageSearch::NotFound { pages_flipped: MAX_SEARCH_PAGES - 1 }
}

/// Commit a page-searched target (or Space on miss) and return `(overhead_added, total_added, ok)`.
fn commit_from_page_search(
    session: &mut Session,
    engine: &Engine,
    snap: SessionSnapshot,
    active_target_cmp: &str,
    full_target_cmp: &str,
    hist_before_len: usize,
    dry_run: bool,
    commit_verify_errs: &mut usize,
) -> (usize, usize, bool) {
    match search_target_across_pages(session, engine, snap, active_target_cmp) {
        PageSearch::Found { pages_flipped, display_index } => {
            if !dry_run {
                let action = if pages_flipped == 0 && display_index == 1 {
                    KeyAction::Space
                } else {
                    KeyAction::SelectCandidate { index: display_index }
                };
                let cs = session.handle_key(engine, action);
                if !verify_committed(&cs, hist_before_len, full_target_cmp) {
                    *commit_verify_errs += 1;
                }
            }
            let oh = if pages_flipped == 0 && display_index == 1 { 0 } else { pages_flipped + 1 };
            (oh, pages_flipped + 1, true)
        }
        PageSearch::NotFound { pages_flipped } => {
            if !dry_run {
                let _ = session.handle_key(engine, KeyAction::Space);
            }
            (pages_flipped, pages_flipped + 1, false)
        }
    }
}

fn lookup_aux_tail(engine: &Engine, ch: char, bare_raw: &str, scheme: InputScheme) -> Option<String> {
    if bare_raw.is_empty() || bare_raw.len() >= 4 || !bare_raw.bytes().all(|b| b.is_ascii_lowercase()) {
        return None;
    }
    let info = engine.lookup_chars_for_scheme(&ch.to_string(), true, scheme);
    info.first()?
        .codes
        .iter()
        .filter(|b| b.tier != SpanKind::Single1 && b.code.len() > bare_raw.len() && b.code.starts_with(bare_raw))
        .max_by_key(|b| b.code.len())
        .map(|b| b.code[bare_raw.len()..].to_string())
}

fn is_single_cjk_char(s: &str) -> Option<char> {
    let mut it = s.chars();
    let ch = it.next()?;
    (it.next().is_none() && bench_common::is_cjk(ch)).then_some(ch)
}

fn is_in_amend(snap: &SessionSnapshot) -> bool {
    snap.amend_ui.as_ref().is_some_and(|u| u.phase != AmendPhase::Normal)
}

fn ensure_normal(session: &mut Session, engine: &Engine, mut snap: SessionSnapshot, actions: &mut usize) -> SessionSnapshot {
    for _ in 0..4 {
        if !is_in_amend(&snap) {
            break;
        }
        snap = session.handle_key(engine, KeyAction::Escape);
        *actions += 1;
    }
    snap
}

#[derive(Debug, Default, Clone, Serialize)]
struct AmendBenchSummary {
    amend_turns_attempted: usize,
    amend_turns_resolved: usize,
    amend_aux1_pins: usize,
    amend_aux2_pins: usize,
    amend_locked_pins: usize,
}

fn attempt_smart_amend_in_preedit(
    session: &mut Session,
    engine: &Engine,
    mut snap: SessionSnapshot,
    active_target_cmp: &str,
    scheme: InputScheme,
    stats: &mut AmendBenchSummary,
) -> (SessionSnapshot, usize, bool) {
    let mut actions = 0usize;
    let target_cjk: Vec<char> = active_target_cmp.chars().filter(|&c| bench_common::is_cjk(c)).collect();

    for _ in 0..4 {
        let Some(top1) = filter_full_candidates(&snap.candidates, snap.active_key_count).into_iter().next().cloned() else {
            break;
        };
        if strip_spaces(&top1.text) == active_target_cmp {
            return (snap, actions, true);
        }
        let span_cjk: Vec<(usize, char, String)> = top1
            .spans
            .iter()
            .enumerate()
            .filter_map(|(i, sp)| {
                let ch = is_single_cjk_char(&sp.surface)?;
                ((2..=4).contains(&sp.raw_code.len()) && sp.raw_code.bytes().all(|b| b.is_ascii_lowercase()))
                    .then(|| (i, ch, sp.raw_code.clone()))
            })
            .collect();
        if span_cjk.len() != target_cjk.len() {
            break;
        }
        let Some((span_idx, expected_ch, bare_raw)) = span_cjk
            .iter()
            .zip(&target_cjk)
            .find_map(|((idx, got, raw), &exp)| (*got != exp).then(|| (*idx, exp, raw.clone())))
        else {
            break;
        };
        let expected_str = expected_ch.to_string();
        let aux_tail = lookup_aux_tail(engine, expected_ch, &bare_raw, scheme);
        let mut fixed = false;

        let pick_matching = |s: &SessionSnapshot, allow_char: bool| {
            s.candidates
                .iter()
                .position(|c| strip_spaces(&c.text) == active_target_cmp)
                .or_else(|| {
                    allow_char.then(|| {
                        s.candidates
                            .iter()
                            .position(|c| c.spans.get(span_idx).is_some_and(|sp| sp.surface == expected_str))
                    })?
                })
        };

        // Path 1: Global Tab + aux1/aux2 teleportation.
        if let Some(ref aux) = aux_tail {
            let aux_chars: Vec<char> = aux.chars().collect();
            snap = session.handle_key(engine, KeyAction::Tab);
            actions += 1;
            if snap.amend_ui.as_ref().is_some_and(|u| u.phase == AmendPhase::SlotEmpty) {
                snap = session.handle_key(engine, KeyAction::Char { ch: aux_chars[0] });
                actions += 1;
                if snap.amend_ui.as_ref().is_some_and(|u| u.phase == AmendPhase::CapsuleAux1) {
                    if let Some(ci) = pick_matching(&snap, aux_chars.len() == 1) {
                        snap = session.handle_key(engine, KeyAction::SelectCandidate { index: ci + 1 });
                        actions += 1;
                        stats.amend_aux1_pins += 1;
                        fixed = true;
                    } else if aux_chars.len() >= 2 {
                        snap = session.handle_key(engine, KeyAction::Char { ch: aux_chars[1] });
                        actions += 1;
                        if snap.amend_ui.as_ref().is_some_and(|u| u.phase == AmendPhase::CapsuleAux2Hold) {
                            if let Some(hi) = pick_matching(&snap, true) {
                                snap = session.handle_key(engine, KeyAction::SelectCandidate { index: hi + 1 });
                                actions += 1;
                                stats.amend_aux2_pins += 1;
                                fixed = true;
                            }
                        } else if !is_in_amend(&snap)
                            && snap.candidates.first().and_then(|c| c.spans.get(span_idx)).is_some_and(|s| s.surface == expected_str)
                        {
                            stats.amend_aux2_pins += 1;
                            fixed = true;
                        }
                    } else if let Some(ci) = pick_matching(&snap, true) {
                        snap = session.handle_key(engine, KeyAction::SelectCandidate { index: ci + 1 });
                        actions += 1;
                        stats.amend_aux1_pins += 1;
                        fixed = true;
                    }
                }
            }
        }

        // Path 2: LockedFocus fallback via Left/Right + optional aux + digit pick.
        if !fixed {
            let _ = ensure_normal(session, engine, snap, &mut actions);
            snap = session.handle_key(engine, KeyAction::Left);
            actions += 1;
            for _ in 0..(top1.spans.len() + 2) {
                let Some(ui) = snap.amend_ui.as_ref().filter(|u| u.phase == AmendPhase::LockedFocus) else { break };
                let Some(cur) = ui.focus_span_index else { break };
                if cur == span_idx {
                    break;
                }
                snap = session.handle_key(engine, if cur > span_idx { KeyAction::Left } else { KeyAction::Right });
                actions += 1;
            }
            if snap.amend_ui.as_ref().is_some_and(|u| u.phase == AmendPhase::LockedFocus && u.focus_span_index == Some(span_idx)) {
                if let Some(ref aux) = aux_tail {
                    for ch in aux.chars() {
                        if !snap.amend_ui.as_ref().is_some_and(|u| u.phase == AmendPhase::LockedFocus) {
                            break;
                        }
                        snap = session.handle_key(engine, KeyAction::Char { ch });
                        actions += 1;
                    }
                }
                if !is_in_amend(&snap) {
                    if snap.candidates.first().and_then(|c| c.spans.get(span_idx)).is_some_and(|s| s.surface == expected_str) {
                        stats.amend_locked_pins += 1;
                        fixed = true;
                    }
                } else {
                    for page in 0..MAX_SEARCH_PAGES {
                        if let Some(ci) = snap.candidates.iter().position(|c| c.text == expected_str) {
                            snap = session.handle_key(engine, KeyAction::SelectCandidate { index: ci + 1 });
                            actions += 1;
                            stats.amend_locked_pins += 1;
                            fixed = true;
                            break;
                        }
                        if page + 1 >= MAX_SEARCH_PAGES || snap.page_index + 1 >= snap.total_pages {
                            break;
                        }
                        snap = session.handle_key(engine, KeyAction::PageNext);
                        actions += 1;
                    }
                }
            }
            snap = ensure_normal(session, engine, snap, &mut actions);
        }

        if !fixed {
            break;
        }
    }

    snap = ensure_normal(session, engine, snap, &mut actions);
    let resolved = filter_full_candidates(&snap.candidates, snap.active_key_count)
        .first()
        .is_some_and(|c| strip_spaces(&c.text) == active_target_cmp);
    (snap, actions, resolved)
}

/// Resolve a non-Top1 turn using the active persona (`Select` / `Aux` / `Amend`),
/// returning `(overhead_actions, total_actions, succeeded)`.
#[allow(clippy::too_many_arguments)]
fn resolve_turn_with_fallback(
    session: &mut Session,
    engine: &Engine,
    cfg: &DecodeConfig,
    snap: SessionSnapshot,
    target_text: &str,
    target_cmp: &str,
    active_target_cmp: &str,
    top1_raw: &str,
    top1_cmp: &str,
    left_ctx_before: &str,
    hist_before_len: usize,
    scheme: InputScheme,
    persona: Persona,
    dry_run: bool,
    amend_stats: &mut AmendBenchSummary,
    commit_verify_errs: &mut usize,
) -> (usize, usize, bool) {
    if persona == Persona::Amend && !dry_run {
        amend_stats.amend_turns_attempted += 1;
        let (post_snap, act, resolved) =
            attempt_smart_amend_in_preedit(session, engine, snap, active_target_cmp, scheme, amend_stats);
        if resolved {
            amend_stats.amend_turns_resolved += 1;
            let cs = session.handle_key(engine, KeyAction::Space);
            if !verify_committed(&cs, hist_before_len, target_cmp) {
                *commit_verify_errs += 1;
            }
            return (act, act + 1, true);
        }
        let (oh, tot, ok) = commit_from_page_search(
            session, engine, post_snap, active_target_cmp, target_cmp, hist_before_len, false, commit_verify_errs,
        );
        return (act + oh, act + tot, ok);
    }

    match search_target_across_pages(session, engine, snap.clone(), active_target_cmp) {
        PageSearch::Found { pages_flipped, display_index } => {
            if !dry_run {
                let cs = session.handle_key(engine, KeyAction::SelectCandidate { index: display_index });
                if !verify_committed(&cs, hist_before_len, target_cmp) {
                    *commit_verify_errs += 1;
                }
            }
            (pages_flipped + 1, pages_flipped + 1, true)
        }
        PageSearch::NotFound { pages_flipped } => {
            let mut oh = pages_flipped;
            let mut tot = pages_flipped;
            if persona == Persona::Amend {
                let (_, act, resolved) =
                    attempt_smart_amend_in_preedit(session, engine, snap, active_target_cmp, scheme, amend_stats);
                return (oh + act, tot + act + 1, resolved);
            }
            if persona == Persona::Aux {
                let bs = if dry_run {
                    top1_cmp.chars().count()
                } else {
                    let sp = session.handle_key(engine, KeyAction::Space);
                    let n = sp.committed_history.get(hist_before_len..).map_or_else(
                        || top1_cmp.chars().count(),
                        |s| s.chars().count(),
                    );
                    for _ in 0..n {
                        session.handle_key(engine, KeyAction::Backspace);
                    }
                    n
                };
                oh += 1 + bs;
                tot += 1 + bs;
                if let Some(aux_keys) = encode_selective_aux(engine, target_text, top1_raw, scheme) {
                    if dry_run {
                        let mut probe = Session::new_readonly(cfg.clone());
                        if !left_ctx_before.is_empty() {
                            probe.seed_history_exact(left_ctx_before);
                        }
                        let p_len = probe.committed_history().len();
                        let aux_snap = probe.handle_sequence_fast(engine, &aux_keys);
                        let aux_target = active_target_after_prefix(&aux_snap.committed_history, p_len, target_cmp);
                        let (aoh, atot, ok) = commit_from_page_search(
                            &mut probe, engine, aux_snap, &aux_target, target_cmp, p_len, true, commit_verify_errs,
                        );
                        return (oh + aux_keys.len() + aoh, tot + aux_keys.len() + atot, ok);
                    }
                    let aux_len = session.committed_history().len();
                    let aux_snap = session.handle_sequence_fast(engine, &aux_keys);
                    let aux_target = active_target_after_prefix(&aux_snap.committed_history, aux_len, target_cmp);
                    let (aoh, atot, ok) = commit_from_page_search(
                        session, engine, aux_snap, &aux_target, target_cmp, aux_len, false, commit_verify_errs,
                    );
                    return (oh + aux_keys.len() + aoh, tot + aux_keys.len() + atot, ok);
                }
                return (oh, tot, false);
            }
            if !dry_run {
                let _ = session.handle_key(engine, KeyAction::Space);
            }
            (oh, tot + 1, false)
        }
    }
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

#[derive(Debug, Clone, Serialize)]
struct RegressionCase {
    category: String,
    expected: String,
    postlearn_top1: String,
    keystrokes: String,
    top1_user_score: f64,
}

#[derive(Debug, Clone, Serialize)]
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
    regressions: Vec<RegressionCase>,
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
    release_gated: bool,
    noise_keep_rate: f64,
    has_fivegram: bool,
    fivegram_model: Option<String>,
    has_neural: bool,
    neural_model: Option<String>,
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
    overhead_kspc_delta: f64,
    intervention_rate: f64,
    nolearn_failed_corrections: usize,
    learn_failed_corrections: usize,
    in_stream_trap_hijacks: usize,
    adversarial_hijacks: usize,
    general_holdout_n10: usize,
    probe_mutation_errs: usize,
    commit_verify_errs: usize,
    final_store_habits: usize,
    final_store_bigrams: usize,
    final_store_entities: usize,
    final_store_commit_tick: u64,
    holdout_paired: Vec<HoldoutPairedSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    amend_summary: Option<AmendBenchSummary>,
}

struct StreamPassResult {
    sent_hits: Vec<Option<bool>>,
    ent_hits: Vec<Vec<bool>>,
    evaluated: usize,
    skipped: usize,
    total_actions: usize,
    total_overhead: usize,
    total_chars: usize,
    intervened_turns: usize,
    failed_corrections: usize,
    in_stream_trap_hijacks: usize,
    probe_mutation_errs: usize,
    commit_verify_errs: usize,
    amend_stats: AmendBenchSummary,
}

#[allow(clippy::too_many_arguments)]
fn simulate_stream_pass(
    engine: &mut Engine,
    cfg: &DecodeConfig,
    turns: &[StreamTurn],
    noise_keep_flags: &[bool],
    nolearn_hits: Option<&[Option<bool>]>,
    code_mode: CodeMode,
    scheme: InputScheme,
    persona: Persona,
    cold_reopen_dir: Option<&Path>,
) -> StreamPassResult {
    let mut session = Session::new(cfg.clone());
    let mut res = StreamPassResult {
        sent_hits: Vec::with_capacity(turns.len()),
        ent_hits: Vec::with_capacity(turns.len()),
        evaluated: 0,
        skipped: 0,
        total_actions: 0,
        total_overhead: 0,
        total_chars: 0,
        intervened_turns: 0,
        failed_corrections: 0,
        in_stream_trap_hijacks: 0,
        probe_mutation_errs: 0,
        commit_verify_errs: 0,
        amend_stats: AmendBenchSummary::default(),
    };

    for (ti, turn) in turns.iter().enumerate() {
        match turn.session_op {
            SessionOp::Cont => {}
            SessionOp::Idle15s | SessionOp::Reset => session = Session::new(cfg.clone()),
            SessionOp::ColdReopen => {
                if let Some(dir) = cold_reopen_dir {
                    engine.reopen_user_store(Some(dir)).expect("cold_reopen sqlite");
                }
                session = Session::new(cfg.clone());
            }
        }

        let left_ctx_before = session.committed_history().to_string();
        let hist_before_len = left_ctx_before.len();
        let Some(keys) = encode_sentence(engine, &turn.target_text, code_mode, scheme) else {
            res.skipped += 1;
            res.sent_hits.push(None);
            res.ent_hits.push(vec![false; turn.entities.len()]);
            continue;
        };
        res.evaluated += 1;

        let is_trap = turn.turn_kind == TurnKind::TrapLong;
        let trap_stamp = store_probe_stamp(engine);
        if is_trap {
            session.set_readonly_store(true);
        }
        let snap = session.handle_sequence_fast(engine, &keys);
        let full = filter_full_candidates(&snap.candidates, snap.active_key_count);
        let active_top1 = full.first().map(|c| c.text.as_str()).unwrap_or("");
        let top1_raw = aggregate_decoded_text(&snap.committed_history, hist_before_len, active_top1);
        let top1_cmp = strip_spaces(&top1_raw);
        let target_cmp = strip_spaces(&turn.target_text);
        let active_target_cmp = active_target_after_prefix(&snap.committed_history, hist_before_len, &target_cmp);
        let is_top1 = top1_cmp == target_cmp;

        res.sent_hits.push(Some(is_top1));
        res.ent_hits.push(turn.entities.iter().map(|e| top1_cmp.contains(e.as_str())).collect());
        if is_trap && !is_top1 && nolearn_hits.and_then(|h| h.get(ti).copied().flatten()) == Some(true) {
            res.in_stream_trap_hijacks += 1;
        }

        res.total_chars += target_cmp.chars().count().max(1);
        res.total_actions += keys.len();
        let mut handled = false;
        let mut intervened = false;

        let mut snap = Some(snap);
        if is_trap {
            handled = true;
            if is_top1 {
                res.total_actions += 1;
            } else {
                intervened = true;
                let (oh, tot, ok) = resolve_turn_with_fallback(
                    &mut session, engine, cfg, snap.take().unwrap(), &turn.target_text, &target_cmp, &active_target_cmp,
                    &top1_raw, &top1_cmp, &left_ctx_before, hist_before_len, scheme, persona, true,
                    &mut res.amend_stats, &mut res.commit_verify_errs,
                );
                res.total_overhead += oh;
                res.total_actions += tot;
                if !ok {
                    res.failed_corrections += 1;
                }
            }
            let _ = session.handle_key(engine, KeyAction::Escape);
            session.set_readonly_store(false);
            if store_probe_stamp(engine) != trap_stamp {
                res.probe_mutation_errs += 1;
            }
            session.seed_history_exact(&format!("{left_ctx_before}{}", turn.target_text));
        } else if turn.turn_kind == TurnKind::NoiseUndo {
            if let Some((wrong_idx, wrong_text)) = first_non_top1_full_visible(snap.as_ref().unwrap(), &active_target_cmp) {
                handled = true;
                intervened = true;
                let wrong_cmp = strip_spaces(&aggregate_decoded_text(&snap.as_ref().unwrap().committed_history, hist_before_len, &wrong_text));
                let sel = session.handle_key(engine, KeyAction::SelectCandidate { index: wrong_idx });
                if !verify_committed(&sel, hist_before_len, &wrong_cmp) {
                    res.commit_verify_errs += 1;
                }
                let bs = sel.committed_history.get(hist_before_len..).map_or_else(
                    || wrong_text.chars().count(),
                    |s| s.chars().count(),
                );
                for _ in 0..bs {
                    session.handle_key(engine, KeyAction::Backspace);
                }
                let re_len = session.committed_history().len();
                let re_snap = session.handle_sequence_fast(engine, &keys);
                let re_target = active_target_after_prefix(&re_snap.committed_history, re_len, &target_cmp);
                let (oh, tot, ok) = commit_from_page_search(
                    &mut session, engine, re_snap, &re_target, &target_cmp, re_len, false, &mut res.commit_verify_errs,
                );
                res.total_overhead += 1 + bs + keys.len() + oh;
                res.total_actions += 1 + bs + keys.len() + tot;
                if !ok {
                    res.failed_corrections += 1;
                }
            }
        } else if noise_keep_flags.get(ti).copied().unwrap_or(false) {
            if let Some((wrong_idx, wrong_text)) = first_non_top1_full_visible(snap.as_ref().unwrap(), &active_target_cmp) {
                handled = true;
                intervened = true;
                let wrong_cmp = strip_spaces(&aggregate_decoded_text(&snap.as_ref().unwrap().committed_history, hist_before_len, &wrong_text));
                let sel = session.handle_key(engine, KeyAction::SelectCandidate { index: wrong_idx });
                if !verify_committed(&sel, hist_before_len, &wrong_cmp) {
                    res.commit_verify_errs += 1;
                }
                res.total_overhead += 1;
                res.total_actions += 1;
            }
        }

        if !handled {
            if is_top1 {
                let cs = session.handle_key(engine, KeyAction::Space);
                if !verify_committed(&cs, hist_before_len, &target_cmp) {
                    res.commit_verify_errs += 1;
                }
                res.total_actions += 1;
            } else {
                intervened = true;
                let (oh, tot, ok) = resolve_turn_with_fallback(
                    &mut session, engine, cfg, snap.take().unwrap(), &turn.target_text, &target_cmp, &active_target_cmp,
                    &top1_raw, &top1_cmp, &left_ctx_before, hist_before_len, scheme, persona, false,
                    &mut res.amend_stats, &mut res.commit_verify_errs,
                );
                res.total_overhead += oh;
                res.total_actions += tot;
                if !ok {
                    res.failed_corrections += 1;
                }
            }
        }

        if intervened {
            res.intervened_turns += 1;
        }
    }

    res
}

fn eval_holdout_once(
    engine: &Engine,
    cases: &[SentenceCase],
    cfg: &DecodeConfig,
    code_mode: CodeMode,
    scheme: InputScheme,
    probe_mutation_errs: &mut usize,
) -> Vec<(bool, String, String, f64)> {
    let stamp = store_probe_stamp(engine);
    let mut out = Vec::with_capacity(cases.len());
    for case in cases {
        let norm_alts: Vec<String> = case
            .alternatives
            .iter()
            .map(|a| normalize_target_sentence(a))
            .filter(|a| !a.is_empty())
            .collect();
        let Some(keys) = norm_alts.first().and_then(|t| encode_sentence(engine, t, code_mode, scheme)) else {
            out.push((false, String::new(), String::new(), 0.0));
            continue;
        };
        let mut session = Session::new_readonly(cfg.clone());
        let snap = session.handle_sequence_fast(engine, &keys);
        let active_top1 = filter_full_candidates(&snap.candidates, snap.active_key_count)
            .first()
            .map(|c| c.text.as_str())
            .unwrap_or("");
        let top1_raw = aggregate_decoded_text(&snap.committed_history, 0, active_top1);
        let top1_cmp = strip_spaces(&top1_raw);
        let hit = norm_alts.iter().any(|a| strip_spaces(a) == top1_cmp);
        let top1_user = engine.session_step_telemetry(&session).candidate_orthogonal_scores.first().map_or(0.0, |&(_, u)| u);
        out.push((hit, top1_raw, keys, top1_user));
    }
    if store_probe_stamp(engine) != stamp {
        *probe_mutation_errs += 1;
    }
    out
}

fn print_human(r: &LearningBenchReport) {
    println!("=== tiger-mixed-ime Prequential Learning Benchmark ===");
    println!(
        "Config       : scheme={}, code_mode={}, beam={}, persona={}, release_gated={}, noise_keep={:.1}%, seed={}, packs=[{}]",
        r.scheme, r.code_mode, r.beam_width, r.persona, r.release_gated,
        r.noise_keep_rate * 100.0, r.seed, r.enabled_packs.join(","),
    );
    println!(
        "Models       : fivegram={}, neural={}",
        r.fivegram_model.as_deref().unwrap_or("OFF"),
        r.neural_model.as_deref().unwrap_or("OFF"),
    );
    println!(
        "Stream       : {} ({} evaluated, {} skipped / {} total)",
        r.stream, r.stream_evaluated, r.stream_skipped, r.stream_turns,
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
        "KSPC         : total={:.4} | overhead={:.4} (NOLEARN {:.4}, delta={:+.4}) | intervention={:.2}% | failed_corr={}/{}",
        r.total_kspc, r.overhead_kspc, r.nolearn_overhead_kspc, r.overhead_kspc_delta,
        r.intervention_rate * 100.0, r.learn_failed_corrections, r.nolearn_failed_corrections,
    );
    println!(
        "Safety Gates : trap_hijacks={} | adv_hijacks={} | holdout_n10={} | probe_mut_errs={} | commit_verify_errs={} | store(habits={}, bigrams={}, entities={}, tick={})",
        r.in_stream_trap_hijacks, r.adversarial_hijacks, r.general_holdout_n10,
        r.probe_mutation_errs, r.commit_verify_errs,
        r.final_store_habits, r.final_store_bigrams, r.final_store_entities, r.final_store_commit_tick,
    );
    if let Some(ref am) = r.amend_summary {
        println!(
            "Amend Persona: attempted={} resolved={} (aux1={}, aux2={}, locked={})",
            am.amend_turns_attempted, am.amend_turns_resolved,
            am.amend_aux1_pins, am.amend_aux2_pins, am.amend_locked_pins,
        );
    }
    if !r.holdout_paired.is_empty() {
        println!("\n--- Post-Learn Paired Holdout Audit ---");
        for h in &r.holdout_paired {
            println!(
                "  [{}] {}: NOLEARN {}/{} ({:.2}%) -> LEARN {}/{} ({:.2}%) (skipped={}) | n11={} n10={} n01={} n00={}",
                if h.is_adversarial { "ADV" } else { "HOLD" },
                h.corpus, h.nolearn_top1_hits, h.evaluated, h.nolearn_top1_rate * 100.0,
                h.postlearn_top1_hits, h.evaluated, h.postlearn_top1_rate * 100.0,
                h.skipped, h.n11, h.n10, h.n01, h.n00,
            );
            for reg in h.regressions.iter().take(5) {
                println!(
                    "    REGRESS ({}) exp={} | got={} | user={:+.3} | keys={}",
                    reg.category, reg.expected, reg.postlearn_top1, reg.top1_user_score, reg.keystrokes,
                );
            }
        }
    }
}

fn run() -> Result<ExitCode, String> {
    let args = match Args::parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}\n");
            print_usage();
            return Ok(ExitCode::from(2));
        }
    };
    if args.show_help {
        print_usage();
        return Ok(ExitCode::SUCCESS);
    }
    if args.no_neural {
        env::set_var("TIGER_NEURAL_BIN", "/nonexistent");
    } else if let Some(ref nn) = args.neural_path {
        if !nn.is_file() {
            return Err(format!("--neural file not found: {}", nn.display()));
        }
        env::set_var("TIGER_NEURAL_BIN", nn);
    }

    let nl_dir = TempUserDir::new("nolearn")?;
    let learn_dir = TempUserDir::new("learn")?;
    let mut engine = Engine::load_from_dir_with_user_dir(&args.data_dir, Some(&nl_dir.0))
        .map_err(|e| format!("failed loading engine from {}: {e}", args.data_dir.display()))?;
    if !engine.has_scheme(args.scheme) {
        return Err(format!("scheme '{}' not found in {}", args.scheme.as_str(), args.data_dir.display()));
    }
    engine.override_neural_params(args.neural_alpha, args.neural_eos_w, args.neural_gate);
    engine.override_neural_fusion_params(args.neural_lambda, args.neural_gamma, args.neural_bo_gate);
    if !args.packs.is_empty() {
        engine.set_enabled_packs(&args.packs);
    }
    let enabled_packs = engine.enabled_packs();

    let stream_bytes = fs::read(&args.stream_path)
        .map_err(|e| format!("failed reading stream {}: {e}", args.stream_path.display()))?;
    let turns = parse_stream_bytes(&stream_bytes, &args.stream_path)?;
    if turns.is_empty() {
        return Err(format!("stream {} yielded 0 turns", args.stream_path.display()));
    }

    let mut holdout_corpora: Vec<(PathBuf, Vec<SentenceCase>)> = Vec::new();
    for hp in &args.holdout_paths {
        let bytes = fs::read(hp).map_err(|e| format!("failed reading holdout {}: {e}", hp.display()))?;
        holdout_corpora.push((hp.clone(), parse_corpus_bytes(&bytes, hp, None)?));
    }
    validate_holdout_disjointness(&turns, &holdout_corpora, &args.stream_path)?;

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

    let mut rng = Rng64::new(args.seed);
    let noise_keep_flags: Vec<bool> = turns
        .iter()
        .map(|t| {
            t.turn_kind == TurnKind::NoiseKeep
                || (t.turn_kind == TurnKind::Normal && args.noise_keep_rate > 0.0 && rng.next_f64() < args.noise_keep_rate)
        })
        .collect();

    // 1. NOLEARN pass (stream + holdouts).
    let mut probe_mutation_errs = 0usize;
    let mut nl_cfg = cfg.clone();
    nl_cfg.enable_user_learning = false;
    let nl_pass = simulate_stream_pass(
        &mut engine, &nl_cfg, &turns, &noise_keep_flags, None, args.code_mode, args.scheme, args.persona, None,
    );
    probe_mutation_errs += nl_pass.probe_mutation_errs;
    let nl_holdouts: Vec<_> = holdout_corpora
        .iter()
        .map(|(_, cases)| eval_holdout_once(&engine, cases, &nl_cfg, args.code_mode, args.scheme, &mut probe_mutation_errs))
        .collect();

    // 2. LEARN pass on isolated on-disk SQLite store.
    engine.reopen_user_store(Some(&learn_dir.0)).map_err(|e| format!("open temp sqlite store: {e}"))?;
    let learn_pass = simulate_stream_pass(
        &mut engine, &cfg, &turns, &noise_keep_flags, Some(&nl_pass.sent_hits),
        args.code_mode, args.scheme, args.persona, Some(&learn_dir.0),
    );
    probe_mutation_errs += learn_pass.probe_mutation_errs;

    // Entity reoccurrence buckets (occ1 / occ2 / occ3+).
    let mut entity_occ: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let (mut occ1, mut occ2, mut occ3_plus) = (OccBucket::default(), OccBucket::default(), OccBucket::default());
    for (ti, turn) in turns.iter().enumerate() {
        let Some(learn_hit) = learn_pass.sent_hits[ti] else { continue };
        let nl_hit = nl_pass.sent_hits[ti].unwrap_or(false);
        for (ei, ent) in turn.entities.iter().enumerate() {
            let occ = entity_occ.entry(ent.clone()).or_insert(0);
            *occ += 1;
            let b = match *occ { 1 => &mut occ1, 2 => &mut occ2, _ => &mut occ3_plus };
            b.total += 1;
            b.nolearn_sent_top1 += usize::from(nl_hit);
            b.learn_sent_top1 += usize::from(learn_hit);
            b.nolearn_entity_hit += usize::from(nl_pass.ent_hits[ti].get(ei).copied().unwrap_or(false));
            b.learn_entity_hit += usize::from(learn_pass.ent_hits[ti].get(ei).copied().unwrap_or(false));
        }
    }
    occ1.finalize();
    occ2.finalize();
    occ3_plus.finalize();

    // 3. Post-learn paired holdouts.
    let mut holdout_paired = Vec::with_capacity(holdout_corpora.len());
    let (mut adversarial_hijacks, mut general_holdout_n10, mut empty_holdout) = (0usize, 0usize, false);
    for ((hp, cases), nl_res) in holdout_corpora.iter().zip(&nl_holdouts) {
        let post_res = eval_holdout_once(&engine, cases, &cfg, args.code_mode, args.scheme, &mut probe_mutation_errs);
        let is_adv = hp.file_name().and_then(|s| s.to_str()).is_some_and(|n| n.contains("adversarial"))
            || (!cases.is_empty() && cases.iter().all(|c| c.category.starts_with("adversarial") || c.category.starts_with("trap")));
        let (mut nl_hits, mut pl_hits, mut skipped) = (0, 0, 0);
        let (mut n11, mut n10, mut n01, mut n00) = (0, 0, 0, 0);
        let mut regressions = Vec::new();
        for (idx, (case, (nl_hit, _, _, _))) in cases.iter().zip(nl_res).enumerate() {
            let (pl_hit, ref pl_top1, ref keys, top1_user) = post_res[idx];
            if keys.is_empty() {
                skipped += 1;
                continue;
            }
            nl_hits += usize::from(*nl_hit);
            pl_hits += usize::from(pl_hit);
            match (*nl_hit, pl_hit) {
                (true, true) => n11 += 1,
                (true, false) => {
                    n10 += 1;
                    regressions.push(RegressionCase {
                        category: case.category.clone(),
                        expected: case.alternatives.join("|"),
                        postlearn_top1: pl_top1.clone(),
                        keystrokes: keys.clone(),
                        top1_user_score: top1_user,
                    });
                }
                (false, true) => n01 += 1,
                (false, false) => n00 += 1,
            }
        }
        let evaluated = n11 + n10 + n01 + n00;
        empty_holdout |= evaluated == 0;
        if is_adv { adversarial_hijacks += n10; } else { general_holdout_n10 += n10; }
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
            n11, n10, n01, n00, regressions,
        });
    }

    let eval_turns = learn_pass.evaluated;
    let n_eval = eval_turns.max(1) as f64;
    let nl_hits = nl_pass.sent_hits.iter().filter(|h| **h == Some(true)).count();
    let learn_hits = learn_pass.sent_hits.iter().filter(|h| **h == Some(true)).count();
    let nl_oh = nl_pass.total_overhead as f64 / nl_pass.total_chars.max(1) as f64;
    let learn_oh = learn_pass.total_overhead as f64 / learn_pass.total_chars.max(1) as f64;
    let eng_stats = engine.stats();
    let summary = engine.user_store_summary();
    let release_gated = !args.exploratory_noise;

    let report = LearningBenchReport {
        timestamp_unix: SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()),
        tag: args.tag.clone(),
        seed: args.seed,
        scheme: args.scheme.as_str().to_string(),
        code_mode: args.code_mode.as_str().to_string(),
        beam_width: cfg.beam_width,
        enabled_packs,
        persona: args.persona.as_str().to_string(),
        release_gated,
        noise_keep_rate: args.noise_keep_rate,
        has_fivegram: engine.has_fivegram(),
        fivegram_model: eng_stats.fivegram_model,
        has_neural: engine.has_neural(),
        neural_model: eng_stats.neural_model,
        stream: args.stream_path.display().to_string(),
        stream_turns: turns.len(),
        stream_evaluated: eval_turns,
        stream_skipped: learn_pass.skipped,
        nolearn_stream_top1_rate: if eval_turns > 0 { nl_hits as f64 / n_eval } else { 0.0 },
        learn_stream_top1_rate: if eval_turns > 0 { learn_hits as f64 / n_eval } else { 0.0 },
        learn_stream_wilson95: wilson_95_ci(learn_hits, eval_turns),
        reoccur_top1: ReoccurSummary { occ1, occ2, occ3_plus },
        total_kspc: learn_pass.total_actions as f64 / learn_pass.total_chars.max(1) as f64,
        nolearn_overhead_kspc: nl_oh,
        overhead_kspc: learn_oh,
        overhead_kspc_delta: learn_oh - nl_oh,
        intervention_rate: if eval_turns > 0 { learn_pass.intervened_turns as f64 / n_eval } else { 0.0 },
        nolearn_failed_corrections: nl_pass.failed_corrections,
        learn_failed_corrections: learn_pass.failed_corrections,
        in_stream_trap_hijacks: learn_pass.in_stream_trap_hijacks,
        adversarial_hijacks,
        general_holdout_n10,
        probe_mutation_errs,
        commit_verify_errs: nl_pass.commit_verify_errs + learn_pass.commit_verify_errs,
        final_store_habits: summary.habit_count,
        final_store_bigrams: summary.bigram_count,
        final_store_entities: summary.personal_entity_count,
        final_store_commit_tick: summary.commit_tick,
        holdout_paired,
        amend_summary: (args.persona == Persona::Amend).then_some(learn_pass.amend_stats),
    };

    if let Some(ref rec_path) = args.record_path {
        if let Some(parent) = rec_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            let _ = fs::create_dir_all(parent);
        }
        let line = serde_json::to_string(&report).unwrap();
        if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(rec_path) {
            let _ = writeln!(f, "{line}");
        }
    }
    if args.json_output {
        println!("{}", serde_json::to_string_pretty(&report).unwrap());
    } else {
        print_human(&report);
    }

    let mut failures = Vec::new();
    if report.probe_mutation_errs > 0 {
        failures.push(format!("read-only probe mutated UserStore: {}", report.probe_mutation_errs));
    }
    if report.commit_verify_errs > 0 {
        failures.push(format!("commit verification mismatches: {}", report.commit_verify_errs));
    }
    if report.stream_evaluated == 0 {
        failures.push("stream yielded 0 encodable turns".to_string());
    }
    if empty_holdout {
        failures.push("holdout corpus yielded 0 encodable cases".to_string());
    }
    if report.release_gated {
        if report.adversarial_hijacks > 0 {
            failures.push(format!("adversarial hijacks: {}", report.adversarial_hijacks));
        }
        if report.in_stream_trap_hijacks > 0 {
            failures.push(format!("in-stream trap hijacks: {}", report.in_stream_trap_hijacks));
        }
        if report.general_holdout_n10 > 1 {
            failures.push(format!("general holdout n10 exceeded: {} > 1", report.general_holdout_n10));
        }
    }
    if !failures.is_empty() {
        for f in failures {
            eprintln!("GATE FAILED: {f}");
        }
        return Ok(ExitCode::FAILURE);
    }
    Ok(ExitCode::SUCCESS)
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
