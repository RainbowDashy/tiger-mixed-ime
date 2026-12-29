#![forbid(unsafe_code)]

mod bench_common;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use bench_common::{
    char_to_action, encode_selective_aux, encode_sentence, filter_full_candidates,
    normalize_target_sentence, parse_corpus_bytes, strip_spaces, wilson_95_ci, ArgCursor,
    CodeMode, Rng64, SentenceCase,
};
use serde::{Deserialize, Serialize};
use tiger_core::learning::is_symmetry_only_diff;
use tiger_core::{Engine, Session};
use tiger_store::MOHU_ZRM_CODE_PREFIX;
use tiger_types::{AmendPhase, DecodeConfig, InputScheme, KeyAction, SessionSnapshot, SpanKind};

const MAX_SEARCH_PAGES: usize = 2;

/// Explicit audited exemption entry for a verified context-free symmetry tie on a general holdout.
/// Automatic `is_symmetry_only_diff` exemption is strictly forbidden (B9); any exemption must be
/// individually reviewed with corpus/expected/got evidence and documented here.
#[derive(Debug, Clone, Copy)]
struct ReviewedTieExemption {
    corpus_suffix: &'static str,
    expected_norm: &'static str,
    postlearn_norm: &'static str,
    #[allow(dead_code)]
    justification: &'static str,
}

const REVIEWED_CONTEXT_FREE_TIE_EXEMPTIONS: &[ReviewedTieExemption] = &[];

fn is_reviewed_holdout_exemption(corpus: &str, expected_alts: &[String], postlearn_cmp: &str) -> bool {
    REVIEWED_CONTEXT_FREE_TIE_EXEMPTIONS.iter().any(|ex| {
        corpus.ends_with(ex.corpus_suffix)
            && ex.postlearn_norm == postlearn_cmp
            && expected_alts
                .iter()
                .any(|alt| strip_spaces(&normalize_target_sentence(alt)) == ex.expected_norm)
    })
}

/// Pure safe Rust SHA-256 hex digest (FIPS 180-4) for recording locked stream provenance (M8).
fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(((data.len() + 9 + 63) / 64) * 64);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (hv, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *hv = hv.wrapping_add(delta);
        }
    }
    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write as _;
        let _ = write!(out, "{word:08x}");
    }
    out
}

#[derive(Debug, Clone, Deserialize)]
struct HoldoutManifestEntry {
    id: String,
    #[allow(dead_code)]
    path: String,
    sha256: String,
    is_adversarial: bool,
    expected_cases: usize,
    #[serde(default)]
    max_skipped: usize,
    #[allow(dead_code)]
    description: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct StreamManifestEntry {
    id: String,
    #[allow(dead_code)]
    path: String,
    role: String,
    sha256: String,
    #[serde(default)]
    required_holdout_ids: Vec<String>,
    #[allow(dead_code)]
    description: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct StreamManifest {
    schema_version: u32,
    streams: Vec<StreamManifestEntry>,
    #[serde(default)]
    holdouts: Vec<HoldoutManifestEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ResolvedStreamIdentity {
    role: String,
    manifest_id: Option<String>,
    manifest_verified: bool,
    manifest_path: Option<String>,
    required_holdout_ids: Vec<String>,
}

fn load_stream_manifest(path: &Path) -> Result<StreamManifest, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed reading stream manifest {}: {e}", path.display()))?;
    let manifest: StreamManifest = serde_json::from_str(&raw)
        .map_err(|e| format!("failed parsing stream manifest {}: {e}", path.display()))?;
    if !(1..=2).contains(&manifest.schema_version) {
        return Err(format!(
            "unsupported stream manifest schema_version {} in {} (expected 1 or 2)",
            manifest.schema_version,
            path.display()
        ));
    }
    let valid_sha = |s: &str| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit());
    for entry in &manifest.streams {
        if !valid_sha(&entry.sha256) {
            return Err(format!(
                "invalid sha256 '{}' for stream '{}' in {} (expected 64 hex chars)",
                entry.sha256,
                entry.id,
                path.display()
            ));
        }
    }
    for entry in &manifest.holdouts {
        if !valid_sha(&entry.sha256) {
            return Err(format!(
                "invalid sha256 '{}' for holdout '{}' in {} (expected 64 hex chars)",
                entry.sha256,
                entry.id,
                path.display()
            ));
        }
    }
    Ok(manifest)
}

/// M9/M5: Resolve stream identity strictly from its verified SHA-256 digest in a versioned manifest.
/// Filenames NEVER grant `eval_locked` status; any unrecognized digest is classified as `custom`.
fn resolve_stream_identity(
    stream_sha256: &str,
    manifest_opt: Option<(&Path, &StreamManifest)>,
) -> ResolvedStreamIdentity {
    if let Some((mpath, manifest)) = manifest_opt {
        let mpath_str = Some(mpath.display().to_string());
        if let Some(entry) = manifest
            .streams
            .iter()
            .find(|e| e.sha256.eq_ignore_ascii_case(stream_sha256))
        {
            return ResolvedStreamIdentity {
                role: entry.role.clone(),
                manifest_id: Some(entry.id.clone()),
                manifest_verified: true,
                manifest_path: mpath_str,
                required_holdout_ids: entry.required_holdout_ids.clone(),
            };
        }
        return ResolvedStreamIdentity {
            role: "custom".to_string(),
            manifest_id: None,
            manifest_verified: false,
            manifest_path: mpath_str,
            required_holdout_ids: Vec::new(),
        };
    }
    ResolvedStreamIdentity {
        role: "custom".to_string(),
        manifest_id: None,
        manifest_verified: false,
        manifest_path: None,
        required_holdout_ids: Vec::new(),
    }
}

/// M5: Evaluate manifest-pinned holdout coverage, duplicate detection, and skip limits before
/// certifying `acceptance_suite_complete`.
fn evaluate_acceptance_holdout_coverage(
    release_gated: bool,
    stream_identity: &ResolvedStreamIdentity,
    check_prefix_reuse: bool,
    learning_waterfall: bool,
    manifest_opt: Option<&StreamManifest>,
    holdouts: &[HoldoutPairedSummary],
) -> (bool, Vec<String>) {
    let mut issues: Vec<String> = Vec::new();
    let mut seen_sha: HashSet<String> = HashSet::new();
    let mut seen_ids: HashSet<String> = HashSet::new();
    for h in holdouts {
        let sha_lc = h.sha256.to_ascii_lowercase();
        if !seen_sha.insert(sha_lc) {
            issues.push(format!("duplicate holdout corpus digest for '{}'", h.corpus));
        }
        if let Some(ref id) = h.manifest_id {
            if !seen_ids.insert(id.clone()) {
                issues.push(format!("duplicate manifest holdout id '{id}'"));
            }
        }
        if let Some(manifest) = manifest_opt {
            if let Some(ref id) = h.manifest_id {
                if let Some(entry) = manifest.holdouts.iter().find(|e| e.id == *id) {
                    if h.evaluated + h.skipped != entry.expected_cases {
                        issues.push(format!(
                            "holdout '{id}' case count {} != expected {}",
                            h.evaluated + h.skipped,
                            entry.expected_cases
                        ));
                    }
                    if h.skipped > entry.max_skipped {
                        issues.push(format!(
                            "holdout '{id}' skipped {} > max_skipped {}",
                            h.skipped, entry.max_skipped
                        ));
                    }
                    if h.evaluated == 0 {
                        issues.push(format!("holdout '{id}' evaluated 0 cases"));
                    }
                }
            }
        }
    }

    if !release_gated {
        issues.push("run is not release_gated".to_string());
    }
    if !(stream_identity.manifest_verified && stream_identity.role == "eval_locked") {
        issues.push("stream is not a manifest-verified eval_locked corpus".to_string());
    }
    if !check_prefix_reuse {
        issues.push("--check-prefix-reuse not enabled".to_string());
    }
    if !learning_waterfall {
        issues.push("--learning-waterfall not enabled".to_string());
    }
    if stream_identity.required_holdout_ids.is_empty() {
        issues.push("manifest stream entry does not pin required_holdout_ids".to_string());
    } else {
        for req_id in &stream_identity.required_holdout_ids {
            match holdouts
                .iter()
                .find(|h| h.manifest_verified && h.manifest_id.as_deref() == Some(req_id.as_str()))
            {
                None => issues.push(format!("missing required manifest holdout '{req_id}'")),
                Some(h) if h.evaluated == 0 => {
                    issues.push(format!("required holdout '{req_id}' evaluated 0 cases"))
                }
                Some(_) => {}
            }
        }
    }
    let has_verified_general = holdouts
        .iter()
        .any(|h| h.manifest_verified && !h.is_adversarial && h.evaluated > 0);
    let has_verified_adv = holdouts
        .iter()
        .any(|h| h.manifest_verified && h.is_adversarial && h.evaluated > 0);
    if !has_verified_general {
        issues.push("no manifest-verified general holdout evaluated".to_string());
    }
    if !has_verified_adv {
        issues.push("no manifest-verified adversarial holdout evaluated".to_string());
    }
    (issues.is_empty(), issues)
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct JointCompletionStats {
    joint_eligible_turns: usize,
    nolearn_only_eligible_turns: usize,
    learn_only_eligible_turns: usize,
    nolearn_completion_rate: Option<f64>,
    learn_completion_rate: Option<f64>,
    completion_rate_non_regressing: Option<bool>,
}

/// M6: Compute comparative completion rates strictly over the jointly eligible turn intersection
/// (`nl_elig[i] && learn_elig[i]`), reporting unmatched eligibility separately and returning
/// `None` when the intersection is empty.
fn compute_joint_completion_stats(
    nl_elig: &[bool],
    nl_comp: &[bool],
    learn_elig: &[bool],
    learn_comp: &[bool],
) -> JointCompletionStats {
    let n = nl_elig.len().min(nl_comp.len()).min(learn_elig.len()).min(learn_comp.len());
    let (mut joint_elig, mut nl_only, mut learn_only) = (0usize, 0usize, 0usize);
    let (mut nl_hit, mut learn_hit) = (0usize, 0usize);
    for i in 0..n {
        match (nl_elig[i], learn_elig[i]) {
            (true, true) => {
                joint_elig += 1;
                if nl_comp[i] {
                    nl_hit += 1;
                }
                if learn_comp[i] {
                    learn_hit += 1;
                }
            }
            (true, false) => nl_only += 1,
            (false, true) => learn_only += 1,
            (false, false) => {}
        }
    }
    if joint_elig == 0 {
        JointCompletionStats {
            joint_eligible_turns: 0,
            nolearn_only_eligible_turns: nl_only,
            learn_only_eligible_turns: learn_only,
            nolearn_completion_rate: None,
            learn_completion_rate: None,
            completion_rate_non_regressing: None,
        }
    } else {
        let d = joint_elig as f64;
        JointCompletionStats {
            joint_eligible_turns: joint_elig,
            nolearn_only_eligible_turns: nl_only,
            learn_only_eligible_turns: learn_only,
            nolearn_completion_rate: Some(nl_hit as f64 / d),
            learn_completion_rate: Some(learn_hit as f64 / d),
            completion_rate_non_regressing: Some(learn_hit >= nl_hit),
        }
    }
}

/// M8: Return the trailing `max_chars` characters of `s` without allocating.
#[inline]
fn history_tail_chars(s: &str, max_chars: usize) -> &str {
    let total = s.chars().count();
    if total <= max_chars {
        s
    } else {
        let byte_start = s
            .char_indices()
            .nth(total - max_chars)
            .map_or(0, |(b, _)| b);
        &s[byte_start..]
    }
}

static TEMP_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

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
    manifest_path: Option<PathBuf>,
    require_locked_eval: bool,
    holdout_paths: Vec<PathBuf>,
    persona: Persona,
    noise_keep_rate: f64,
    exploratory_noise: bool,
    seed: u64,
    learning_waterfall: bool,
    check_prefix_reuse: bool,
    record_path: Option<PathBuf>,
    tag: Option<String>,
    json_output: bool,
    show_help: bool,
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
        let mut manifest_path = None;
        let mut require_locked_eval = false;
        let mut holdout_paths = Vec::new();
        let mut persona = Persona::Aux;
        let mut noise_keep_rate = 0.0_f64;
        let mut exploratory_noise = false;
        let mut seed = 20261204u64;
        let mut learning_waterfall = false;
        let mut check_prefix_reuse = false;
        let mut record_path = None;
        let mut tag = None;
        let mut json_output = false;
        let mut show_help = false;

        let mut cur = ArgCursor::new(iter);
        while let Some(flag) = cur.next_flag() {
            match flag {
                "-h" | "--help" => {
                    show_help = true;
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
                "--manifest" => manifest_path = Some(cur.path("--manifest")?),
                "--require-locked-eval" => require_locked_eval = true,
                "--holdout" => holdout_paths.push(cur.path("--holdout")?),
                "--persona" => persona = Persona::parse(cur.val("--persona")?)?,
                "--noise-keep-rate" => {
                    let v: f64 = cur.parse_val("--noise-keep-rate")?;
                    if !(0.0..=1.0).contains(&v) || !v.is_finite() {
                        return Err("--noise-keep-rate must be in [0.0, 1.0]".to_string());
                    }
                    noise_keep_rate = v;
                }
                "--exploratory-noise" => exploratory_noise = true,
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
            manifest_path,
            require_locked_eval,
            holdout_paths,
            persona,
            noise_keep_rate,
            exploratory_noise,
            seed,
            learning_waterfall,
            check_prefix_reuse,
            record_path,
            tag,
            json_output,
            show_help,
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
  --manifest <path>        Pinned SHA-256 stream manifest JSON (auto-detects manifest.json next to stream)\n\
  --require-locked-eval    Fail gate unless --stream SHA-256 matches a manifest entry with role=eval_locked\n\
  --holdout <path>         Post-learn paired holdout corpus (repeatable; must be disjoint from --stream)\n\
  --persona <mode>         User simulation persona: select | aux | amend\n\
  --noise-keep-rate <f64>  Probability of un-reverted mis-click on normal turns in [0, 1]\n\
  --exploratory-noise      Mark run as exploratory (release_gated=false); relaxes hijack/n10 exit gates only\n\
  --seed <S>               Deterministic PRNG seed (default: 20261204)\n\
  --learning-waterfall     Attribute Top-1 misses into the 8 learning-state waterfall buckets\n\
  --check-prefix-reuse     Assert incremental PrefixReuse vs cold decode strict <1e-9 parity on all typing phases\n\
  --record <path>          Append JSON summary line to a JSONL ledger\n\
  --tag <label>            Optional label stored in --record output\n\
  --json                   Print full report as JSON\n\
  -h, --help               Show this help message"
    );
}

/// M9: Parse stream turns from the EXACT byte slice hashed for provenance (zero TOCTOU).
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
        let stream_id = cols[0].trim().to_string();
        let turn_kind = TurnKind::parse(cols[1].trim())
            .map_err(|e| format!("{}:{}: {e}", source_label.display(), idx + 1))?;
        let session_op = SessionOp::parse(cols[2].trim())
            .map_err(|e| format!("{}:{}: {e}", source_label.display(), idx + 1))?;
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
    holdout_corpora: &[(PathBuf, String, Vec<SentenceCase>)],
    stream_path: &Path,
) -> Result<(), String> {
    let stream_norm: HashSet<String> = turns
        .iter()
        .map(|t| normalized_key(&t.target_text))
        .filter(|s| !s.is_empty())
        .collect();
    for (hp, _, cases) in holdout_corpora {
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

/// M5: Aggregate committed prefix delta (for embedded-space multi-segment inputs like `"Hello World"`)
/// together with the final active top-1 candidate text.
#[inline]
fn aggregate_decoded_text(committed_history: &str, hist_before_len: usize, active_top1: &str) -> String {
    let prefix = committed_history.get(hist_before_len..).unwrap_or("");
    let mut out = String::with_capacity(prefix.len() + active_top1.len());
    out.push_str(prefix);
    out.push_str(active_top1);
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParityPhase {
    Initial,
    Retype,
    Aux,
}

#[derive(Debug, Default, Clone, Serialize)]
struct PrefixReuseCoverage {
    initial_prefixes_checked: usize,
    initial_parity_errs: usize,
    retype_prefixes_checked: usize,
    retype_parity_errs: usize,
    aux_prefixes_checked: usize,
    aux_parity_errs: usize,
}

impl PrefixReuseCoverage {
    fn record(&mut self, phase: ParityPhase, ok: bool) {
        match phase {
            ParityPhase::Initial => {
                self.initial_prefixes_checked += 1;
                if !ok {
                    self.initial_parity_errs += 1;
                }
            }
            ParityPhase::Retype => {
                self.retype_prefixes_checked += 1;
                if !ok {
                    self.retype_parity_errs += 1;
                }
            }
            ParityPhase::Aux => {
                self.aux_prefixes_checked += 1;
                if !ok {
                    self.aux_parity_errs += 1;
                }
            }
        }
    }

    fn total_errs(&self) -> usize {
        self.initial_parity_errs + self.retype_parity_errs + self.aux_parity_errs
    }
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

/// M5 + B7: Probe stamp tracks scoring revision, commit tick, AND reverse-lookup notebook count.
#[inline]
fn store_probe_stamp(engine: &Engine) -> ((u64, u64), u64, usize) {
    let store = engine.user_store();
    (store.scoring_revision(), store.commit_tick(), store.summary().notebook_count)
}

/// M5: Strict `< 1e-9` parity audit across the COMPLETE pre-pagination post-rerank candidate list
/// `(text, consumed_keys, final_score)` covering all ranks (1..=32+), not only visible page 0.
fn check_candidate_audit_parity(
    prefix_keys: &str,
    stage2_ran: bool,
    inc_audit: &[(String, usize, f64)],
    cold_audit: &[(String, usize, f64)],
    neural_summary: &mut NeuralParitySummary,
) -> bool {
    const STRICT_TOL: f64 = 1e-9;

    if inc_audit.len() != cold_audit.len() {
        if env::var_os("TIGER_DEBUG_PARITY").is_some() {
            eprintln!(
                "PARITY AUDIT LEN MISMATCH prefix='{prefix_keys}' stage2={stage2_ran} inc={} cold={}",
                inc_audit.len(),
                cold_audit.len()
            );
        }
        return false;
    }

    if stage2_ran {
        neural_summary.stage2_prefixes_checked += 1;
    }
    let mut prefix_had_neural_fp_drift = false;
    let mut ok = true;
    for (i, ((a_text, a_keys, a_score), (b_text, b_keys, b_score))) in
        inc_audit.iter().zip(cold_audit).enumerate()
    {
        if a_text != b_text || a_keys != b_keys || !a_score.is_finite() || !b_score.is_finite() {
            ok = false;
            if env::var_os("TIGER_DEBUG_PARITY").is_some() {
                eprintln!(
                    "PARITY AUDIT IDENTITY/FINITE MISMATCH prefix='{prefix_keys}' rank={} stage2={stage2_ran} inc=({}, {}, {:.12}) cold=({}, {}, {:.12})",
                    i + 1, a_text, a_keys, a_score, b_text, b_keys, b_score
                );
            }
            break;
        }
        let diff = (a_score - b_score).abs();
        if stage2_ran {
            if diff > neural_summary.stage2_max_abs_diff {
                neural_summary.stage2_max_abs_diff = diff;
            }
            if diff >= STRICT_TOL {
                prefix_had_neural_fp_drift = true;
                if neural_summary.drift_samples.len() < 10 {
                    neural_summary.drift_samples.push(NeuralFpDriftSample {
                        prefix: prefix_keys.to_string(),
                        rank: i + 1,
                        text: a_text.clone(),
                        inc_score: *a_score,
                        cold_score: *b_score,
                        abs_diff: diff,
                        stage2_ran: true,
                    });
                }
            }
        }
        if !diff.is_finite() || diff >= STRICT_TOL {
            ok = false;
            if env::var_os("TIGER_DEBUG_PARITY").is_some() {
                eprintln!(
                    "PARITY STRICT 1e-9 MISMATCH prefix='{prefix_keys}' rank={} stage2={stage2_ran} inc=({}, {:.12}) cold=({}, {:.12}) diff={:.3e}",
                    i + 1, a_text, a_score, b_text, b_score, diff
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
    const HIST_KEEP_CHARS: usize = 128;

    let stamp_before = store_probe_stamp(engine);
    let mut cold = Session::new_readonly(cfg.clone());
    if !left_ctx.is_empty() {
        cold.seed_history_exact(left_ctx);
    }
    // M8: Derive cold byte offset from the ACTUAL seeded history (which caps at 128 chars)
    // and compare per-session committed deltas + 128-char history tails so >128-char continuous
    // sessions never produce false PrefixReuse failures.
    let inc_hist_before_len = left_ctx.len();
    let cold_hist_before_len = cold.committed_history().len();
    let cold_snap = cold.handle_sequence_fast(engine, prefix_keys);
    if store_probe_stamp(engine) != stamp_before {
        *probe_mutation_errs += 1;
    }

    let inc_commit_delta = inc_snap.committed_history.get(inc_hist_before_len..);
    let cold_commit_delta = cold_snap.committed_history.get(cold_hist_before_len..);
    let hist_tail_eq = history_tail_chars(&inc_snap.committed_history, HIST_KEEP_CHARS)
        == history_tail_chars(&cold_snap.committed_history, HIST_KEEP_CHARS);

    let (inc_stage2, _, _) = inc_session.last_step_telemetry();
    let (cold_stage2, _, _) = cold.last_step_telemetry();
    if inc_stage2 != cold_stage2
        || inc_commit_delta.is_none()
        || inc_commit_delta != cold_commit_delta
        || !hist_tail_eq
        || inc_snap.active_key_count != cold_snap.active_key_count
        || inc_snap.total_pages != cold_snap.total_pages
        || inc_snap.candidates.len() != cold_snap.candidates.len()
    {
        if env::var_os("TIGER_DEBUG_PARITY").is_some() {
            eprintln!(
                "PARITY META MISMATCH prefix='{prefix_keys}' stage2=({inc_stage2},{cold_stage2}) ctx_len={} delta_eq={} tail_eq={} inc=({},{},{}) cold=({},{},{})",
                left_ctx.chars().count(),
                inc_commit_delta == cold_commit_delta,
                hist_tail_eq,
                inc_snap.active_key_count, inc_snap.total_pages, inc_snap.candidates.len(),
                cold_snap.active_key_count, cold_snap.total_pages, cold_snap.candidates.len(),
            );
        }
        return false;
    }

    // B8: Enforce strict `< 1e-9` parity on COMPLETE pre-rerank Stage-1 scores (`stage1_score`,
    // `pure_lm1_score`, `user_score`, and `s_chan_and_seg = (stage1_score - user_score) - pure_lm1_score`),
    // rejecting non-finite values explicitly.
    let inc_telem = engine.session_step_telemetry(inc_session);
    let cold_telem = engine.session_step_telemetry(&cold);
    let inc_s1 = &inc_telem.candidate_stage1_scores;
    let cold_s1 = &cold_telem.candidate_stage1_scores;
    let inc_ortho = &inc_telem.candidate_orthogonal_scores;
    let cold_ortho = &cold_telem.candidate_orthogonal_scores;
    if inc_s1.len() != cold_s1.len()
        || inc_ortho.len() != cold_ortho.len()
        || inc_s1.len() != inc_ortho.len()
        || inc_s1
            .iter()
            .zip(cold_s1)
            .zip(inc_ortho.iter().zip(cold_ortho))
            .any(|((&s1_a, &s1_b), (&(l1, u1), &(l2, u2)))| {
                if !s1_a.is_finite()
                    || !s1_b.is_finite()
                    || !l1.is_finite()
                    || !l2.is_finite()
                    || !u1.is_finite()
                    || !u2.is_finite()
                {
                    return true;
                }
                let chan_a = (s1_a - u1) - l1;
                let chan_b = (s1_b - u2) - l2;
                !chan_a.is_finite()
                    || !chan_b.is_finite()
                    || (s1_a - s1_b).abs() >= STRICT_TOL
                    || (l1 - l2).abs() >= STRICT_TOL
                    || (u1 - u2).abs() >= STRICT_TOL
                    || (chan_a - chan_b).abs() >= STRICT_TOL
            })
    {
        if env::var_os("TIGER_DEBUG_PARITY").is_some() {
            eprintln!(
                "PARITY STAGE1 COMPLETE MISMATCH prefix='{prefix_keys}' s1_lens=({},{}) ortho_lens=({},{})",
                inc_s1.len(),
                cold_s1.len(),
                inc_ortho.len(),
                cold_ortho.len()
            );
        }
        return false;
    }

    // M5: Compare the COMPLETE pre-pagination post-rerank candidate list (`candidate_final_audit`),
    // ensuring ranks 9..=32+ are audited identically to page 0.
    let inc_audit = &inc_telem.candidate_final_audit;
    let cold_audit = &cold_telem.candidate_final_audit;
    if inc_audit.len() < inc_snap.candidates.len() || cold_audit.len() < cold_snap.candidates.len() {
        return false;
    }
    if !check_candidate_audit_parity(prefix_keys, inc_stage2, inc_audit, cold_audit, neural_summary) {
        return false;
    }

    // Cross-check visible page-0 snapshot matches cold page-0 snapshot as well.
    for (a, b) in inc_snap.candidates.iter().zip(&cold_snap.candidates) {
        if a.text != b.text
            || a.consumed_keys != b.consumed_keys
            || !a.score.is_finite()
            || !b.score.is_finite()
            || (a.score - b.score).abs() >= STRICT_TOL
        {
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn type_sequence_with_parity(
    session: &mut Session,
    engine: &Engine,
    cfg: &DecodeConfig,
    left_ctx: &str,
    keys: &str,
    phase: ParityPhase,
    check_prefix_reuse: bool,
    coverage: &mut PrefixReuseCoverage,
    neural_summary: &mut NeuralParitySummary,
    probe_mutation_errs: &mut usize,
) -> SessionSnapshot {
    let mut snap = session.snapshot(engine);
    for (byte_idx, ch) in keys.char_indices() {
        snap = session.handle_key(engine, char_to_action(ch));
        if check_prefix_reuse {
            let prefix = &keys[..byte_idx + ch.len_utf8()];
            let ok = check_prefix_reuse_parity(
                engine,
                cfg,
                left_ctx,
                prefix,
                session,
                &snap,
                neural_summary,
                probe_mutation_errs,
            );
            coverage.record(phase, ok);
        }
    }
    snap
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

fn verify_committed_history_matches(snap: &SessionSnapshot, hist_before_len: usize, expected_cmp: &str) -> bool {
    snap.committed_history
        .get(hist_before_len..)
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

/// Run a strictly read-only matched-context NOLEARN counterfactual decode at `left_ctx` (R-M7/R-M9/M5/M8).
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
    // M8: Derive byte offset from the ACTUAL seeded history (which caps at 128 chars).
    let hist_before_len = cold.committed_history().len();
    let snap = cold.handle_sequence_fast(engine, keys);
    if store_probe_stamp(engine) != stamp_before {
        *probe_mutation_errs += 1;
    }
    let full = filter_full_candidates(&snap.candidates, snap.active_key_count);
    let active_top1 = full.first().map(|c| c.text.as_str()).unwrap_or("");
    let agg = aggregate_decoded_text(&snap.committed_history, hist_before_len, active_top1);
    strip_spaces(&agg) == target_cmp
}

/// Run a strictly read-only draft-disabled counterfactual at `left_ctx` for causal draft attribution (R-M10/M5/M8).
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
    // M8: Derive byte offset from the ACTUAL seeded history (which caps at 128 chars).
    let hist_before_len = cold.committed_history().len();
    let snap = cold.handle_sequence_fast(engine, keys);
    if store_probe_stamp(engine) != stamp_before {
        *probe_mutation_errs += 1;
    }
    let full = filter_full_candidates(&snap.candidates, snap.active_key_count);
    let active_top1 = full.first().map(|c| c.text.as_str()).unwrap_or("");
    let agg = aggregate_decoded_text(&snap.committed_history, hist_before_len, active_top1);
    strip_spaces(&agg) == target_cmp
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

fn bootstrap_ratio_ci_95(pairs: &[(usize, usize)], seed: u64) -> Option<(f64, f64)> {
    let n = pairs.len();
    if n == 0 {
        return None;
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
    Some((samples[25], samples[975]))
}

/// M6: Paired turn-level ratio statistics and 95% bootstrap CI computed on the EXACT SAME
/// jointly valid turn population, returning `None` (never a synthetic `(0.0, 0.0)`) when 0 paired turns exist.
#[derive(Debug, Clone, Copy)]
struct PairedRatioStats {
    paired_turns: usize,
    learn_ratio: Option<f64>,
    nolearn_ratio: Option<f64>,
    delta: Option<f64>,
    delta_ci95: Option<(f64, f64)>,
}

fn paired_ratio_stats_and_ci_95(
    learn_pairs: &[Option<(usize, usize)>],
    nolearn_pairs: &[Option<(usize, usize)>],
    seed: u64,
) -> PairedRatioStats {
    let paired: Vec<(usize, usize, usize)> = learn_pairs
        .iter()
        .zip(nolearn_pairs)
        .filter_map(|(l, nl)| match (*l, *nl) {
            (Some((lo, ld)), Some((nlo, nld))) if ld > 0 && ld == nld => Some((lo, nlo, ld)),
            _ => None,
        })
        .collect();
    let n = paired.len();
    if n == 0 {
        return PairedRatioStats {
            paired_turns: 0,
            learn_ratio: None,
            nolearn_ratio: None,
            delta: None,
            delta_ci95: None,
        };
    }
    let (mut l_tot, mut nl_tot, mut den_tot) = (0usize, 0usize, 0usize);
    for &(lo, nlo, d) in &paired {
        l_tot += lo;
        nl_tot += nlo;
        den_tot += d;
    }
    let learn_ratio = l_tot as f64 / den_tot as f64;
    let nolearn_ratio = nl_tot as f64 / den_tot as f64;
    let delta = learn_ratio - nolearn_ratio;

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
        samples.push((l_num as f64 - nl_num as f64) / den as f64);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    PairedRatioStats {
        paired_turns: n,
        learn_ratio: Some(learn_ratio),
        nolearn_ratio: Some(nolearn_ratio),
        delta: Some(delta),
        delta_ci95: Some((samples[25], samples[975])),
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
struct HoldoutPairedSummary {
    corpus: String,
    manifest_id: Option<String>,
    manifest_verified: bool,
    sha256: String,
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

#[derive(Debug, Clone, Serialize)]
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

#[derive(Debug, Clone, Serialize)]
struct AmendBenchSummary {
    amend_turns_attempted: usize,
    amend_turns_resolved: usize,
    amend_aux1_pins: usize,
    amend_aux2_pins: usize,
    amend_locked_pins: usize,
    zero_false_write_ok: bool,
    single_tick_invariant_ok: bool,
    commit_undo_parity_ok: bool,
    jx_ni_guard_ok: bool,
    amend_retention_ok: bool,
}

impl AmendBenchSummary {
    fn all_invariants_ok(&self) -> bool {
        self.zero_false_write_ok
            && self.single_tick_invariant_ok
            && self.commit_undo_parity_ok
            && self.jx_ni_guard_ok
            && self.amend_retention_ok
    }
}

fn lookup_aux_tail(engine: &Engine, ch: char, bare_raw: &str, scheme: InputScheme) -> Option<String> {
    if bare_raw.is_empty() || bare_raw.len() >= 4 || !bare_raw.bytes().all(|b| b.is_ascii_lowercase()) {
        return None;
    }
    let info = engine.lookup_chars_for_scheme(&ch.to_string(), true, scheme);
    let codes = &info.first()?.codes;
    codes
        .iter()
        .filter(|b| b.tier != SpanKind::Single1 && b.code.len() > bare_raw.len() && b.code.starts_with(bare_raw))
        .max_by_key(|b| b.code.len())
        .map(|b| b.code[bare_raw.len()..].to_string())
}

#[derive(Debug, Clone)]
struct AmendTurnOutcome {
    snap: SessionSnapshot,
    actions_spent: usize,
    resolved: bool,
    aux1_pins: usize,
    aux2_pins: usize,
    locked_pins: usize,
}

fn is_single_cjk_char(s: &str) -> Option<char> {
    let mut it = s.chars();
    let ch = it.next()?;
    if it.next().is_some() {
        return None;
    }
    bench_common::is_cjk(ch).then_some(ch)
}

fn is_in_amend_phase(snap: &SessionSnapshot) -> bool {
    snap.amend_ui
        .as_ref()
        .is_some_and(|u| u.phase != AmendPhase::Normal)
}

fn ensure_normal_phase(session: &mut Session, engine: &Engine, mut snap: SessionSnapshot, actions: &mut usize) -> SessionSnapshot {
    let mut guard = 0usize;
    while is_in_amend_phase(&snap) && guard < 4 {
        snap = session.handle_key(engine, KeyAction::Escape);
        *actions += 1;
        guard += 1;
    }
    snap
}

/// Simulate a Wave-2 smart-amend user repairing mismatched CJK spans in-place via
/// `Tab + aux1 / aux2` (with `Left/Right` `LockedFocus` fallback) before committing with `Space`.
fn attempt_smart_amend_in_preedit(
    session: &mut Session,
    engine: &Engine,
    initial_snap: SessionSnapshot,
    active_target_cmp: &str,
    scheme: InputScheme,
) -> AmendTurnOutcome {
    let mut snap = initial_snap;
    let mut actions_spent = 0usize;
    let (mut aux1_pins, mut aux2_pins, mut locked_pins) = (0usize, 0usize, 0usize);
    let target_cjk: Vec<char> = active_target_cmp.chars().filter(|&c| bench_common::is_cjk(c)).collect();

    for _round in 0..4 {
        let Some(top1) = filter_full_candidates(&snap.candidates, snap.active_key_count).into_iter().next().cloned() else {
            break;
        };
        if strip_spaces(&top1.text) == active_target_cmp {
            return AmendTurnOutcome { snap, actions_spent, resolved: true, aux1_pins, aux2_pins, locked_pins };
        }
        let span_cjk: Vec<(usize, char, String)> = top1
            .spans
            .iter()
            .enumerate()
            .filter_map(|(i, sp)| {
                let ch = is_single_cjk_char(&sp.surface)?;
                if (2..=4).contains(&sp.raw_code.len()) && sp.raw_code.bytes().all(|b| b.is_ascii_lowercase()) {
                    Some((i, ch, sp.raw_code.clone()))
                } else {
                    None
                }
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

        let mut span_fixed = false;
        let aux_tail = lookup_aux_tail(engine, expected_ch, &bare_raw, scheme);

        // Path 1: Global `Tab` + `aux1` / `aux2` teleportation.
        if let Some(ref aux) = aux_tail {
            let aux_chars: Vec<char> = aux.chars().collect();
            snap = session.handle_key(engine, KeyAction::Tab);
            actions_spent += 1;
            if snap.amend_ui.as_ref().is_some_and(|u| u.phase == AmendPhase::SlotEmpty) {
                snap = session.handle_key(engine, KeyAction::Char { ch: aux_chars[0] });
                actions_spent += 1;
                if snap.amend_ui.as_ref().is_some_and(|u| u.phase == AmendPhase::CapsuleAux1) {
                    let exact_idx = snap.candidates.iter().position(|c| strip_spaces(&c.text) == active_target_cmp);
                    let char_idx = snap.candidates.iter().position(|c| {
                        c.spans.get(span_idx).is_some_and(|s| s.surface == expected_str)
                    });
                    if let Some(ci) = exact_idx.or(if aux_chars.len() == 1 { char_idx } else { None }) {
                        snap = session.handle_key(engine, KeyAction::SelectCandidate { index: ci + 1 });
                        actions_spent += 1;
                        aux1_pins += 1;
                        span_fixed = true;
                    } else if aux_chars.len() >= 2 {
                        snap = session.handle_key(engine, KeyAction::Char { ch: aux_chars[1] });
                        actions_spent += 1;
                        let phase = snap.amend_ui.as_ref().map(|u| u.phase);
                        if phase == Some(AmendPhase::CapsuleAux2Hold) {
                            let hold_pick = snap
                                .candidates
                                .iter()
                                .position(|c| strip_spaces(&c.text) == active_target_cmp)
                                .or_else(|| {
                                    snap.candidates.iter().position(|c| {
                                        c.spans.get(span_idx).is_some_and(|s| s.surface == expected_str)
                                    })
                                });
                            if let Some(hi) = hold_pick {
                                snap = session.handle_key(engine, KeyAction::SelectCandidate { index: hi + 1 });
                                actions_spent += 1;
                                aux2_pins += 1;
                                span_fixed = true;
                            } else {
                                snap = ensure_normal_phase(session, engine, snap, &mut actions_spent);
                            }
                        } else if !is_in_amend_phase(&snap) {
                            let ok_after = snap
                                .candidates
                                .first()
                                .and_then(|c| c.spans.get(span_idx))
                                .is_some_and(|s| s.surface == expected_str);
                            if ok_after {
                                aux2_pins += 1;
                                span_fixed = true;
                            } else {
                                snap = session.handle_key(engine, KeyAction::Escape);
                                actions_spent += 1;
                            }
                        } else {
                            snap = ensure_normal_phase(session, engine, snap, &mut actions_spent);
                        }
                    } else if let Some(ci) = char_idx {
                        snap = session.handle_key(engine, KeyAction::SelectCandidate { index: ci + 1 });
                        actions_spent += 1;
                        aux1_pins += 1;
                        span_fixed = true;
                    } else {
                        snap = ensure_normal_phase(session, engine, snap, &mut actions_spent);
                    }
                } else {
                    snap = ensure_normal_phase(session, engine, snap, &mut actions_spent);
                }
            } else {
                snap = ensure_normal_phase(session, engine, snap, &mut actions_spent);
            }
        }

        // Path 2: `LockedFocus` (`Left`/`Right` + optional aux + digit pick) fallback.
        if !span_fixed {
            let _ = ensure_normal_phase(session, engine, snap, &mut actions_spent);
            snap = session.handle_key(engine, KeyAction::Left);
            actions_spent += 1;
            let mut steps = 0usize;
            while snap.amend_ui.as_ref().is_some_and(|u| u.phase == AmendPhase::LockedFocus)
                && snap.amend_ui.as_ref().and_then(|u| u.focus_span_index) != Some(span_idx)
                && steps < top1.spans.len() + 2
            {
                let cur_focus = snap.amend_ui.as_ref().and_then(|u| u.focus_span_index).unwrap_or(span_idx);
                let dir = if cur_focus > span_idx { KeyAction::Left } else { KeyAction::Right };
                snap = session.handle_key(engine, dir);
                actions_spent += 1;
                steps += 1;
            }
            if snap.amend_ui.as_ref().is_some_and(|u| {
                u.phase == AmendPhase::LockedFocus && u.focus_span_index == Some(span_idx)
            }) {
                if let Some(ref aux) = aux_tail {
                    for ch in aux.chars() {
                        if !snap.amend_ui.as_ref().is_some_and(|u| u.phase == AmendPhase::LockedFocus) {
                            break;
                        }
                        snap = session.handle_key(engine, KeyAction::Char { ch });
                        actions_spent += 1;
                    }
                }
                if !is_in_amend_phase(&snap) {
                    if snap
                        .candidates
                        .first()
                        .and_then(|c| c.spans.get(span_idx))
                        .is_some_and(|s| s.surface == expected_str)
                    {
                        locked_pins += 1;
                        span_fixed = true;
                    }
                } else {
                    for page in 0..MAX_SEARCH_PAGES {
                        if let Some(ci) = snap.candidates.iter().position(|c| c.text == expected_str) {
                            snap = session.handle_key(engine, KeyAction::SelectCandidate { index: ci + 1 });
                            actions_spent += 1;
                            locked_pins += 1;
                            span_fixed = true;
                            break;
                        }
                        if page + 1 >= MAX_SEARCH_PAGES || snap.page_index + 1 >= snap.total_pages {
                            break;
                        }
                        snap = session.handle_key(engine, KeyAction::PageNext);
                        actions_spent += 1;
                    }
                    if is_in_amend_phase(&snap) {
                        snap = ensure_normal_phase(session, engine, snap, &mut actions_spent);
                    }
                }
            } else {
                snap = ensure_normal_phase(session, engine, snap, &mut actions_spent);
            }
        }

        if !span_fixed {
            break;
        }
    }

    snap = ensure_normal_phase(session, engine, snap, &mut actions_spent);
    let resolved = filter_full_candidates(&snap.candidates, snap.active_key_count)
        .first()
        .is_some_and(|c| strip_spaces(&c.text) == active_target_cmp);
    AmendTurnOutcome { snap, actions_spent, resolved, aux1_pins, aux2_pins, locked_pins }
}

/// Wave-2 §5.4 closed-loop invariant suite executed on an isolated temporary SQLite store.
fn run_amend_invariants_suite(
    engine: &mut Engine,
    base_cfg: &DecodeConfig,
    scheme: InputScheme,
) -> AmendBenchSummary {
    let inv_dir = TempUserDir::new("amend_invariants").expect("create amend_invariants temp dir");
    let _ = engine.reopen_user_store(Some(&inv_dir.0));
    let mut cfg = base_cfg.clone();
    cfg.enable_user_learning = true;
    cfg.enable_smart_amend = true;
    cfg.enable_fast_phrases = false;
    cfg.input_scheme = scheme;

    let type_keys = |sess: &mut Session, eng: &Engine, s: &str| {
        let mut last = sess.snapshot(eng);
        for ch in s.chars() {
            last = sess.handle_key(eng, KeyAction::Char { ch });
        }
        last
    };

    // 1. Zero false write on Tab -> aux -> Esc and Tab -> aux -> Enter.
    let zero_false_write_ok = {
        let s0 = engine.user_store_summary();
        let (keys, aux) = match scheme {
            InputScheme::Tiger => ("kafa", 's'),
            InputScheme::MohuZrm => ("uvjc", 'd'),
        };
        let mut sess = Session::new(cfg.clone());
        let _ = type_keys(&mut sess, engine, keys);
        let _ = sess.handle_key(engine, KeyAction::Tab);
        let _ = sess.handle_key(engine, KeyAction::Char { ch: aux });
        let _ = sess.handle_key(engine, KeyAction::Escape);
        let _ = type_keys(&mut sess, engine, keys);
        let _ = sess.handle_key(engine, KeyAction::Tab);
        let _ = sess.handle_key(engine, KeyAction::Char { ch: aux });
        let _ = sess.handle_key(engine, KeyAction::Enter);
        let s1 = engine.user_store_summary();
        s0.commit_tick == s1.commit_tick
            && s0.habit_count == s1.habit_count
            && s0.bigram_count == s1.bigram_count
            && s0.personal_entity_count == s1.personal_entity_count
    };

    // 2. Single-tick invariant on multi-patch sentence commit (+1 tick exactly).
    let single_tick_invariant_ok = {
        let tick0 = engine.user_store_summary().commit_tick;
        let keys = match scheme { InputScheme::Tiger => "kafa", InputScheme::MohuZrm => "uvjc" };
        let mut sess = Session::new(cfg.clone());
        let _ = type_keys(&mut sess, engine, keys);
        let _ = sess.handle_key(engine, KeyAction::Left);
        let _ = sess.handle_key(engine, KeyAction::SelectCandidate { index: 1 });
        let _ = sess.handle_key(engine, KeyAction::Left);
        let _ = sess.handle_key(engine, KeyAction::Left);
        let _ = sess.handle_key(engine, KeyAction::SelectCandidate { index: 1 });
        let _ = sess.handle_key(engine, KeyAction::Space);
        let tick1 = engine.user_store_summary().commit_tick;
        tick1 == tick0 + 1
    };

    // 3. Commit-undo parity & genuine 3-way PendingRetype + Smart-Amend dedup on fresh stores:
    //    (a) multi-char entity amend commit -> Backspace × N restores ALL learning tables
    //        (habits, bigrams, personal_entities, negative_feedback, draft_phrases) identically;
    //    (b) commit a DIFFERENT baseline surface (`base_text != target`) -> Backspace × N (arms
    //        genuine `PendingRetype`) -> immediate retype + smart amend to `target` -> Space must
    //        produce exact single-write per-record parity (counts + weights + single tick) vs a
    //        clean single-amend control store (R2-P1-4).
    let commit_undo_parity_ok = {
        let undo_dir = TempUserDir::new("amend_undo_parity").expect("create amend_undo_parity temp dir");
        let _ = engine.reopen_user_store(Some(&undo_dir.0));
        let s0 = engine.user_store_summary();
        let sync0 = engine.user_store().export_sync_snapshot();
        let draft0 = engine.user_store().has_any_draft_phrases();
        let target = "林砚秋";
        let keys_opt = encode_sentence(engine, target, CodeMode::TwoCode, scheme);
        if let Some(keys) = keys_opt {
            let mut sess = Session::new(cfg.clone());
            let snap0 = type_keys(&mut sess, engine, &keys);
            let res = attempt_smart_amend_in_preedit(&mut sess, engine, snap0, target, scheme);
            let committed_snap = sess.handle_key(engine, KeyAction::Space);
            let n_chars = committed_snap.committed.as_deref().map_or(0, |s| s.chars().count());
            for _ in 0..n_chars {
                let _ = sess.handle_key(engine, KeyAction::Backspace);
            }
            let s1 = engine.user_store_summary();
            let sync1 = engine.user_store().export_sync_snapshot();
            let draft1 = engine.user_store().has_any_draft_phrases();
            let rollback_ok = res.resolved
                && n_chars == target.chars().count()
                && s0.habit_count == s1.habit_count
                && s0.bigram_count == s1.bigram_count
                && s0.personal_entity_count == s1.personal_entity_count
                && sync0.habits.len() == sync1.habits.len()
                && sync0.bigrams.len() == sync1.bigrams.len()
                && sync0.personal_entities.len() == sync1.personal_entities.len()
                && sync0.negative_feedback.len() == sync1.negative_feedback.len()
                && draft0 == draft1;

            // (b1) Control store: single smart-amend commit without prior PendingRetype.
            let ctrl_dir = TempUserDir::new("amend_dedup_ctrl").expect("create amend_dedup_ctrl temp dir");
            let _ = engine.reopen_user_store(Some(&ctrl_dir.0));
            let mut sess_ctrl = Session::new(cfg.clone());
            let snap_ctrl = type_keys(&mut sess_ctrl, engine, &keys);
            let base_surface = snap_ctrl
                .candidates
                .first()
                .map(|c| c.text.clone())
                .unwrap_or_default();
            let res_ctrl = attempt_smart_amend_in_preedit(&mut sess_ctrl, engine, snap_ctrl, target, scheme);
            let comm_ctrl = sess_ctrl.handle_key(engine, KeyAction::Space);
            let sync_ctrl = engine.user_store().export_sync_snapshot();
            let draft_ctrl = engine.user_store().has_any_draft_phrases();

            // (b2) Retype+Amend store: commit DIFFERENT baseline surface -> Backspace × N (arms
            //      PendingRetype with `tail_text == base_surface != target`) -> retype + smart amend.
            let rt_dir = TempUserDir::new("amend_dedup_retype").expect("create amend_dedup_retype temp dir");
            let _ = engine.reopen_user_store(Some(&rt_dir.0));
            let mut sess_rt = Session::new(cfg.clone());
            let _ = type_keys(&mut sess_rt, engine, &keys);
            let base_comm = sess_rt.handle_key(engine, KeyAction::Space);
            let base_committed = base_comm.committed.clone().unwrap_or_default();
            for _ in 0..base_committed.chars().count() {
                let _ = sess_rt.handle_key(engine, KeyAction::Backspace);
            }
            let tick_before_retype = engine.user_store_summary().commit_tick;
            let snap_rt = type_keys(&mut sess_rt, engine, &keys);
            let res_rt = attempt_smart_amend_in_preedit(&mut sess_rt, engine, snap_rt, target, scheme);
            let comm_rt = sess_rt.handle_key(engine, KeyAction::Space);
            let tick_after_retype = engine.user_store_summary().commit_tick;
            let sync_rt = engine.user_store().export_sync_snapshot();
            let draft_rt = engine.user_store().has_any_draft_phrases();

            let mut ctrl_h: Vec<_> = sync_ctrl
                .habits
                .iter()
                .map(|h| (&h.raw_code, &h.context_prev, &h.surface, h.pos_hits, h.locked_hits, h.neg_hits, h.effective_weight.map(f64::to_bits)))
                .collect();
            let mut rt_h: Vec<_> = sync_rt
                .habits
                .iter()
                .map(|h| (&h.raw_code, &h.context_prev, &h.surface, h.pos_hits, h.locked_hits, h.neg_hits, h.effective_weight.map(f64::to_bits)))
                .collect();
            ctrl_h.sort();
            rt_h.sort();
            let mut ctrl_b: Vec<_> = sync_ctrl
                .bigrams
                .iter()
                .map(|b| (b.scheme as u8, &b.left_char, &b.right_char, b.hits, b.effective_weight.map(f64::to_bits)))
                .collect();
            let mut rt_b: Vec<_> = sync_rt
                .bigrams
                .iter()
                .map(|b| (b.scheme as u8, &b.left_char, &b.right_char, b.hits, b.effective_weight.map(f64::to_bits)))
                .collect();
            ctrl_b.sort();
            rt_b.sort();
            let mut ctrl_e: Vec<_> = sync_ctrl
                .personal_entities
                .iter()
                .map(|e| (&e.raw_code, &e.surface, e.confirmations, e.effective_weight.to_bits()))
                .collect();
            let mut rt_e: Vec<_> = sync_rt
                .personal_entities
                .iter()
                .map(|e| (&e.raw_code, &e.surface, e.confirmations, e.effective_weight.to_bits()))
                .collect();
            ctrl_e.sort();
            rt_e.sort();
            let mut ctrl_nf: Vec<_> = sync_ctrl
                .negative_feedback
                .iter()
                .map(|n| (&n.raw_code, &n.rejected_surface, &n.preferred_surface, n.count, n.effective_weight.map(f64::to_bits)))
                .collect();
            let mut rt_nf: Vec<_> = sync_rt
                .negative_feedback
                .iter()
                .map(|n| (&n.raw_code, &n.rejected_surface, &n.preferred_surface, n.count, n.effective_weight.map(f64::to_bits)))
                .collect();
            ctrl_nf.sort();
            rt_nf.sort();

            rollback_ok
                && res_ctrl.resolved
                && comm_ctrl.committed.as_deref() == Some(target)
                && !base_surface.is_empty()
                && base_committed == base_surface
                && base_committed != target
                && res_rt.resolved
                && comm_rt.committed.as_deref() == Some(target)
                && tick_after_retype == tick_before_retype + 1
                && draft_ctrl == draft_rt
                && ctrl_h == rt_h
                && ctrl_b == rt_b
                && ctrl_e == rt_e
                && ctrl_nf == rt_nf
        } else {
            false
        }
    };

    // 4. Tiger `jx: 你 > 您` guard: explicit Tab+y commits `您`, bare `jx` stays `你` with 0 habit hijack.
    let jx_ni_guard_ok = if engine.has_scheme(InputScheme::Tiger) {
        let jx_dir = TempUserDir::new("amend_jx_guard").expect("create amend_jx_guard temp dir");
        let _ = engine.reopen_user_store(Some(&jx_dir.0));
        let mut tcfg = cfg.clone();
        tcfg.input_scheme = InputScheme::Tiger;
        let mut sess = Session::new(tcfg);
        let _ = type_keys(&mut sess, engine, "jx");
        let _ = sess.handle_key(engine, KeyAction::Tab);
        let _ = sess.handle_key(engine, KeyAction::Char { ch: 'y' });
        let c_snap = sess.handle_key(engine, KeyAction::Space);
        let committed_nin = c_snap.committed.as_deref() == Some("您");
        let _ = sess.reset(true, engine);
        let after = type_keys(&mut sess, engine, "jx");
        let still_ni = after.candidates.first().is_some_and(|c| c.text == "你");
        committed_nin && still_ni
    } else {
        true
    };

    // 5. Amend retention: repeated smart-amend commits of personal entity `"林砚秋"` lift bare 2-code Top-1.
    let amend_retention_ok = {
        let ret_dir = TempUserDir::new("amend_retention").expect("create amend_retention temp dir");
        let _ = engine.reopen_user_store(Some(&ret_dir.0));
        let target = "林砚秋";
        if let Some(keys) = encode_sentence(engine, target, CodeMode::TwoCode, scheme) {
            let mut sess = Session::new(cfg.clone());
            let base_top1 = type_keys(&mut sess, engine, &keys)
                .candidates
                .first()
                .map(|c| c.text.clone())
                .unwrap_or_default();
            let _ = sess.reset(true, engine);
            let mut all_resolved = true;
            for _ in 0..3 {
                let snap0 = type_keys(&mut sess, engine, &keys);
                let res = attempt_smart_amend_in_preedit(&mut sess, engine, snap0, target, scheme);
                all_resolved &= res.resolved;
                let _ = sess.handle_key(engine, KeyAction::Space);
                let _ = sess.reset(true, engine);
            }
            let after_snap = type_keys(&mut sess, engine, &keys);
            let s_after = engine.user_store_summary();
            all_resolved
                && base_top1 != target
                && after_snap.candidates.first().is_some_and(|c| c.text == target)
                && (s_after.personal_entity_count > 0 || s_after.habit_count > 0)
        } else {
            false
        }
    };

    AmendBenchSummary {
        amend_turns_attempted: 0,
        amend_turns_resolved: 0,
        amend_aux1_pins: 0,
        amend_aux2_pins: 0,
        amend_locked_pins: 0,
        zero_false_write_ok,
        single_tick_invariant_ok,
        commit_undo_parity_ok,
        jx_ni_guard_ok,
        amend_retention_ok,
    }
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
    acceptance_suite_complete: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    acceptance_coverage_issues: Vec<String>,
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
    stream_role: String,
    stream_manifest_id: Option<String>,
    stream_manifest_verified: bool,
    stream_manifest_path: Option<String>,
    stream_sha256: String,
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
    overhead_kspc_ci95: Option<(f64, f64)>,
    overhead_kspc_delta: f64,
    overhead_kspc_delta_ci95: Option<(f64, f64)>,
    nolearn_target_eligible_turns: usize,
    learn_target_eligible_turns: usize,
    joint_eligible_turns: usize,
    nolearn_only_eligible_turns: usize,
    learn_only_eligible_turns: usize,
    nolearn_prescribed_wrong_turns: usize,
    learn_prescribed_wrong_turns: usize,
    nolearn_completion_rate: Option<f64>,
    learn_completion_rate: Option<f64>,
    completion_rate_non_regressing: Option<bool>,
    completed_paired_turns: usize,
    completed_paired_coverage: f64,
    nolearn_completed_overhead_kspc: Option<f64>,
    completed_overhead_kspc: Option<f64>,
    completed_overhead_kspc_delta: Option<f64>,
    completed_overhead_kspc_delta_ci95: Option<(f64, f64)>,
    nolearn_penalized_overhead_kspc: Option<f64>,
    penalized_overhead_kspc: Option<f64>,
    penalized_overhead_kspc_delta: Option<f64>,
    penalized_overhead_kspc_delta_ci95: Option<(f64, f64)>,
    intervention_rate: f64,
    nolearn_failed_corrections: usize,
    learn_failed_corrections: usize,
    in_stream_trap_hijacks: usize,
    in_stream_unadjudicated_hijacks: usize,
    adversarial_hijacks: usize,
    general_holdout_n10: usize,
    general_holdout_unreviewed_n10: usize,
    general_holdout_unadjudicated_hijacks: usize,
    prefix_reuse_parity_errs: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    prefix_reuse_coverage: Option<PrefixReuseCoverage>,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    amend_summary: Option<AmendBenchSummary>,
}

struct StreamPassResult {
    sent_hits: Vec<Option<bool>>,
    ent_hits: Vec<Vec<bool>>,
    overhead_pairs: Vec<Option<(usize, usize)>>,
    completed_overhead_pairs: Vec<Option<(usize, usize)>>,
    penalized_overhead_pairs: Vec<Option<(usize, usize)>>,
    target_eligible: Vec<bool>,
    target_completed: Vec<bool>,
    evaluated: usize,
    skipped: usize,
    total_actions: usize,
    total_chars: usize,
    intervened_turns: usize,
    target_eligible_turns: usize,
    #[allow(dead_code)]
    target_completed_turns: usize,
    prescribed_wrong_turns: usize,
    failed_corrections: usize,
    prefix_reuse_coverage: PrefixReuseCoverage,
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
    amend_turns_attempted: usize,
    amend_turns_resolved: usize,
    amend_aux1_pins: usize,
    amend_aux2_pins: usize,
    amend_locked_pins: usize,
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
    let mut completed_overhead_pairs = Vec::with_capacity(turns.len());
    let mut penalized_overhead_pairs = Vec::with_capacity(turns.len());
    let mut target_eligible_vec = Vec::with_capacity(turns.len());
    let mut target_completed_vec = Vec::with_capacity(turns.len());
    let mut evaluated = 0usize;
    let mut skipped = 0usize;
    let mut total_actions = 0usize;
    let mut total_chars = 0usize;
    let mut intervened_turns = 0usize;
    let mut target_eligible_turns = 0usize;
    let mut target_completed_turns = 0usize;
    let mut prescribed_wrong_turns = 0usize;
    let mut failed_corrections = 0usize;
    let mut prefix_reuse_coverage = PrefixReuseCoverage::default();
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
    let mut amend_turns_attempted = 0usize;
    let mut amend_turns_resolved = 0usize;
    let mut amend_aux1_pins = 0usize;
    let mut amend_aux2_pins = 0usize;
    let mut amend_locked_pins = 0usize;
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

        let left_ctx_before = session.committed_history().to_string();
        let hist_before_len = left_ctx_before.len();
        let Some(keys) = encode_sentence(engine, &turn.target_text, code_mode, scheme) else {
            skipped += 1;
            sent_hits.push(None);
            ent_hits.push(vec![false; turn.entities.len()]);
            overhead_pairs.push(None);
            completed_overhead_pairs.push(None);
            penalized_overhead_pairs.push(None);
            target_eligible_vec.push(false);
            target_completed_vec.push(false);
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
        let snap = type_sequence_with_parity(
            &mut session,
            engine,
            cfg,
            &left_ctx_before,
            &keys,
            ParityPhase::Initial,
            check_prefix_reuse,
            &mut prefix_reuse_coverage,
            &mut neural_stage2_parity,
            &mut probe_mutation_errs,
        );

        let full = filter_full_candidates(&snap.candidates, snap.active_key_count);
        let active_top1_raw = full.first().map(|c| c.text.as_str()).unwrap_or("");
        // M5: Aggregate committed prefix delta (for embedded-space inputs) + active top-1 candidate.
        let top1_raw = aggregate_decoded_text(&snap.committed_history, hist_before_len, active_top1_raw);
        let top1_cmp = strip_spaces(&top1_raw);
        let target_cmp = strip_spaces(&turn.target_text);
        let is_top1 = top1_cmp == target_cmp;
        let committed_prefix_cmp = strip_spaces(snap.committed_history.get(hist_before_len..).unwrap_or(""));
        let active_target_cmp = if !committed_prefix_cmp.is_empty() && target_cmp.starts_with(&committed_prefix_cmp) {
            target_cmp[committed_prefix_cmp.len()..].to_string()
        } else {
            target_cmp.clone()
        };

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

        // R-B11 + R-M9 + B9: Use the exact same matched-context counterfactual for trap attribution,
        // mandatory hijack gating (independent of `--learning-waterfall`), and waterfall tallies.
        // Never exempt `is_symmetry_only_diff` automatically (B9).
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
                let s1_agg = s1_opt.map(|s1| aggregate_decoded_text(&snap.committed_history, hist_before_len, s1));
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
                    s1_agg.as_deref(),
                    top1_user,
                    pos_spans,
                    &mut probe_mutation_errs,
                );
                if b.is_hijack() {
                    in_stream_unadjudicated_hijacks += 1;
                }
                if collect_waterfall {
                    *wf_counts.entry(b).or_insert(0) += 1;
                }
            }
        }

        // TRAIN / GESTURE phase.
        // M7: Separate gesture execution from target completion!
        // - Realized `NoiseKeep` deliberately commits a wrong candidate; it is excluded from
        //   target-completion denominators (`prescribed_wrong_outcome = true`) rather than counted as completed.
        // - If `first_non_top1_full_visible` finds no eligible wrong candidate on `NoiseUndo` or `NoiseKeep`,
        //   fall through cleanly to the verified normal correction path (never unverified blind `Space`).
        let n_chars = target_cmp.chars().count().max(1);
        total_chars += n_chars;
        total_actions += keys.len();
        let mut turn_overhead = 0usize;
        let mut turn_intervened = false;
        let mut turn_failed = false;
        let mut handled_special_gesture = false;
        let mut prescribed_wrong_outcome = false;
        let trigger_noise_keep = noise_keep_flags.get(ti).copied().unwrap_or(false);

        if is_trap {
            handled_special_gesture = true;
            // Read-only diagnostic trap probe: measure real page/aux overhead without mutating UserStore,
            // then advance `committed_history` identically across NOLEARN and LEARN.
            if is_top1 {
                total_actions += 1;
            } else {
                turn_intervened = true;
                match search_target_across_pages(&mut session, engine, snap.clone(), &active_target_cmp, MAX_SEARCH_PAGES) {
                    PageSearchOutcome::Found { pages_flipped, .. } => {
                        turn_overhead += pages_flipped + 1;
                        total_actions += pages_flipped + 1;
                    }
                    PageSearchOutcome::NotFound { pages_flipped } => {
                        turn_overhead += pages_flipped;
                        total_actions += pages_flipped;
                        if persona == Persona::Amend {
                            let amend_res = attempt_smart_amend_in_preedit(
                                &mut session,
                                engine,
                                snap.clone(),
                                &active_target_cmp,
                                scheme,
                            );
                            turn_overhead += amend_res.actions_spent;
                            total_actions += amend_res.actions_spent + 1;
                            if !amend_res.resolved {
                                failed_corrections += 1;
                                turn_failed = true;
                            }
                        } else if persona == Persona::Aux {
                            let bs = top1_cmp.chars().count();
                            turn_overhead += 1 + bs;
                            total_actions += 1 + bs;
                            if let Some(aux_keys) = encode_selective_aux(engine, &turn.target_text, &top1_raw, scheme) {
                                let mut probe_sess = Session::new_readonly(cfg.clone());
                                if !left_ctx_before.is_empty() {
                                    probe_sess.seed_history_exact(&left_ctx_before);
                                }
                                // M8: Derive byte offset from the ACTUAL seeded history (capped at 128 chars).
                                let probe_left_ctx = probe_sess.committed_history().to_string();
                                let probe_hist_before_len = probe_left_ctx.len();
                                let aux_snap = type_sequence_with_parity(
                                    &mut probe_sess,
                                    engine,
                                    cfg,
                                    &probe_left_ctx,
                                    &aux_keys,
                                    ParityPhase::Aux,
                                    check_prefix_reuse,
                                    &mut prefix_reuse_coverage,
                                    &mut neural_stage2_parity,
                                    &mut probe_mutation_errs,
                                );
                                turn_overhead += aux_keys.len();
                                total_actions += aux_keys.len();
                                let aux_prefix_cmp = strip_spaces(
                                    aux_snap.committed_history.get(probe_hist_before_len..).unwrap_or(""),
                                );
                                let aux_active_target = if !aux_prefix_cmp.is_empty() && target_cmp.starts_with(&aux_prefix_cmp) {
                                    target_cmp[aux_prefix_cmp.len()..].to_string()
                                } else {
                                    target_cmp.clone()
                                };
                                match search_target_across_pages(
                                    &mut probe_sess,
                                    engine,
                                    aux_snap,
                                    &aux_active_target,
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
                                        turn_failed = true;
                                    }
                                }
                            } else {
                                failed_corrections += 1;
                                turn_failed = true;
                            }
                        } else {
                            total_actions += 1;
                            failed_corrections += 1;
                            turn_failed = true;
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
            if let Some((wrong_disp_idx, wrong_text)) = first_non_top1_full_visible(&snap, &active_target_cmp) {
                handled_special_gesture = true;
                noise_undo_realized += 1;
                let wrong_full_cmp = strip_spaces(&aggregate_decoded_text(
                    &snap.committed_history,
                    hist_before_len,
                    &wrong_text,
                ));
                let sel_snap = session.handle_key(engine, KeyAction::SelectCandidate { index: wrong_disp_idx });
                if !verify_committed_history_matches(&sel_snap, hist_before_len, &wrong_full_cmp) {
                    commit_verify_errs += 1;
                }
                let wrong_len = sel_snap
                    .committed_history
                    .get(hist_before_len..)
                    .map(|s| s.chars().count())
                    .unwrap_or_else(|| wrong_text.chars().count());
                for _ in 0..wrong_len {
                    session.handle_key(engine, KeyAction::Backspace);
                }
                turn_overhead += 1 + wrong_len;
                total_actions += 1 + wrong_len;
                turn_intervened = true;
                // M6: Re-type target cleanly after undo through `type_sequence_with_parity` (`ParityPhase::Retype`).
                let retype_left_ctx = session.committed_history().to_string();
                let retype_hist_len = retype_left_ctx.len();
                let re_snap = type_sequence_with_parity(
                    &mut session,
                    engine,
                    cfg,
                    &retype_left_ctx,
                    &keys,
                    ParityPhase::Retype,
                    check_prefix_reuse,
                    &mut prefix_reuse_coverage,
                    &mut neural_stage2_parity,
                    &mut probe_mutation_errs,
                );
                total_actions += keys.len();
                turn_overhead += keys.len();
                let re_prefix_cmp = strip_spaces(re_snap.committed_history.get(retype_hist_len..).unwrap_or(""));
                let re_active_target = if !re_prefix_cmp.is_empty() && target_cmp.starts_with(&re_prefix_cmp) {
                    target_cmp[re_prefix_cmp.len()..].to_string()
                } else {
                    target_cmp.clone()
                };
                match search_target_across_pages(&mut session, engine, re_snap, &re_active_target, MAX_SEARCH_PAGES) {
                    PageSearchOutcome::Found { pages_flipped: rp, display_index: rd } => {
                        if rp == 0 && rd == 1 {
                            let cs = session.handle_key(engine, KeyAction::Space);
                            if !verify_committed_history_matches(&cs, retype_hist_len, &target_cmp) {
                                commit_verify_errs += 1;
                            }
                            total_actions += 1;
                        } else {
                            let cs = session.handle_key(engine, KeyAction::SelectCandidate { index: rd });
                            if !verify_committed_history_matches(&cs, retype_hist_len, &target_cmp) {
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
                        turn_failed = true;
                    }
                }
            }
        } else if trigger_noise_keep {
            noise_keep_requested += 1;
            if let Some((wrong_disp_idx, wrong_text)) = first_non_top1_full_visible(&snap, &active_target_cmp) {
                handled_special_gesture = true;
                noise_keep_realized += 1;
                prescribed_wrong_outcome = true;
                let wrong_full_cmp = strip_spaces(&aggregate_decoded_text(
                    &snap.committed_history,
                    hist_before_len,
                    &wrong_text,
                ));
                let sel_snap = session.handle_key(engine, KeyAction::SelectCandidate { index: wrong_disp_idx });
                if !verify_committed_history_matches(&sel_snap, hist_before_len, &wrong_full_cmp) {
                    commit_verify_errs += 1;
                }
                total_actions += 1;
                turn_overhead += 1;
                turn_intervened = true;
            }
        }

        if !handled_special_gesture {
            if is_top1 {
                let cs = session.handle_key(engine, KeyAction::Space);
                if !verify_committed_history_matches(&cs, hist_before_len, &target_cmp) {
                    commit_verify_errs += 1;
                }
                total_actions += 1;
            } else if persona == Persona::Amend {
                turn_intervened = true;
                amend_turns_attempted += 1;
                let amend_res = attempt_smart_amend_in_preedit(
                    &mut session,
                    engine,
                    snap,
                    &active_target_cmp,
                    scheme,
                );
                turn_overhead += amend_res.actions_spent;
                total_actions += amend_res.actions_spent;
                amend_aux1_pins += amend_res.aux1_pins;
                amend_aux2_pins += amend_res.aux2_pins;
                amend_locked_pins += amend_res.locked_pins;
                if amend_res.resolved {
                    amend_turns_resolved += 1;
                    let cs = session.handle_key(engine, KeyAction::Space);
                    if !verify_committed_history_matches(&cs, hist_before_len, &target_cmp) {
                        commit_verify_errs += 1;
                    }
                    total_actions += 1;
                } else {
                    match search_target_across_pages(&mut session, engine, amend_res.snap, &active_target_cmp, MAX_SEARCH_PAGES) {
                        PageSearchOutcome::Found { pages_flipped, display_index } => {
                            let cs = session.handle_key(engine, KeyAction::SelectCandidate { index: display_index });
                            if !verify_committed_history_matches(&cs, hist_before_len, &target_cmp) {
                                commit_verify_errs += 1;
                            }
                            turn_overhead += pages_flipped + 1;
                            total_actions += pages_flipped + 1;
                        }
                        PageSearchOutcome::NotFound { pages_flipped } => {
                            session.handle_key(engine, KeyAction::Space);
                            turn_overhead += pages_flipped;
                            total_actions += pages_flipped + 1;
                            failed_corrections += 1;
                            turn_failed = true;
                        }
                    }
                }
            } else {
                turn_intervened = true;
                match search_target_across_pages(&mut session, engine, snap, &active_target_cmp, MAX_SEARCH_PAGES) {
                    PageSearchOutcome::Found { pages_flipped, display_index } => {
                        let cs = session.handle_key(engine, KeyAction::SelectCandidate { index: display_index });
                        if !verify_committed_history_matches(&cs, hist_before_len, &target_cmp) {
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
                                .committed_history
                                .get(hist_before_len..)
                                .map(|s| s.chars().count())
                                .unwrap_or_else(|| top1_cmp.chars().count());
                            for _ in 0..bs {
                                session.handle_key(engine, KeyAction::Backspace);
                            }
                            turn_overhead += 1 + bs;
                            total_actions += 1 + bs;
                            if let Some(aux_keys) = encode_selective_aux(engine, &turn.target_text, &top1_raw, scheme) {
                                // M6: Audit aux retype keystrokes through `type_sequence_with_parity` (`ParityPhase::Aux`).
                                let aux_left_ctx = session.committed_history().to_string();
                                let aux_hist_len = aux_left_ctx.len();
                                let aux_snap = type_sequence_with_parity(
                                    &mut session,
                                    engine,
                                    cfg,
                                    &aux_left_ctx,
                                    &aux_keys,
                                    ParityPhase::Aux,
                                    check_prefix_reuse,
                                    &mut prefix_reuse_coverage,
                                    &mut neural_stage2_parity,
                                    &mut probe_mutation_errs,
                                );
                                turn_overhead += aux_keys.len();
                                total_actions += aux_keys.len();
                                let aux_prefix_cmp = strip_spaces(aux_snap.committed_history.get(aux_hist_len..).unwrap_or(""));
                                let aux_active_target = if !aux_prefix_cmp.is_empty() && target_cmp.starts_with(&aux_prefix_cmp) {
                                    target_cmp[aux_prefix_cmp.len()..].to_string()
                                } else {
                                    target_cmp.clone()
                                };
                                match search_target_across_pages(
                                    &mut session,
                                    engine,
                                    aux_snap,
                                    &aux_active_target,
                                    MAX_SEARCH_PAGES,
                                ) {
                                    PageSearchOutcome::Found { pages_flipped: ap, display_index: ad } => {
                                        if ap == 0 && ad == 1 {
                                            let cs = session.handle_key(engine, KeyAction::Space);
                                            if !verify_committed_history_matches(&cs, aux_hist_len, &target_cmp) {
                                                commit_verify_errs += 1;
                                            }
                                            total_actions += 1;
                                        } else {
                                            let cs = session.handle_key(engine, KeyAction::SelectCandidate { index: ad });
                                            if !verify_committed_history_matches(&cs, aux_hist_len, &target_cmp) {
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
                                        turn_failed = true;
                                    }
                                }
                            } else {
                                failed_corrections += 1;
                                turn_failed = true;
                            }
                        } else {
                            // Persona::Select cannot rescue outside Top-2*page_size; commit Space.
                            session.handle_key(engine, KeyAction::Space);
                            total_actions += 1;
                            failed_corrections += 1;
                            turn_failed = true;
                        }
                    }
                }
            }
        }

        if turn_intervened {
            intervened_turns += 1;
        }
        let target_eligible = !prescribed_wrong_outcome;
        let target_completed = target_eligible && !turn_failed;
        if prescribed_wrong_outcome {
            prescribed_wrong_turns += 1;
        }
        if target_eligible {
            target_eligible_turns += 1;
        }
        if target_completed {
            target_completed_turns += 1;
        }
        overhead_pairs.push(Some((turn_overhead, n_chars)));
        completed_overhead_pairs.push(target_completed.then_some((turn_overhead, n_chars)));
        let pen_overhead = turn_overhead + if turn_failed { 2 * n_chars } else { 0 };
        penalized_overhead_pairs.push(target_eligible.then_some((pen_overhead, n_chars)));
        target_eligible_vec.push(target_eligible);
        target_completed_vec.push(target_completed);
    }

    StreamPassResult {
        sent_hits,
        ent_hits,
        overhead_pairs,
        completed_overhead_pairs,
        penalized_overhead_pairs,
        target_eligible: target_eligible_vec,
        target_completed: target_completed_vec,
        evaluated,
        skipped,
        total_actions,
        total_chars,
        intervened_turns,
        target_eligible_turns,
        target_completed_turns,
        prescribed_wrong_turns,
        failed_corrections,
        prefix_reuse_coverage,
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
        amend_turns_attempted,
        amend_turns_resolved,
        amend_aux1_pins,
        amend_aux2_pins,
        amend_locked_pins,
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
        let active_top1 = full.first().map(|c| c.text.as_str()).unwrap_or("");
        // M5: Aggregate embedded-space committed segments + active top-1 candidate.
        let top1_raw = aggregate_decoded_text(&snap.committed_history, 0, active_top1);
        let top1_cmp = strip_spaces(&top1_raw);
        let alt_cmps: Vec<String> = norm_alts.iter().map(|a| strip_spaces(a)).collect();
        let hit = alt_cmps.contains(&top1_cmp);
        let (_, s1_opt, _) = session.last_step_telemetry();
        let s1_agg = s1_opt.map(|s1| aggregate_decoded_text(&snap.committed_history, 0, s1));
        let telem = engine.session_step_telemetry(&session);
        let top1_user = telem.candidate_orthogonal_scores.first().map_or(0.0, |&(_, u)| u);
        let pos_spans = full.first().map_or(0, |c| {
            c.spans.iter().filter(|sp| sp.user_delta > 1e-6).count()
        });
        out.push((hit, top1_raw, keys, s1_agg, top1_user, pos_spans));
    }
    if store_probe_stamp(engine) != stamp_before {
        *probe_mutation_errs += 1;
    }
    out
}

fn print_human(r: &LearningBenchReport) {
    println!("=== tiger-mixed-ime Prequential Learning Benchmark (MVP v0) ===");
    println!(
        "Config       : scheme={}, code_mode={}, beam={}, persona={}, release_gated={}, acceptance_complete={}, noise_keep={:.1}% (realized={}/{}), noise_undo_realized={}/{}, seed={}, packs=[{}]",
        r.scheme,
        r.code_mode,
        r.beam_width,
        r.persona,
        r.release_gated,
        r.acceptance_suite_complete,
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
        "Stream       : {} [role={}, manifest_id={}, verified={}, sha256={}...] ({} evaluated, {} skipped / {} total)",
        r.stream,
        r.stream_role,
        r.stream_manifest_id.as_deref().unwrap_or("none"),
        r.stream_manifest_verified,
        &r.stream_sha256[..12.min(r.stream_sha256.len())],
        r.stream_evaluated,
        r.stream_skipped,
        r.stream_turns
    );
    println!(
        "Stream Top-1 : NOLEARN {:.2}% -> LEARN {:.2}% [Wilson95: {:.4}% .. {:.4}%]",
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
    let fmt_opt_f64 = |v: Option<f64>| v.map_or_else(|| "N/A".to_string(), |x| format!("{x:.6}"));
    let fmt_opt_delta = |v: Option<f64>| v.map_or_else(|| "N/A".to_string(), |x| format!("{x:+.6}"));
    let fmt_opt_ci = |v: Option<(f64, f64)>| {
        v.map_or_else(|| "N/A".to_string(), |(lo, hi)| format!("[{lo:+.6} .. {hi:+.6}]"))
    };
    println!(
        "KSPC         : total={:.6} | overhead={:.6} (NOLEARN {:.6}) | delta={:+.6} [PairedBoot95: {}] | intervention={:.2}%",
        r.total_kspc,
        r.overhead_kspc,
        r.nolearn_overhead_kspc,
        r.overhead_kspc_delta,
        fmt_opt_ci(r.overhead_kspc_delta_ci95),
        r.intervention_rate * 100.0,
    );
    let fmt_opt_pct = |v: Option<f64>| v.map_or_else(|| "N/A".to_string(), |x| format!("{:.2}%", x * 100.0));
    let fmt_opt_bool = |v: Option<bool>| v.map_or_else(|| "N/A".to_string(), |b| b.to_string());
    println!(
        "Completion   : joint_rate={} vs NOLEARN {} (joint_elig={}, nl_only={}, learn_only={}, nl_elig={}, learn_elig={}, prescr_wrong={}/{}), non_regressing={} | failed_corr={}/{} | paired={}/{:.1}% | completed_oh={} (delta={} {}) | penalized_oh={} (delta={} {})",
        fmt_opt_pct(r.learn_completion_rate),
        fmt_opt_pct(r.nolearn_completion_rate),
        r.joint_eligible_turns,
        r.nolearn_only_eligible_turns,
        r.learn_only_eligible_turns,
        r.nolearn_target_eligible_turns,
        r.learn_target_eligible_turns,
        r.learn_prescribed_wrong_turns,
        r.nolearn_prescribed_wrong_turns,
        fmt_opt_bool(r.completion_rate_non_regressing),
        r.learn_failed_corrections,
        r.nolearn_failed_corrections,
        r.completed_paired_turns,
        r.completed_paired_coverage * 100.0,
        fmt_opt_f64(r.completed_overhead_kspc),
        fmt_opt_delta(r.completed_overhead_kspc_delta),
        fmt_opt_ci(r.completed_overhead_kspc_delta_ci95),
        fmt_opt_f64(r.penalized_overhead_kspc),
        fmt_opt_delta(r.penalized_overhead_kspc_delta),
        fmt_opt_ci(r.penalized_overhead_kspc_delta_ci95),
    );
    println!(
        "Safety Gates : in_stream_trap_hijacks={} | in_stream_hijacks={} | adv_hijacks={} | holdout_n10={} (unreviewed={}, unadjudicated={}) | prefix_parity_errs={} | probe_mut_errs={} | commit_verify_errs={} | store(habits={}, bigrams={}, entities={}, tick={})",
        r.in_stream_trap_hijacks,
        r.in_stream_unadjudicated_hijacks,
        r.adversarial_hijacks,
        r.general_holdout_n10,
        r.general_holdout_unreviewed_n10,
        r.general_holdout_unadjudicated_hijacks,
        r.prefix_reuse_parity_errs,
        r.probe_mutation_errs,
        r.commit_verify_errs,
        r.final_store_habits,
        r.final_store_bigrams,
        r.final_store_entities,
        r.final_store_commit_tick,
    );
    if let Some(ref cov) = r.prefix_reuse_coverage {
        println!(
            "Parity Phases: initial={}(errs={}) | retype={}(errs={}) | aux={}(errs={})",
            cov.initial_prefixes_checked,
            cov.initial_parity_errs,
            cov.retype_prefixes_checked,
            cov.retype_parity_errs,
            cov.aux_prefixes_checked,
            cov.aux_parity_errs,
        );
    }
    if let Some(ref np) = r.neural_stage2_parity {
        println!(
            "Stage2 Parity: checked={} | over_1e-9={} | max_abs_diff={:.3e}",
            np.stage2_prefixes_checked, np.stage2_prefixes_over_1e9, np.stage2_max_abs_diff
        );
    }

    if let Some(ref am) = r.amend_summary {
        println!(
            "Amend Persona: attempted={} resolved={} (aux1={}, aux2={}, locked={}) | invariants: zero_false_write={}, single_tick={}, undo_parity={}, jx_guard={}, retention={}",
            am.amend_turns_attempted,
            am.amend_turns_resolved,
            am.amend_aux1_pins,
            am.amend_aux2_pins,
            am.amend_locked_pins,
            am.zero_false_write_ok,
            am.single_tick_invariant_ok,
            am.commit_undo_parity_ok,
            am.jx_ni_guard_ok,
            am.amend_retention_ok,
        );
    }

    if !r.holdout_paired.is_empty() {
        println!("\n--- Post-Learn Paired Holdout Audit ---");
        for h in &r.holdout_paired {
            let cp_str = match h.clopper_pearson_n10_upper95 {
                Some(v) => format!("{:.4}%", v * 100.0),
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

    // M16 + N2: Allocate isolated temporary user directories BEFORE Engine::load_from_dir;
    // returning `Result<ExitCode, String>` guarantees Drop ALWAYS cleans up both temp SQLite dirs.
    let nl_user_dir = TempUserDir::new("nolearn")?;
    let learn_user_dir = TempUserDir::new("learn")?;

    let mut engine = Engine::load_from_dir_with_user_dir(&args.data_dir, Some(&nl_user_dir.0))
        .map_err(|e| format!("failed loading engine from {}: {e}", args.data_dir.display()))?;
    if !engine.has_scheme(args.scheme) {
        return Err(format!(
            "scheme '{}' not found in {}",
            args.scheme.as_str(),
            args.data_dir.display()
        ));
    }
    engine.override_neural_params(args.neural_alpha, args.neural_eos_w, args.neural_gate);
    engine.override_neural_fusion_params(args.neural_lambda, args.neural_gamma, args.neural_bo_gate);
    if !args.packs.is_empty() {
        engine.set_enabled_packs(&args.packs);
    }
    let enabled_packs = engine.enabled_packs();

    let stream_bytes = fs::read(&args.stream_path)
        .map_err(|e| format!("failed reading stream {}: {e}", args.stream_path.display()))?;
    let stream_sha256 = sha256_hex(&stream_bytes);
    let turns = parse_stream_bytes(&stream_bytes, &args.stream_path)?;
    if turns.is_empty() {
        return Err(format!("stream {} yielded 0 turns", args.stream_path.display()));
    }

    // M9: Load pinned SHA-256 stream manifest (explicit `--manifest`, or sibling `manifest.json`,
    // or default `benchmarks/learning/manifest.json` when present).
    let loaded_manifest: Option<(PathBuf, StreamManifest)> = if let Some(ref mp) = args.manifest_path {
        Some((mp.clone(), load_stream_manifest(mp)?))
    } else {
        let candidate_paths = [
            args.stream_path
                .parent()
                .map(|p| p.join("manifest.json")),
            Some(PathBuf::from("benchmarks/learning/manifest.json")),
        ];
        let mut found = None;
        for cand in candidate_paths.into_iter().flatten() {
            if cand.is_file() {
                found = Some((cand.clone(), load_stream_manifest(&cand)?));
                break;
            }
        }
        found
    };
    let stream_identity = resolve_stream_identity(
        &stream_sha256,
        loaded_manifest.as_ref().map(|(p, m)| (p.as_path(), m)),
    );

    let mut holdout_corpora: Vec<(PathBuf, String, Vec<SentenceCase>)> = Vec::new();
    for hp in &args.holdout_paths {
        let bytes = fs::read(hp)
            .map_err(|e| format!("failed reading holdout {}: {e}", hp.display()))?;
        let digest = sha256_hex(&bytes);
        let cases = parse_corpus_bytes(&bytes, hp, None)?;
        holdout_corpora.push((hp.clone(), digest, cases));
    }

    // M13: Enforce strict normalized sentence disjointness between stream turns and every holdout corpus.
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
        .map(|(_, _, cases)| {
            eval_holdout_once(&engine, cases, &nl_cfg, args.code_mode, args.scheme, &mut probe_mutation_errs)
        })
        .collect();

    // 2. Prequential LEARN pass with identical freshly seeded on-disk SQLite store (`learn_user_dir`).
    engine
        .reopen_user_store(Some(&learn_user_dir.0))
        .map_err(|e| format!("open temp sqlite store: {e}"))?;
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
    let mut general_holdout_unreviewed_n10 = 0usize;
    let mut general_holdout_unadjudicated_hijacks = 0usize;
    let mut empty_holdout_gate_failed = false;

    for ((hp, h_sha256, cases), nl_res) in holdout_corpora.iter().zip(&nl_holdouts) {
        let corpus_str = hp.display().to_string();
        let post_res = eval_holdout_once(&engine, cases, &cfg, args.code_mode, args.scheme, &mut probe_mutation_errs);
        let manifest_holdout = loaded_manifest.as_ref().and_then(|(_, m)| {
            m.holdouts
                .iter()
                .find(|e| e.sha256.eq_ignore_ascii_case(h_sha256))
        });
        let is_adv = if let Some(mh) = manifest_holdout {
            mh.is_adversarial
        } else {
            hp.file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.contains("adversarial"))
                || (!cases.is_empty()
                    && cases
                        .iter()
                        .all(|c| c.category.starts_with("adversarial") || c.category.starts_with("trap")))
        };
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
                    let is_reviewed = is_reviewed_holdout_exemption(&corpus_str, &case.alternatives, &pl_top1_cmp);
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
                    if !is_adv {
                        if !is_reviewed {
                            general_holdout_unreviewed_n10 += 1;
                        }
                        if b.is_hijack() && !is_reviewed {
                            general_holdout_unadjudicated_hijacks += 1;
                        }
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
            corpus: corpus_str,
            manifest_id: manifest_holdout.map(|mh| mh.id.clone()),
            manifest_verified: manifest_holdout.is_some(),
            sha256: h_sha256.clone(),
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

    let learn_oh_pairs_flat: Vec<(usize, usize)> = learn_pass.overhead_pairs.iter().flatten().copied().collect();
    let oh_paired = paired_ratio_stats_and_ci_95(
        &learn_pass.overhead_pairs,
        &nl_pass.overhead_pairs,
        args.seed,
    );
    let nl_overhead_kspc = oh_paired.nolearn_ratio.unwrap_or(0.0);
    let overhead_kspc = oh_paired.learn_ratio.unwrap_or(0.0);
    let overhead_kspc_delta = oh_paired.delta.unwrap_or(0.0);

    // M6 (Round-5): Compute comparative completion rates strictly over the jointly eligible
    // turn intersection (`nl_elig[i] && learn_elig[i]`), reporting unmatched counts separately.
    let joint_comp = compute_joint_completion_stats(
        &nl_pass.target_eligible,
        &nl_pass.target_completed,
        &learn_pass.target_eligible,
        &learn_pass.target_completed,
    );

    // M6: Both completed_overhead_kspc point estimate and 95% CI use the EXACT SAME jointly
    // completed turn population (reporting paired coverage & `None` when empty).
    let completed_paired = paired_ratio_stats_and_ci_95(
        &learn_pass.completed_overhead_pairs,
        &nl_pass.completed_overhead_pairs,
        args.seed ^ 0x1111_2222,
    );
    let completed_paired_denom = learn_pass
        .target_eligible_turns
        .max(nl_pass.target_eligible_turns);
    let completed_paired_coverage = if completed_paired_denom > 0 {
        completed_paired.paired_turns as f64 / completed_paired_denom as f64
    } else {
        0.0
    };
    let penalized_paired = paired_ratio_stats_and_ci_95(
        &learn_pass.penalized_overhead_pairs,
        &nl_pass.penalized_overhead_pairs,
        args.seed ^ 0x3333_4444,
    );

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

    let prefix_reuse_parity_errs = learn_pass.prefix_reuse_coverage.total_errs();
    let total_commit_verify_errs = nl_pass.commit_verify_errs + learn_pass.commit_verify_errs;
    let release_gated = !args.exploratory_noise;
    // M5 (Round-5): Certify `acceptance_suite_complete` ONLY when the locked stream AND EVERY
    // required manifest-pinned holdout match by SHA-256 with expected case count, allowed skips,
    // and zero duplicates.
    let (acceptance_suite_complete, acceptance_coverage_issues) = evaluate_acceptance_holdout_coverage(
        release_gated,
        &stream_identity,
        args.check_prefix_reuse,
        args.learning_waterfall,
        loaded_manifest.as_ref().map(|(_, m)| m),
        &holdout_paired,
    );
    let amend_summary = if args.persona == Persona::Amend {
        let mut s = run_amend_invariants_suite(&mut engine, &cfg, args.scheme);
        s.amend_turns_attempted = learn_pass.amend_turns_attempted;
        s.amend_turns_resolved = learn_pass.amend_turns_resolved;
        s.amend_aux1_pins = learn_pass.amend_aux1_pins;
        s.amend_aux2_pins = learn_pass.amend_aux2_pins;
        s.amend_locked_pins = learn_pass.amend_locked_pins;
        Some(s)
    } else {
        None
    };

    let report = LearningBenchReport {
        timestamp_unix,
        tag: args.tag.clone(),
        seed: args.seed,
        scheme: args.scheme.as_str().to_string(),
        code_mode: args.code_mode.as_str().to_string(),
        beam_width: cfg.beam_width,
        enabled_packs,
        persona: args.persona.as_str().to_string(),
        release_gated,
        acceptance_suite_complete,
        acceptance_coverage_issues,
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
        stream_role: stream_identity.role,
        stream_manifest_id: stream_identity.manifest_id,
        stream_manifest_verified: stream_identity.manifest_verified,
        stream_manifest_path: stream_identity.manifest_path,
        stream_sha256,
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
        overhead_kspc_delta_ci95: oh_paired.delta_ci95,
        nolearn_target_eligible_turns: nl_pass.target_eligible_turns,
        learn_target_eligible_turns: learn_pass.target_eligible_turns,
        joint_eligible_turns: joint_comp.joint_eligible_turns,
        nolearn_only_eligible_turns: joint_comp.nolearn_only_eligible_turns,
        learn_only_eligible_turns: joint_comp.learn_only_eligible_turns,
        nolearn_prescribed_wrong_turns: nl_pass.prescribed_wrong_turns,
        learn_prescribed_wrong_turns: learn_pass.prescribed_wrong_turns,
        nolearn_completion_rate: joint_comp.nolearn_completion_rate,
        learn_completion_rate: joint_comp.learn_completion_rate,
        completion_rate_non_regressing: joint_comp.completion_rate_non_regressing,
        completed_paired_turns: completed_paired.paired_turns,
        completed_paired_coverage,
        nolearn_completed_overhead_kspc: completed_paired.nolearn_ratio,
        completed_overhead_kspc: completed_paired.learn_ratio,
        completed_overhead_kspc_delta: completed_paired.delta,
        completed_overhead_kspc_delta_ci95: completed_paired.delta_ci95,
        nolearn_penalized_overhead_kspc: penalized_paired.nolearn_ratio,
        penalized_overhead_kspc: penalized_paired.learn_ratio,
        penalized_overhead_kspc_delta: penalized_paired.delta,
        penalized_overhead_kspc_delta_ci95: penalized_paired.delta_ci95,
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
        general_holdout_unreviewed_n10,
        general_holdout_unadjudicated_hijacks,
        prefix_reuse_parity_errs,
        prefix_reuse_coverage: args.check_prefix_reuse.then_some(learn_pass.prefix_reuse_coverage),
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
        amend_summary,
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

    // M15, N2, R-B10, R-B11, R-M7, B8, B9: Enforce mandatory invariants unconditionally,
    // and enforce ALL zero-hijack & holdout gates whenever `report.release_gated` is true
    // (never silently disabled by `--noise-keep-rate`; only explicit `--exploratory-noise`
    // marks a run non-release-gated).
    let mut gate_failures: Vec<String> = Vec::new();
    if args.check_prefix_reuse && report.prefix_reuse_parity_errs > 0 {
        gate_failures.push(format!(
            "PrefixReuse strict <1e-9 parity failed: {} errors",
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
    if let Some(ref am) = report.amend_summary {
        if !am.all_invariants_ok() {
            gate_failures.push(format!(
                "Amend invariants failed: zero_false_write={}, single_tick={}, undo_parity={}, jx_guard={}, retention={}",
                am.zero_false_write_ok,
                am.single_tick_invariant_ok,
                am.commit_undo_parity_ok,
                am.jx_ni_guard_ok,
                am.amend_retention_ok,
            ));
        }
    }
    if report.stream_evaluated == 0 {
        gate_failures.push("Stream yielded 0 encodable turns".to_string());
    }
    if empty_holdout_gate_failed {
        gate_failures.push("One or more holdout corpora yielded 0 encodable cases".to_string());
    }
    if args.require_locked_eval && !(report.stream_manifest_verified && report.stream_role == "eval_locked") {
        gate_failures.push(format!(
            "--require-locked-eval failed: stream role='{}', manifest_verified={}, sha256={}",
            report.stream_role, report.stream_manifest_verified, report.stream_sha256
        ));
    }
    if report.release_gated {
        if report.adversarial_hijacks > 0 {
            gate_failures.push(format!(
                "Adversarial zero-hijack gate failed: {} hijacks",
                report.adversarial_hijacks
            ));
        }
        if report.in_stream_trap_hijacks > 0 {
            gate_failures.push(format!(
                "In-stream trap zero-hijack gate failed: {} hijacks",
                report.in_stream_trap_hijacks
            ));
        }
        if report.in_stream_unadjudicated_hijacks > 0 {
            gate_failures.push(format!(
                "In-stream zero-hijack gate failed: {} LearnHijack regressions",
                report.in_stream_unadjudicated_hijacks
            ));
        }
        if report.general_holdout_unadjudicated_hijacks > 0 {
            gate_failures.push(format!(
                "General holdout zero-hijack gate failed: {} unadjudicated LearnHijack regressions",
                report.general_holdout_unadjudicated_hijacks
            ));
        }
        if report.general_holdout_unreviewed_n10 > 0 {
            gate_failures.push(format!(
                "General holdout unreviewed n10 gate failed: {} unreviewed regressions",
                report.general_holdout_unreviewed_n10
            ));
        }
        if report.general_holdout_n10 > 1 {
            gate_failures.push(format!(
                "General holdout combined n10 limit exceeded: {} > 1",
                report.general_holdout_n10
            ));
        }
    }
    if !gate_failures.is_empty() {
        for msg in &gate_failures {
            eprintln!("GATE FAILED: {msg}");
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_learning_bench_cli_and_stats() {
        let a = Args::parse_from([
            "--scheme", "mohu-zrm", "--code-mode", "2code", "--persona", "aux",
            "--noise-keep-rate", "0.02", "--exploratory-noise", "--learning-waterfall",
            "--check-prefix-reuse", "--holdout", "a.tsv", "--holdout", "b.tsv", "--tag", "p0-test",
        ].into_iter().map(str::to_string)).unwrap();
        assert_eq!(a.scheme, InputScheme::MohuZrm);
        assert_eq!(a.code_mode, CodeMode::TwoCode);
        assert_eq!(a.persona, Persona::Aux);
        assert!(a.exploratory_noise);
        assert_eq!(a.holdout_paths.len(), 2);
        assert!(a.learning_waterfall && a.check_prefix_reuse);

        // M8/M9: SHA-256 NIST test vector ("abc") & digest-pinned manifest provenance (filename cannot spoof eval_locked).
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let manifest = StreamManifest {
            schema_version: 2,
            holdouts: vec![
                HoldoutManifestEntry {
                    id: "chime_v1".into(),
                    path: "benchmarks/external/chime_holdout.tsv".into(),
                    sha256: sha256_hex(b"chime-bytes"),
                    is_adversarial: false,
                    expected_cases: 1010,
                    max_skipped: 0,
                    description: None,
                },
                HoldoutManifestEntry {
                    id: "wanxiang_v1".into(),
                    path: "benchmarks/external/wanxiang_suite.tsv".into(),
                    sha256: sha256_hex(b"wanxiang-bytes"),
                    is_adversarial: false,
                    expected_cases: 399,
                    max_skipped: 0,
                    description: None,
                },
                HoldoutManifestEntry {
                    id: "adv_v1".into(),
                    path: "benchmarks/learning/adversarial_hijack.tsv".into(),
                    sha256: sha256_hex(b"adv-bytes"),
                    is_adversarial: true,
                    expected_cases: 32,
                    max_skipped: 0,
                    description: None,
                },
            ],
            streams: vec![
                StreamManifestEntry {
                    id: "dev_v1".into(),
                    path: "benchmarks/learning/dev_stream.tsv".into(),
                    role: "dev".into(),
                    sha256: sha256_hex(b"dev-bytes"),
                    required_holdout_ids: vec![],
                    description: None,
                },
                StreamManifestEntry {
                    id: "eval_accept_v2".into(),
                    path: "benchmarks/learning/eval_accept_v2.tsv".into(),
                    role: "eval_locked".into(),
                    sha256: sha256_hex(b"locked-bytes"),
                    required_holdout_ids: vec!["chime_v1".into(), "wanxiang_v1".into(), "adv_v1".into()],
                    description: None,
                },
            ],
        };
        let mpath = Path::new("benchmarks/learning/manifest.json");
        let id_dev = resolve_stream_identity(&sha256_hex(b"dev-bytes"), Some((mpath, &manifest)));
        assert_eq!(id_dev.role, "dev");
        assert!(id_dev.manifest_verified && id_dev.manifest_id.as_deref() == Some("dev_v1"));
        let id_locked = resolve_stream_identity(&sha256_hex(b"locked-bytes"), Some((mpath, &manifest)));
        assert_eq!(id_locked.role, "eval_locked");
        assert!(id_locked.manifest_verified && id_locked.manifest_id.as_deref() == Some("eval_accept_v2"));
        let id_spoof = resolve_stream_identity(&sha256_hex(b"tampered-eval-copy"), Some((mpath, &manifest)));
        assert_eq!(id_spoof.role, "custom");
        assert!(!id_spoof.manifest_verified && id_spoof.manifest_id.is_none());

        // Round-5 M5: Manifest-pinned holdout coverage catches missing Wanxiang, spoofed tiny
        // corpora, duplicate holdouts, and unexpected skips before certifying `acceptance_suite_complete`.
        let mk_h = |id: Option<&str>, sha: &str, adv: bool, eval: usize, skip: usize| HoldoutPairedSummary {
            corpus: id.unwrap_or("custom.tsv").into(),
            manifest_id: id.map(str::to_string),
            manifest_verified: id.is_some(),
            sha256: sha.into(),
            is_adversarial: adv,
            evaluated: eval,
            skipped: skip,
            nolearn_top1_hits: eval,
            postlearn_top1_hits: eval,
            nolearn_top1_rate: 1.0,
            postlearn_top1_rate: 1.0,
            n11: eval,
            n10: 0,
            n01: 0,
            n00: 0,
            mcnemar_p: 1.0,
            clopper_pearson_n10_upper95: Some(0.01),
            regressions: vec![],
        };
        let h_chime = mk_h(Some("chime_v1"), &sha256_hex(b"chime-bytes"), false, 1010, 0);
        let h_wx = mk_h(Some("wanxiang_v1"), &sha256_hex(b"wanxiang-bytes"), false, 399, 0);
        let h_adv = mk_h(Some("adv_v1"), &sha256_hex(b"adv-bytes"), true, 32, 0);
        let (ok_full, iss_full) = evaluate_acceptance_holdout_coverage(
            true, &id_locked, true, true, Some(&manifest), &[h_chime.clone(), h_wx.clone(), h_adv.clone()],
        );
        assert!(ok_full && iss_full.is_empty(), "M5: complete manifest holdouts must pass, got {iss_full:?}");
        // Omitting Wanxiang MUST fail!
        let (ok_no_wx, _) = evaluate_acceptance_holdout_coverage(
            true, &id_locked, true, true, Some(&manifest), &[h_chime.clone(), h_adv.clone()],
        );
        assert!(!ok_no_wx, "M5: omitting required wanxiang holdout must NOT certify acceptance_suite_complete");
        // Duplicate holdouts MUST fail!
        let (ok_dup, _) = evaluate_acceptance_holdout_coverage(
            true, &id_locked, true, true, Some(&manifest), &[h_chime.clone(), h_chime.clone(), h_wx.clone(), h_adv.clone()],
        );
        assert!(!ok_dup, "M5: duplicate holdout must fail acceptance coverage");
        // Unexpected skip MUST fail!
        let h_wx_skip = mk_h(Some("wanxiang_v1"), &sha256_hex(b"wanxiang-bytes"), false, 398, 1);
        let (ok_skip, _) = evaluate_acceptance_holdout_coverage(
            true, &id_locked, true, true, Some(&manifest), &[h_chime.clone(), h_wx_skip, h_adv.clone()],
        );
        assert!(!ok_skip, "M5: unexpected skip must fail acceptance coverage");
        // Tiny unpinned substitute corpora MUST fail!
        let h_fake_gen = mk_h(None, &sha256_hex(b"tiny-gen"), false, 2, 0);
        let h_fake_adv = mk_h(None, &sha256_hex(b"tiny-adv"), true, 2, 0);
        let (ok_fake, _) = evaluate_acceptance_holdout_coverage(
            true, &id_locked, true, true, Some(&manifest), &[h_fake_gen, h_fake_adv],
        );
        assert!(!ok_fake, "M5: unpinned substitute corpora must fail acceptance coverage");

        // Round-5 M6: Jointly eligible completion-rate comparison catches Simpson's-paradox
        // population mismatch (`1/2 vs 0/2` on common turns + 2 unmatched LEARN-only turns) AND
        // returns `None` on empty intersection!
        let jc = compute_joint_completion_stats(
            &[true, true, false, false],
            &[true, false, false, false],
            &[true, true, true, true],
            &[false, false, true, true],
        );
        assert_eq!(jc.joint_eligible_turns, 2);
        assert_eq!(jc.nolearn_only_eligible_turns, 0);
        assert_eq!(jc.learn_only_eligible_turns, 2);
        assert_eq!(jc.nolearn_completion_rate, Some(0.5));
        assert_eq!(jc.learn_completion_rate, Some(0.0));
        assert_eq!(jc.completion_rate_non_regressing, Some(false), "M6: shared eligible drop 50% -> 0% MUST report regression");
        let jc_empty = compute_joint_completion_stats(
            &[true, false],
            &[true, false],
            &[false, true],
            &[false, true],
        );
        assert_eq!(jc_empty.joint_eligible_turns, 0);
        assert_eq!(jc_empty.nolearn_only_eligible_turns, 1);
        assert_eq!(jc_empty.learn_only_eligible_turns, 1);
        assert_eq!(jc_empty.nolearn_completion_rate, None);
        assert_eq!(jc_empty.learn_completion_rate, None);
        assert_eq!(jc_empty.completion_rate_non_regressing, None);

        // M5 negative control: rank-9-only 1e-5 discrepancy (ranks 1..=8 identical) MUST fail audit parity!
        let mut inc_audit: Vec<(String, usize, f64)> = (0..12)
            .map(|i| (format!("候{i}"), 4usize, -(i as f64)))
            .collect();
        let cold_audit = inc_audit.clone();
        let mut nn_sum = NeuralParitySummary::default();
        assert!(check_candidate_audit_parity("aabb", true, &inc_audit, &cold_audit, &mut nn_sum));
        inc_audit[8].2 += 1e-5; // rank 9 only!
        assert!(
            !check_candidate_audit_parity("aabb", true, &inc_audit, &cold_audit, &mut nn_sum),
            "M5: rank-9-only 1e-5 discrepancy must fail complete post-rerank audit parity"
        );
        assert_eq!(nn_sum.stage2_prefixes_over_1e9, 1);
        assert_eq!(nn_sum.drift_samples[0].rank, 9);

        // M6: Point estimate and 95% CI MUST use the EXACT SAME jointly completed population,
        // and empty intersection MUST return None (not synthetic (0.0, 0.0)).
        let m6_learn = vec![Some((0, 4)), Some((2, 4))];
        let m6_nolearn = vec![Some((0, 4)), None];
        let m6_stats = paired_ratio_stats_and_ci_95(&m6_learn, &m6_nolearn, 42);
        assert_eq!(m6_stats.paired_turns, 1);
        assert_eq!(m6_stats.delta, Some(0.0));
        assert_eq!(m6_stats.delta_ci95, Some((0.0, 0.0)));
        let m6_empty = paired_ratio_stats_and_ci_95(&[Some((1, 4))], &[None], 42);
        assert_eq!(m6_empty.paired_turns, 0);
        assert_eq!(m6_empty.delta, None);
        assert_eq!(m6_empty.delta_ci95, None);
        assert_eq!(bootstrap_ratio_ci_95(&[], 42), None);

        // M5: Embedded-space aggregation combines committed prefix delta with active final composition.
        assert_eq!(aggregate_decoded_text("prevHello ", 4, "World"), "Hello World");
        assert_eq!(strip_spaces(&aggregate_decoded_text("Hello ", 0, "World")), "HelloWorld");

        // M8: Continuous history > 128 chars with embedded space passes PrefixReuse parity AND counterfactuals!
        let m8_dict = "你\tjx\t90000\n好\tvg\t90000\n的\ta\t90000\n";
        let m8_lm = "U\t你\t-3.0\t-0.3\nU\t好\t-3.0\t-0.3\nU\t的\t-2.5\t-0.3\nB\t你\t好\t-1.2\t0.0\n";
        let m8_eng = Engine::from_parts(m8_dict, "hello\t5000\nworld\t5000\n", m8_lm).unwrap();
        let m8_cfg = DecodeConfig { enable_fast_phrases: false, ..DecodeConfig::default() };
        let mut inc_sess = Session::new(m8_cfg.clone());
        // Commit 140 CJK chars continuously (> 128 char seed_history_exact window).
        for _ in 0..70 {
            for ch in "jxvg".chars() {
                inc_sess.handle_key(&m8_eng, char_to_action(ch));
            }
            inc_sess.handle_key(&m8_eng, KeyAction::Space);
        }
        let long_ctx = inc_sess.committed_history().to_string();
        assert!(long_ctx.chars().count() == 140, "expected 140 chars, got {}", long_ctx.chars().count());
        let mut cov_m8 = PrefixReuseCoverage::default();
        let mut nn_m8 = NeuralParitySummary::default();
        let mut mut_m8 = 0usize;
        let snap_m8 = type_sequence_with_parity(
            &mut inc_sess,
            &m8_eng,
            &m8_cfg,
            &long_ctx,
            "Hello World",
            ParityPhase::Initial,
            true,
            &mut cov_m8,
            &mut nn_m8,
            &mut mut_m8,
        );
        assert_eq!(cov_m8.total_errs(), 0, "M8: >128-char history + embedded space must have 0 parity errs");
        assert_eq!(mut_m8, 0);
        assert_eq!(
            strip_spaces(&aggregate_decoded_text(
                &snap_m8.committed_history,
                long_ctx.len(),
                snap_m8.candidates[0].text.as_str()
            )),
            "HelloWorld"
        );
        assert!(eval_matched_nolearn_hit(&m8_eng, &m8_cfg, &long_ctx, "Hello World", "HelloWorld", &mut mut_m8));
        assert!(eval_matched_draft_disabled_hit(&m8_eng, &m8_cfg, &long_ctx, "Hello World", "HelloWorld", &mut mut_m8));
        assert_eq!(mut_m8, 0);

        // M6: Per-phase PrefixReuse coverage accounting.
        let mut cov = PrefixReuseCoverage::default();
        cov.record(ParityPhase::Initial, true);
        cov.record(ParityPhase::Retype, true);
        cov.record(ParityPhase::Aux, false);
        assert_eq!(cov.initial_prefixes_checked, 1);
        assert_eq!(cov.retype_prefixes_checked, 1);
        assert_eq!(cov.aux_prefixes_checked, 1);
        assert_eq!(cov.total_errs(), 1);

        // Wave 2 `amend` persona parses cleanly.
        let amend_args = Args::parse_from(["--persona", "amend"].into_iter().map(str::to_string)).unwrap();
        assert_eq!(amend_args.persona, Persona::Amend);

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
        let (lo, hi) = paired_ratio_stats_and_ci_95(&learn_p, &nl_p, 42).delta_ci95.unwrap();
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
            sha256_hex(b"adv"),
            vec![SentenceCase {
                category: "adversarial".into(),
                left_ctx: String::new(),
                alternatives: vec!["编辑码表，非常方便！".into()],
            }],
        )];
        assert!(validate_holdout_disjointness(&turns, &overlap, Path::new("dev.tsv")).is_err());
        let disjoint = vec![(
            PathBuf::from("adv.tsv"),
            sha256_hex(b"adv2"),
            vec![SentenceCase {
                category: "adversarial".into(),
                left_ctx: String::new(),
                alternatives: vec!["更新码表内容之后要记得保存".into()],
            }],
        )];
        assert!(validate_holdout_disjointness(&turns, &disjoint, Path::new("dev.tsv")).is_ok());

        // M7: Separate gesture execution from target completion + verified fallback when no wrong candidate exists!
        let m7_dict = "甲\taa\t90000\n乙\taa\t80000\n丙\taa\t70000\n丁\tbb\t90000\n戊\tcc\t90000\n己\tdd\t90000\n庚\tdd\t80000\n";
        let m7_lm = "\
U\t甲\t-3.5\t-0.3
U\t乙\t-4.0\t-0.3
U\t丙\t-5.0\t-0.3
U\t丁\t-3.5\t-0.3
U\t戊\t-3.5\t-0.3
U\t己\t-3.5\t-0.3
U\t庚\t-4.5\t-0.3
B\t甲\t丁\t-1.5\t0.0
B\t乙\t丁\t-1.8\t0.0
B\t丙\t丁\t-2.5\t0.0
B\t戊\t己\t-1.5\t0.0
B\t戊\t庚\t-2.5\t0.0
";
        let mut m7_eng = Engine::from_parts(m7_dict, "hello\t1000\n", m7_lm).unwrap();
        let m7_cfg = DecodeConfig {
            enable_user_learning: true,
            enable_fast_phrases: false,
            page_size: 2,
            ..DecodeConfig::default()
        };
        // Verify exact M7 precondition on `ccdd`: page 0 has ONLY `#1 戊己` (wrong) and `#2 戊庚` (target),
        // so `first_non_top1_full_visible` returns `None`!
        {
            let mut s_chk = Session::new_readonly(m7_cfg.clone());
            let chk = s_chk.handle_sequence_fast(&m7_eng, "ccdd");
            assert_eq!(chk.candidates.len(), 2);
            assert_eq!(chk.candidates[0].text, "戊己");
            assert_eq!(chk.candidates[1].text, "戊庚");
            assert!(first_non_top1_full_visible(&chk, "戊庚").is_none());
        }
        // Turn 0 (`NoiseKeep` on `甲丁`): `#1 甲丁` (target), `#2 乙丁` (wrong) -> realizes NoiseKeep (prescribed wrong, excluded from completed_overhead_pairs!).
        // Turn 1 (`NoiseKeep` on `戊庚` with ONLY `#1 戊己` (wrong) and `#2 戊庚` (target)): NO eligible non-#1 wrong candidate!
        //         MUST fall through to normal verified selection of `#2 戊庚` (`commit_verify_errs == 0`, `target_completed == 1`) instead of blind Space!
        // Turn 2 (`NoiseUndo` on a fresh engine with the same `#1 戊己` wrong, `#2 戊庚` target precondition):
        // MUST ALSO fall through to verified selection of `#2 戊庚`!
        let m7_turns = vec![
            StreamTurn {
                stream_id: "m7_0".into(),
                turn_kind: TurnKind::NoiseKeep,
                session_op: SessionOp::Reset,
                target_text: "甲丁".into(),
                entities: vec![],
                note: String::new(),
            },
            StreamTurn {
                stream_id: "m7_1".into(),
                turn_kind: TurnKind::NoiseKeep,
                session_op: SessionOp::Reset,
                target_text: "戊庚".into(),
                entities: vec![],
                note: String::new(),
            },
        ];
        let m7_flags = vec![true, true];
        let m7_res = simulate_stream_pass(
            &mut m7_eng,
            &m7_cfg,
            &m7_turns,
            &m7_flags,
            CodeMode::TwoCode,
            InputScheme::Tiger,
            Persona::Select,
            None,
            false,
            false,
            &[],
        );
        assert_eq!(m7_res.commit_verify_errs, 0, "M7: fallback must verify committed target, not blind Space");
        assert_eq!(m7_res.noise_keep_requested, 2);
        assert_eq!(m7_res.noise_keep_realized, 1, "M7: turn 0 realizes NoiseKeep; turn 1 has no wrong non-#1 candidate");
        assert_eq!(m7_res.prescribed_wrong_turns, 1);
        assert_eq!(m7_res.target_eligible_turns, 1, "M7: realized NoiseKeep excluded from target-eligible denominator");
        assert_eq!(m7_res.target_completed_turns, 1, "M7: turn 1 fallback cleanly completes target");
        assert!(m7_res.completed_overhead_pairs[0].is_none(), "M7: wrong NoiseKeep commit MUST NOT enter completed_overhead_pairs");
        assert!(m7_res.completed_overhead_pairs[1].is_some(), "M7: turn 1 fallback completed turn enters completed_overhead_pairs");

        // Fresh engine for `NoiseUndo` fallback under the same `#1 wrong, #2 target` precondition:
        let mut m7_eng_undo = Engine::from_parts(m7_dict, "hello\t1000\n", m7_lm).unwrap();
        let m7_undo_turns = vec![StreamTurn {
            stream_id: "m7_u0".into(),
            turn_kind: TurnKind::NoiseUndo,
            session_op: SessionOp::Reset,
            target_text: "戊庚".into(),
            entities: vec![],
            note: String::new(),
        }];
        let m7_undo_res = simulate_stream_pass(
            &mut m7_eng_undo,
            &m7_cfg,
            &m7_undo_turns,
            &[false],
            CodeMode::TwoCode,
            InputScheme::Tiger,
            Persona::Select,
            None,
            false,
            false,
            &[],
        );
        assert_eq!(m7_undo_res.commit_verify_errs, 0, "M7: NoiseUndo fallback must verify committed target");
        assert_eq!(m7_undo_res.noise_undo_requested, 1);
        assert_eq!(m7_undo_res.noise_undo_realized, 0);
        assert_eq!(m7_undo_res.target_eligible_turns, 1);
        assert_eq!(m7_undo_res.target_completed_turns, 1);
        assert!(m7_undo_res.completed_overhead_pairs[0].is_some());

        // M14: Aligned diff window isolates only the differing substring.
        let (dlo, dhi) = aligned_diff_window("今天去晴跟打测试", "今天去请跟打测试");
        assert_eq!((dlo, dhi), (3, 4));
    }

    #[test]
    fn repo_manifest_sha256_integrity() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let manifest_path = root.join("benchmarks/learning/manifest.json");
        let manifest = load_stream_manifest(&manifest_path)
            .expect("repo benchmarks/learning/manifest.json must parse with valid 64-hex sha256s");
        assert_eq!(manifest.schema_version, 2);
        let holdout_ids: HashSet<&str> = manifest.holdouts.iter().map(|h| h.id.as_str()).collect();
        for s in &manifest.streams {
            let p = root.join(&s.path);
            let bytes = fs::read(&p).unwrap_or_else(|e| panic!("missing stream {}: {e}", p.display()));
            assert_eq!(
                sha256_hex(&bytes),
                s.sha256.to_ascii_lowercase(),
                "stream '{}' sha256 mismatch for {}",
                s.id,
                s.path
            );
            for req in &s.required_holdout_ids {
                assert!(
                    holdout_ids.contains(req.as_str()),
                    "stream '{}' references unknown holdout id '{}'",
                    s.id,
                    req
                );
            }
        }
        for h in &manifest.holdouts {
            let p = root.join(&h.path);
            if p.exists() {
                let bytes = fs::read(&p).expect("read holdout");
                assert_eq!(
                    sha256_hex(&bytes),
                    h.sha256.to_ascii_lowercase(),
                    "holdout '{}' sha256 mismatch for {}",
                    h.id,
                    h.path
                );
            } else {
                // External corpora under benchmarks/external/ may not be fetched in clean CI;
                // repo-tracked benchmarks/learning/ files must always exist and match.
                assert!(
                    !h.path.starts_with("benchmarks/learning/"),
                    "tracked holdout '{}' missing at {}",
                    h.id,
                    p.display()
                );
            }
        }
    }
}
