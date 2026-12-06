#![forbid(unsafe_code)]

//! Unified Extra Dictionary Pack Manager (`PackManager`) & read-only `PackOverlay`.
//!
//! Discovers opt-in domain dictionary packs from `<data_dir>/packs/` and `<user_dir>/packs/`
//! (with user packs overriding same-ID data packs):
//! - Directory packs: `<packs_dir>/<pack_id>/manifest.json` referencing optional
//!   `en_lexicon` (TSV: `lower_key\tsurface\tlog_prob`) and `zh_phrases` (TSV `phrase[\tweight]`
//!   or Rime `.dict.yaml`).
//! - Drop-in single-file packs: `<packs_dir>/<name>.tsv` or `<packs_dir>/<name>.dict.yaml`.
//!
//! When enabled packs change via `set_enabled_packs`, `PackManager` atomically rebuilds an
//! immutable `Arc<PackOverlay>` containing:
//! 1. Domain English terms (`en_exact`, marked `is_tech = true`, plus prefix index for `CapSpan`).
//! 2. Chinese phrase cohesion (`zh_phrases_short` clamped `0.40..=1.90` on the monotonic `W` scale,
//!    plus 2..=6-char `pair_cohesion` lookahead tables).
//! 3. Unified multi-char `PhraseLatticeOverlay` (`phrase_by_code`, `2..=6` CJK chars, auto-indexed
//!    under both `2code` and `std` Tiger code keys, top 6 per code key sorted by weight descending).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use serde::Deserialize;
use tiger_types::{PackInfo, SpanKind};

use crate::dict::TigerDict;
use crate::lexicon::EnEntry;
use crate::lm::is_cjk_char;

const DEFAULT_PACK_PHRASE_W: f64 = 1.35;
const MIN_PACK_PHRASE_W: f64 = 0.40;
const MAX_PACK_PHRASE_W: f64 = 1.90;
const MAX_OVERLAY_PHRASES_PER_CODE: usize = 6;
const MAX_PHRASE_CHAR_LEN: usize = 6;
const MAX_SUBSET_OVERLAY_CACHE: usize = 64;
const FALLBACK_CHAR_RANK: u16 = 64;

#[derive(Debug, Clone, Deserialize)]
struct PackManifest {
    #[serde(default)]
    id: String,
    #[serde(default)]
    name: String,
    #[serde(default)]
    description: String,
    #[serde(default)]
    version: String,
    #[serde(default)]
    en_lexicon: Option<String>,
    #[serde(default)]
    zh_phrases: Option<String>,
}

#[derive(Debug, Clone)]
struct LoadedPack {
    id: String,
    name: String,
    description: String,
    version: String,
    en_entries: Vec<EnEntry>,
    zh_phrases: Vec<(String, f64)>,
}

/// Per-character Tiger code alignment metadata for an `OverlayPhrase`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OverlayPhraseChar {
    pub ch: char,
    pub code_start: u8,
    pub code_end: u8,
    pub kind: SpanKind,
    pub is_explicit_short: bool,
    pub cruise_only: bool,
    pub dict_rank: u16,
}

/// A `2..=6` CJK character phrase pre-indexed under a Tiger key sequence for `PhraseLatticeOverlay`.
#[derive(Debug, Clone)]
pub struct OverlayPhrase {
    pub surface: String,
    pub weight: f64,
    pub chars: Vec<OverlayPhraseChar>,
    /// True when any char uses `Stem2` or `cruise_only_prefix` (ranks `3501..=7500`),
    /// so this code key is only active when `config.enable_1jian_stem2 == true`.
    pub requires_stem2: bool,
}

/// Immutable snapshot of all currently enabled extra dictionary packs.
/// Cloned cheaply via `Arc::clone` before entering the beam DP loop (zero lock contention).
#[derive(Debug, Default)]
pub struct PackOverlay {
    pub en_exact: HashMap<String, EnEntry>,
    en_prefixes: HashSet<String>,
    pub zh_phrases_short: HashMap<[char; 6], f64>,
    pair_cohesion: HashMap<(char, char), f32>,
    max_pair_cohesion_first: HashMap<char, f32>,
    pub phrase_by_code: HashMap<String, Vec<OverlayPhrase>>,
    pub max_phrase_code_len: usize,
    pub max_en_len: usize,
}

static EMPTY_PACK_OVERLAY: OnceLock<PackOverlay> = OnceLock::new();

impl PackOverlay {
    /// Static empty overlay reference for tests and zero-pack defaults.
    pub fn empty_ref() -> &'static Self {
        EMPTY_PACK_OVERLAY.get_or_init(Self::default)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.en_exact.is_empty()
            && self.zh_phrases_short.is_empty()
            && self.phrase_by_code.is_empty()
    }

    #[inline]
    pub fn lookup_en(&self, lower: &str) -> Option<&EnEntry> {
        if self.en_exact.is_empty() || lower.len() > self.max_en_len {
            return None;
        }
        self.en_exact.get(lower)
    }

    #[inline]
    pub fn has_en_prefix(&self, lower_prefix: &str) -> bool {
        if self.en_prefixes.is_empty() || lower_prefix.len() > self.max_en_len {
            return false;
        }
        self.en_prefixes.contains(lower_prefix)
    }

    #[inline]
    pub fn zh_phrase_weight(&self, key: &[char; 6]) -> Option<f64> {
        if self.zh_phrases_short.is_empty() {
            return None;
        }
        self.zh_phrases_short.get(key).copied()
    }

    #[inline]
    pub fn max_pair_cohesion(&self, c1: char) -> f32 {
        if self.max_pair_cohesion_first.is_empty() {
            return 0.0;
        }
        self.max_pair_cohesion_first.get(&c1).copied().unwrap_or(0.0)
    }

    #[inline]
    pub fn pair_cohesion(&self, c1: char, c2: char) -> f32 {
        if self.pair_cohesion.is_empty() {
            return 0.0;
        }
        self.pair_cohesion.get(&(c1, c2)).copied().unwrap_or(0.0)
    }

    #[inline]
    pub fn lookup_phrases(&self, raw_code: &str) -> &[OverlayPhrase] {
        if self.phrase_by_code.is_empty() || raw_code.len() > self.max_phrase_code_len {
            return &[];
        }
        self.phrase_by_code
            .get(raw_code)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }
}

struct ActivePackState {
    packs: BTreeMap<String, LoadedPack>,
    packs_version: u64,
    enabled_ids: Vec<String>,
    overlay: Arc<PackOverlay>,
    subset_cache: HashMap<Vec<String>, (Arc<PackOverlay>, u64)>,
}

/// Manages discovered extra dictionary packs and atomically publishes `Arc<PackOverlay>` snapshots.
pub struct PackManager {
    empty_overlay: Arc<PackOverlay>,
    active: RwLock<ActivePackState>,
    revision: AtomicU64,
    next_subset_rev: AtomicU64,
}

impl PackManager {
    pub fn empty() -> Self {
        let empty_overlay = Arc::new(PackOverlay::default());
        Self {
            empty_overlay: Arc::clone(&empty_overlay),
            active: RwLock::new(ActivePackState {
                packs: BTreeMap::new(),
                packs_version: 1,
                enabled_ids: Vec::new(),
                overlay: empty_overlay,
                subset_cache: HashMap::new(),
            }),
            revision: AtomicU64::new(1),
            next_subset_rev: AtomicU64::new(2),
        }
    }

    /// Discover packs from `<data_dir>/packs/` and optional `<user_dir>/packs/`
    /// (user packs override data packs with the same `id`).
    pub fn discover(data_dir: &Path, user_dir: Option<&Path>) -> Self {
        let mut packs: BTreeMap<String, LoadedPack> = BTreeMap::new();
        discover_packs_in_dir(&data_dir.join("packs"), &mut packs);
        if let Some(udir) = user_dir {
            discover_packs_in_dir(&udir.join("packs"), &mut packs);
        }
        let empty_overlay = Arc::new(PackOverlay::default());
        Self {
            empty_overlay: Arc::clone(&empty_overlay),
            active: RwLock::new(ActivePackState {
                packs,
                packs_version: 1,
                enabled_ids: Vec::new(),
                overlay: empty_overlay,
                subset_cache: HashMap::new(),
            }),
            revision: AtomicU64::new(1),
            next_subset_rev: AtomicU64::new(2),
        }
    }

    fn normalize_sorted_pack_ids_in(
        packs: &BTreeMap<String, LoadedPack>,
        pack_ids: &[String],
    ) -> Vec<String> {
        let mut normalized: Vec<String> = Vec::with_capacity(pack_ids.len());
        for raw_id in pack_ids {
            let id = raw_id.trim();
            if id.is_empty() || !packs.contains_key(id) {
                continue;
            }
            normalized.push(id.to_string());
        }
        normalized.sort();
        normalized.dedup();
        normalized
    }

    /// Register or replace an in-memory pack from manifest JSON and optional EN/ZH TSV payloads.
    /// Validates `pack_id`, invalidates cached overlays, and rebuilds the active overlay if
    /// `pack_id` is already enabled.
    pub fn register_pack_from_tsv(
        &self,
        manifest_json: &str,
        en_tsv: Option<&str>,
        zh_tsv: Option<&str>,
        dict: &TigerDict,
    ) -> Result<PackInfo, String> {
        let manifest: PackManifest = serde_json::from_str(manifest_json)
            .map_err(|e| format!("Invalid pack manifest JSON: {e}"))?;
        let id = manifest.id.trim().to_string();
        if !is_valid_pack_id(&id) {
            return Err(format!("Invalid pack_id '{id}'"));
        }
        let name = if manifest.name.trim().is_empty() {
            id.clone()
        } else {
            manifest.name.trim().to_string()
        };

        let en_entries = en_tsv.map(parse_pack_en_tsv).unwrap_or_default();
        let zh_phrases = match zh_tsv {
            Some(raw) => {
                if manifest
                    .zh_phrases
                    .as_deref()
                    .map(str::trim)
                    .is_some_and(|p| p.ends_with(".dict.yaml") || p.ends_with(".yaml"))
                {
                    parse_rime_phrase_yaml(raw)
                } else {
                    parse_pack_zh_tsv(raw)
                }
            }
            None => Vec::new(),
        };

        let info_en_count = en_entries.len();
        let info_zh_count = zh_phrases.len();
        let loaded = LoadedPack {
            id: id.clone(),
            name: name.clone(),
            description: manifest.description.clone(),
            version: manifest.version.clone(),
            en_entries,
            zh_phrases,
        };

        let mut guard = match self.active.write() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.packs.insert(id.clone(), loaded);
        guard.packs_version = guard.packs_version.wrapping_add(1);
        guard.subset_cache.clear();

        let is_enabled = guard.enabled_ids.iter().any(|eid| eid == &id);
        if is_enabled {
            let key = Self::normalize_sorted_pack_ids_in(&guard.packs, &guard.enabled_ids);
            if key.is_empty() {
                guard.overlay = Arc::clone(&self.empty_overlay);
            } else {
                let selected_packs: Vec<&LoadedPack> =
                    key.iter().filter_map(|pid| guard.packs.get(pid)).collect();
                let built = Arc::new(build_pack_overlay(&selected_packs, dict));
                let rev = self.next_subset_rev.fetch_add(1, Ordering::AcqRel);
                guard.subset_cache.insert(key, (Arc::clone(&built), rev));
                guard.overlay = built;
            }
            self.revision.fetch_add(1, Ordering::AcqRel);
        }

        Ok(PackInfo {
            id,
            name,
            description: manifest.description,
            version: manifest.version,
            en_word_count: info_en_count,
            zh_phrase_count: info_zh_count,
            enabled: is_enabled,
        })
    }

    /// Resolve and cache the exact `PackOverlay` + monotonic revision for a specific session's
    /// `enabled_packs` subset without mutating or leaking across other sessions.
    pub fn resolve_overlay(&self, enabled_packs: &[String], dict: &TigerDict) -> (Arc<PackOverlay>, u64) {
        if enabled_packs.is_empty() {
            return (Arc::clone(&self.empty_overlay), 1);
        }
        loop {
            let (key, selected_owned, snap_version) = {
                let guard = match self.active.read() {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
                if guard.packs.is_empty() {
                    return (Arc::clone(&self.empty_overlay), 1);
                }
                let key = Self::normalize_sorted_pack_ids_in(&guard.packs, enabled_packs);
                if key.is_empty() {
                    return (Arc::clone(&self.empty_overlay), 1);
                }
                if let Some((ov, rev)) = guard.subset_cache.get(&key) {
                    return (Arc::clone(ov), *rev);
                }
                let selected: Vec<LoadedPack> = key
                    .iter()
                    .filter_map(|id| guard.packs.get(id).cloned())
                    .collect();
                (key, selected, guard.packs_version)
            };

            let selected_refs: Vec<&LoadedPack> = selected_owned.iter().collect();
            let built = Arc::new(build_pack_overlay(&selected_refs, dict));

            let mut guard = match self.active.write() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            if guard.packs_version != snap_version {
                continue;
            }
            if let Some((ov, rev)) = guard.subset_cache.get(&key) {
                return (Arc::clone(ov), *rev);
            }
            let rev = self.next_subset_rev.fetch_add(1, Ordering::AcqRel);
            if guard.subset_cache.len() >= MAX_SUBSET_OVERLAY_CACHE {
                guard.subset_cache.clear();
            }
            guard.subset_cache.insert(key, (Arc::clone(&built), rev));
            return (built, rev);
        }
    }

    #[inline]
    pub fn revision(&self) -> u64 {
        self.revision.load(Ordering::Acquire)
    }

    #[inline]
    pub fn snapshot_overlay(&self) -> Arc<PackOverlay> {
        let guard = match self.active.read() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        Arc::clone(&guard.overlay)
    }

    pub fn enabled_packs(&self) -> Vec<String> {
        let guard = match self.active.read() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.enabled_ids.clone()
    }

    pub fn list_packs(&self) -> Vec<PackInfo> {
        let guard = match self.active.read() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let enabled_set: HashSet<&str> = guard.enabled_ids.iter().map(String::as_str).collect();
        guard
            .packs
            .values()
            .map(|p| PackInfo {
                id: p.id.clone(),
                name: p.name.clone(),
                description: p.description.clone(),
                version: p.version.clone(),
                en_word_count: p.en_entries.len(),
                zh_phrase_count: p.zh_phrases.len(),
                enabled: enabled_set.contains(p.id.as_str()),
            })
            .collect()
    }

    /// Replace the active enabled pack set, rebuilding `PackOverlay` and bumping `revision`
    /// whenever the effective active pack list changes. Returns updated `PackInfo` metadata.
    pub fn set_enabled_packs(&self, pack_ids: &[String], dict: &TigerDict) -> Vec<PackInfo> {
        let normalized: Vec<String> = {
            let guard = match self.active.read() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let mut norm: Vec<String> = Vec::with_capacity(pack_ids.len());
            let mut seen: HashSet<&str> = HashSet::new();
            for raw_id in pack_ids {
                let id = raw_id.trim();
                if id.is_empty() || !guard.packs.contains_key(id) {
                    continue;
                }
                if seen.insert(id) {
                    norm.push(id.to_string());
                }
            }
            if guard.enabled_ids == norm {
                drop(guard);
                return self.list_packs();
            }
            norm
        };

        let (new_overlay, _) = self.resolve_overlay(&normalized, dict);

        {
            let mut guard = match self.active.write() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            if guard.enabled_ids != normalized {
                guard.enabled_ids = normalized;
                guard.overlay = new_overlay;
                self.revision.fetch_add(1, Ordering::AcqRel);
            }
        }

        self.list_packs()
    }
}

fn discover_packs_in_dir(packs_dir: &Path, out: &mut BTreeMap<String, LoadedPack>) {
    let Ok(entries) = fs::read_dir(packs_dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|de| de.path()))
        .collect();
    paths.sort();

    for path in paths {
        if path.is_dir() {
            if let Some(pack) = load_dir_pack(&path) {
                out.insert(pack.id.clone(), pack);
            }
        } else if path.is_file() {
            if let Some(pack) = load_single_file_pack(&path) {
                out.insert(pack.id.clone(), pack);
            }
        }
    }
}

fn is_valid_pack_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && !id.contains("..")
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

enum ConfinedPath {
    Valid(PathBuf),
    Missing,
    Rejected,
}

fn resolve_confined_pack_file(dir: &Path, rel: &str) -> ConfinedPath {
    let rel_path = Path::new(rel);
    if rel_path.is_absolute() {
        return ConfinedPath::Rejected;
    }
    for comp in rel_path.components() {
        match comp {
            std::path::Component::Normal(_) | std::path::Component::CurDir => {}
            std::path::Component::ParentDir
            | std::path::Component::RootDir
            | std::path::Component::Prefix(_) => return ConfinedPath::Rejected,
        }
    }
    let Ok(canonical_dir) = fs::canonicalize(dir) else {
        return ConfinedPath::Rejected;
    };
    let candidate = dir.join(rel_path);
    if fs::symlink_metadata(&candidate).is_err() {
        return ConfinedPath::Missing;
    }
    let Ok(canonical_target) = fs::canonicalize(&candidate) else {
        return ConfinedPath::Rejected;
    };
    if !canonical_target.starts_with(&canonical_dir) || !canonical_target.is_file() {
        return ConfinedPath::Rejected;
    }
    ConfinedPath::Valid(canonical_target)
}

fn load_dir_pack(dir: &Path) -> Option<LoadedPack> {
    let manifest_path = dir.join("manifest.json");
    if !manifest_path.is_file() {
        return None;
    }
    let raw_manifest = fs::read_to_string(&manifest_path).ok()?;
    let manifest: PackManifest = serde_json::from_str(&raw_manifest).ok()?;

    let fallback_id = dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .trim()
        .to_string();
    let id = if manifest.id.trim().is_empty() {
        fallback_id
    } else {
        manifest.id.trim().to_string()
    };
    if !is_valid_pack_id(&id) {
        return None;
    }
    let name = if manifest.name.trim().is_empty() {
        id.clone()
    } else {
        manifest.name.trim().to_string()
    };

    let mut en_entries = Vec::new();
    if let Some(en_rel) = manifest.en_lexicon.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        match resolve_confined_pack_file(dir, en_rel) {
            ConfinedPath::Valid(en_path) => {
                if let Ok(content) = fs::read_to_string(&en_path) {
                    en_entries = parse_pack_en_tsv(&content);
                }
            }
            ConfinedPath::Missing => {}
            ConfinedPath::Rejected => return None,
        }
    }

    let mut zh_phrases = Vec::new();
    if let Some(zh_rel) = manifest.zh_phrases.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        match resolve_confined_pack_file(dir, zh_rel) {
            ConfinedPath::Valid(zh_path) => {
                if let Ok(content) = fs::read_to_string(&zh_path) {
                    if zh_rel.ends_with(".dict.yaml") || zh_rel.ends_with(".yaml") {
                        zh_phrases = parse_rime_phrase_yaml(&content);
                    } else {
                        zh_phrases = parse_pack_zh_tsv(&content);
                    }
                }
            }
            ConfinedPath::Missing => {}
            ConfinedPath::Rejected => return None,
        }
    }

    Some(LoadedPack {
        id,
        name,
        description: manifest.description,
        version: manifest.version,
        en_entries,
        zh_phrases,
    })
}

fn load_single_file_pack(path: &Path) -> Option<LoadedPack> {
    let fname = path.file_name()?.to_str()?;
    if let Some(stem) = fname.strip_suffix(".dict.yaml") {
        if !is_valid_pack_id(stem) {
            return None;
        }
        let content = fs::read_to_string(path).ok()?;
        let zh_phrases = parse_rime_phrase_yaml(&content);
        if zh_phrases.is_empty() {
            return None;
        }
        return Some(LoadedPack {
            id: stem.to_string(),
            name: stem.to_string(),
            description: format!("Rime dictionary pack ({fname})"),
            version: "1.0.0".to_string(),
            en_entries: Vec::new(),
            zh_phrases,
        });
    }

    if let Some(stem) = fname.strip_suffix(".tsv") {
        if !is_valid_pack_id(stem) {
            return None;
        }
        let content = fs::read_to_string(path).ok()?;
        let (en_entries, zh_phrases) = parse_dropin_tsv(&content);
        if en_entries.is_empty() && zh_phrases.is_empty() {
            return None;
        }
        return Some(LoadedPack {
            id: stem.to_string(),
            name: stem.to_string(),
            description: format!("Drop-in TSV pack ({fname})"),
            version: "1.0.0".to_string(),
            en_entries,
            zh_phrases,
        });
    }

    None
}

fn parse_pack_en_tsv(content: &str) -> Vec<EnEntry> {
    let mut by_lower: HashMap<String, EnEntry> = HashMap::new();
    for raw_line in content.lines() {
        let line = raw_line.trim_end_matches('\r').trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.len() < 3 {
            continue;
        }
        let lower = parts[0].trim().to_ascii_lowercase();
        if lower.is_empty() || lower == "lower_key" {
            continue;
        }
        let surface = parts[1].trim();
        if surface.is_empty() {
            continue;
        }
        let Ok(log_prob) = parts[2].trim().parse::<f64>() else {
            continue;
        };
        if !log_prob.is_finite() {
            continue;
        }
        let is_tech = parts
            .get(3)
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(|s| !matches!(s, "0" | "false" | "FALSE" | "no" | "NO"))
            .unwrap_or(true);
        match by_lower.get_mut(&lower) {
            Some(cur) => {
                if log_prob > cur.log_prob {
                    cur.log_prob = log_prob;
                    cur.surface = surface.to_string();
                    cur.is_tech = is_tech;
                }
            }
            None => {
                by_lower.insert(
                    lower.clone(),
                    EnEntry {
                        lower,
                        surface: surface.to_string(),
                        log_prob,
                        is_tech,
                    },
                );
            }
        }
    }
    let mut out: Vec<EnEntry> = by_lower.into_values().collect();
    out.sort_by(|a, b| a.lower.cmp(&b.lower));
    out
}

#[inline]
fn normalize_phrase_weight(raw_w: f64, char_len: usize) -> f64 {
    if !raw_w.is_finite() || raw_w <= 0.0 {
        return DEFAULT_PACK_PHRASE_W;
    }
    if raw_w > 10.0 {
        // Rime integer frequency -> map onto the same monotonic W curve as `zh_lm.tsv` / `tigress_ci`.
        (0.155 * (raw_w + 1.0).ln() - 0.20 + 0.22 * (char_len as f64 - 2.0))
            .clamp(MIN_PACK_PHRASE_W, MAX_PACK_PHRASE_W)
    } else {
        raw_w.clamp(MIN_PACK_PHRASE_W, MAX_PACK_PHRASE_W)
    }
}

fn parse_pack_zh_tsv(content: &str) -> Vec<(String, f64)> {
    let mut by_phrase: HashMap<String, f64> = HashMap::new();
    for raw_line in content.lines() {
        let line = raw_line.trim_end_matches('\r').trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split('\t').collect();
        let phrase = parts[0].trim();
        if phrase.is_empty() || phrase == "phrase" {
            continue;
        }
        let char_len = phrase.chars().count();
        if !(2..=MAX_PHRASE_CHAR_LEN).contains(&char_len)
            || !phrase.chars().all(is_cjk_char)
        {
            continue;
        }
        let weight = parts
            .get(1)
            .and_then(|s| s.trim().parse::<f64>().ok())
            .map(|w| normalize_phrase_weight(w, char_len))
            .unwrap_or(DEFAULT_PACK_PHRASE_W);

        by_phrase
            .entry(phrase.to_string())
            .and_modify(|cur| *cur = cur.max(weight))
            .or_insert(weight);
    }
    let mut out: Vec<(String, f64)> = by_phrase.into_iter().collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

fn parse_rime_phrase_yaml(content: &str) -> Vec<(String, f64)> {
    let has_doc_end = content
        .lines()
        .any(|l| l.trim_end_matches('\r').trim() == "...");
    let mut in_body = !has_doc_end;
    let mut in_columns = false;
    let mut text_col: Option<usize> = None;
    let mut weight_col: Option<usize> = None;
    let mut col_idx = 0usize;

    let mut by_phrase: HashMap<String, f64> = HashMap::new();
    for raw_line in content.lines() {
        let line = raw_line.trim_end_matches('\r');
        if !in_body {
            let trimmed = line.trim();
            if trimmed == "..." {
                in_body = true;
                continue;
            }
            if trimmed == "columns:" {
                in_columns = true;
                col_idx = 0;
                continue;
            }
            if in_columns {
                if let Some(rest) = trimmed.strip_prefix('-') {
                    match rest.trim() {
                        "text" => text_col = Some(col_idx),
                        "weight" => weight_col = Some(col_idx),
                        _ => {}
                    }
                    col_idx += 1;
                    continue;
                } else if !trimmed.is_empty() && !trimmed.starts_with('#') {
                    in_columns = false;
                }
            }
            continue;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split('\t').collect();
        let word = text_col
            .and_then(|i| parts.get(i).copied())
            .or_else(|| parts.first().copied())
            .map(str::trim)
            .unwrap_or("");
        let char_len = word.chars().count();
        if !(2..=MAX_PHRASE_CHAR_LEN).contains(&char_len) || !word.chars().all(is_cjk_char) {
            continue;
        }
        let weight_str = if let Some(wi) = weight_col {
            parts.get(wi).copied()
        } else if let Some(&p1) = parts.get(1) {
            if p1.trim().parse::<f64>().is_ok() {
                Some(p1)
            } else {
                parts.get(2).copied()
            }
        } else {
            None
        };
        let weight = weight_str
            .and_then(|s| s.trim().parse::<f64>().ok())
            .map(|w| normalize_phrase_weight(w, char_len))
            .unwrap_or(DEFAULT_PACK_PHRASE_W);

        by_phrase
            .entry(word.to_string())
            .and_modify(|cur| *cur = cur.max(weight))
            .or_insert(weight);
    }
    let mut out: Vec<(String, f64)> = by_phrase.into_iter().collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

fn parse_dropin_tsv(content: &str) -> (Vec<EnEntry>, Vec<(String, f64)>) {
    let mut en_lines = String::new();
    let mut zh_lines = String::new();
    for raw_line in content.lines() {
        let line = raw_line.trim_end_matches('\r').trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split('\t').collect();
        let col0 = parts[0].trim();
        if col0.is_empty() || col0 == "lower_key" || col0 == "phrase" {
            continue;
        }
        if parts.len() >= 3
            && col0.bytes().any(|b| b.is_ascii_alphabetic())
            && col0
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
            && parts[2].trim().parse::<f64>().is_ok_and(|v| v < 0.0)
        {
            en_lines.push_str(line);
            en_lines.push('\n');
        } else if col0.chars().all(is_cjk_char) {
            zh_lines.push_str(line);
            zh_lines.push('\n');
        }
    }
    (parse_pack_en_tsv(&en_lines), parse_pack_zh_tsv(&zh_lines))
}

fn lookup_char_code_meta(dict: &TigerDict, ch: char, code: &str) -> (SpanKind, bool, bool, u16) {
    for (rank, entry) in dict.active_entries(code, false) {
        if entry.ch == ch {
            return (
                entry.kind,
                entry.is_explicit_short,
                entry.cruise_only_prefix,
                rank.min(u16::MAX as usize) as u16,
            );
        }
    }
    let fallback_kind = match code.len() {
        2 => SpanKind::Primary2,
        3 => SpanKind::Primary3,
        _ => SpanKind::Primary4,
    };
    (fallback_kind, false, code.len() == 2, FALLBACK_CHAR_RANK)
}

/// Derive a character's 2-key code (`Primary2` / `Stem2`, or first 2 chars of its primary code).
fn derive_char_2code(dict: &TigerDict, ch: char) -> Option<(String, SpanKind, bool, bool, u16)> {
    let opt = dict.optimal_sentence_code(ch, true)?;
    let code2 = if opt.len() == 2 {
        opt
    } else if opt.len() > 2 && opt.is_ascii() {
        opt[..2].to_string()
    } else {
        return None;
    };
    let (kind, is_explicit_short, cruise_only, rank) = lookup_char_code_meta(dict, ch, &code2);
    Some((code2, kind, is_explicit_short, cruise_only, rank))
}

/// Derive a character's standard optimal sentence code (`2/3/4` keys).
fn derive_char_std_code(dict: &TigerDict, ch: char) -> Option<(String, SpanKind, bool, bool, u16)> {
    let code = dict.optimal_sentence_code(ch, false)?;
    if !(2..=4).contains(&code.len()) || !code.is_ascii() {
        return None;
    }
    let (kind, is_explicit_short, cruise_only, rank) = lookup_char_code_meta(dict, ch, &code);
    Some((code, kind, is_explicit_short, cruise_only, rank))
}

fn build_overlay_phrase_for_mode(
    surface: &str,
    chars: &[char],
    weight: f64,
    dict: &TigerDict,
    two_code_mode: bool,
) -> Option<(String, OverlayPhrase)> {
    let mut full_code = String::with_capacity(chars.len() * if two_code_mode { 2 } else { 3 });
    let mut steps: Vec<OverlayPhraseChar> = Vec::with_capacity(chars.len());
    let mut requires_stem2 = false;

    for &ch in chars {
        let (code, kind, is_explicit_short, cruise_only, dict_rank) = if two_code_mode {
            derive_char_2code(dict, ch)?
        } else {
            derive_char_std_code(dict, ch)?
        };
        let code_start = full_code.len();
        full_code.push_str(&code);
        let code_end = full_code.len();
        if code_end > u8::MAX as usize {
            return None;
        }
        if cruise_only || kind == SpanKind::Stem2 || (two_code_mode && !is_explicit_short) {
            requires_stem2 = true;
        }
        steps.push(OverlayPhraseChar {
            ch,
            code_start: code_start as u8,
            code_end: code_end as u8,
            kind,
            is_explicit_short,
            cruise_only,
            dict_rank,
        });
    }

    Some((
        full_code,
        OverlayPhrase {
            surface: surface.to_string(),
            weight,
            chars: steps,
            requires_stem2,
        },
    ))
}

fn build_pack_overlay(packs: &[&LoadedPack], dict: &TigerDict) -> PackOverlay {
    let mut en_exact: HashMap<String, EnEntry> = HashMap::new();
    let mut en_prefixes: HashSet<String> = HashSet::new();
    let mut max_en_len = 0usize;

    let mut zh_phrases_short: HashMap<[char; 6], f64> = HashMap::new();
    let mut all_zh_phrases: HashMap<String, f64> = HashMap::new();

    for pack in packs {
        for entry in &pack.en_entries {
            max_en_len = max_en_len.max(entry.lower.len());
            en_exact
                .entry(entry.lower.clone())
                .and_modify(|cur| {
                    if entry.log_prob > cur.log_prob {
                        *cur = entry.clone();
                    }
                })
                .or_insert_with(|| entry.clone());
        }
        for (phrase, weight) in &pack.zh_phrases {
            all_zh_phrases
                .entry(phrase.clone())
                .and_modify(|cur| *cur = cur.max(*weight))
                .or_insert(*weight);
        }
    }

    for lower in en_exact.keys() {
        if lower
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'-' | b'_'))
        {
            for end in 1..=lower.len() {
                en_prefixes.insert(lower[..end].to_string());
            }
        }
    }

    let mut pair_cohesion: HashMap<(char, char), f32> = HashMap::new();
    let mut max_pair_cohesion_first: HashMap<char, f32> = HashMap::new();
    let mut phrase_buckets: HashMap<String, Vec<OverlayPhrase>> = HashMap::new();
    let mut max_phrase_code_len = 0usize;

    for (phrase, &weight) in &all_zh_phrases {
        let chars: Vec<char> = phrase.chars().collect();
        let wlen = chars.len();
        if !(2..=MAX_PHRASE_CHAR_LEN).contains(&wlen) {
            continue;
        }
        let clamped_w = weight.clamp(MIN_PACK_PHRASE_W, MAX_PACK_PHRASE_W);

        if wlen <= MAX_PHRASE_CHAR_LEN {
            let mut key = ['\0'; 6];
            for (i, &c) in chars.iter().enumerate() {
                key[i] = c;
            }
            zh_phrases_short
                .entry(key)
                .and_modify(|cur| *cur = cur.max(clamped_w))
                .or_insert(clamped_w);

            // Mirror `ZhLm::rebuild_pair_cohesion_index` thresholds.
            let eff0 = if wlen == 2 {
                clamped_w as f32
            } else {
                (0.78 * clamped_w) as f32
            };
            if eff0 >= 0.80 {
                pair_cohesion
                    .entry((chars[0], chars[1]))
                    .and_modify(|v| *v = v.max(eff0))
                    .or_insert(eff0);
                max_pair_cohesion_first
                    .entry(chars[0])
                    .and_modify(|v| *v = v.max(eff0))
                    .or_insert(eff0);
            }
            if wlen >= 3 {
                let eff2 = (0.70 * clamped_w) as f32;
                if eff2 >= 0.85 {
                    pair_cohesion
                        .entry((chars[1], chars[2]))
                        .and_modify(|v| *v = v.max(eff2))
                        .or_insert(eff2);
                    max_pair_cohesion_first
                        .entry(chars[1])
                        .and_modify(|v| *v = v.max(eff2))
                        .or_insert(eff2);
                }
            }
            if wlen >= 4 {
                let eff3 = (0.70 * clamped_w) as f32;
                if eff3 >= 0.85 {
                    for win in chars[2..].windows(2) {
                        pair_cohesion
                            .entry((win[0], win[1]))
                            .and_modify(|v| *v = v.max(eff3))
                            .or_insert(eff3);
                        max_pair_cohesion_first
                            .entry(win[0])
                            .and_modify(|v| *v = v.max(eff3))
                            .or_insert(eff3);
                    }
                }
            }
        }

        // Index `std` key first, then `2code`-only shortcut key (strictly gated on `enable_1jian_stem2`).
        let key_std = build_overlay_phrase_for_mode(phrase, &chars, clamped_w, dict, false);
        let key_2code = build_overlay_phrase_for_mode(phrase, &chars, clamped_w, dict, true);

        let mut inserted_std_code: Option<String> = None;
        if let Some((code_std, op_std)) = key_std {
            max_phrase_code_len = max_phrase_code_len.max(code_std.len());
            inserted_std_code = Some(code_std.clone());
            phrase_buckets.entry(code_std).or_default().push(op_std);
        }
        if let Some((code_2, mut op_2)) = key_2code {
            if inserted_std_code.as_deref() != Some(code_2.as_str()) {
                // Any distinct 2-code shortcut must never fire in standard mode (`!enable_1jian_stem2`).
                op_2.requires_stem2 = true;
                max_phrase_code_len = max_phrase_code_len.max(code_2.len());
                phrase_buckets.entry(code_2).or_default().push(op_2);
            }
        }
    }

    let mut phrase_by_code: HashMap<String, Vec<OverlayPhrase>> =
        HashMap::with_capacity(phrase_buckets.len());
    for (code, mut list) in phrase_buckets {
        list.sort_by(|a, b| {
            b.weight
                .total_cmp(&a.weight)
                .then_with(|| a.requires_stem2.cmp(&b.requires_stem2))
                .then_with(|| a.surface.cmp(&b.surface))
        });
        let mut kept: Vec<OverlayPhrase> =
            Vec::with_capacity(list.len().min(MAX_OVERLAY_PHRASES_PER_CODE * 2));
        let mut std_count = 0usize;
        let mut stem2_count = 0usize;
        for op in list {
            if kept.iter().any(|existing| existing.surface == op.surface) {
                continue;
            }
            if op.requires_stem2 {
                if stem2_count >= MAX_OVERLAY_PHRASES_PER_CODE {
                    continue;
                }
                stem2_count += 1;
            } else {
                if std_count >= MAX_OVERLAY_PHRASES_PER_CODE {
                    continue;
                }
                std_count += 1;
            }
            kept.push(op);
            if std_count >= MAX_OVERLAY_PHRASES_PER_CODE
                && stem2_count >= MAX_OVERLAY_PHRASES_PER_CODE
            {
                break;
            }
        }
        if !kept.is_empty() {
            phrase_by_code.insert(code, kept);
        }
    }

    PackOverlay {
        en_exact,
        en_prefixes,
        zh_phrases_short,
        pair_cohesion,
        max_pair_cohesion_first,
        phrase_by_code,
        max_phrase_code_len,
        max_en_len,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("tiger_packs_{tag}_{}_{}", std::process::id(), nanos));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn test_discover_directory_dropin_and_user_override() {
        let data_dir = temp_dir("data");
        let user_dir = temp_dir("user");

        // Data directory pack: `developer`
        let dev_dir = data_dir.join("packs/developer");
        fs::create_dir_all(&dev_dir).unwrap();
        fs::write(
            dev_dir.join("manifest.json"),
            r#"{"id":"developer","name":"Dev Pack","description":"Tech","version":"1.0","en_lexicon":"en.tsv","zh_phrases":"zh.tsv"}"#,
        )
        .unwrap();
        fs::write(dev_dir.join("en.tsv"), "rust\tRust\t-5.05\ngithub\tGitHub\t-5.05\n").unwrap();
        fs::write(dev_dir.join("zh.tsv"), "词库\t2.12\n内核态\t2.18\n").unwrap();

        // Data drop-in `.dict.yaml` pack: `medical`
        fs::write(
            data_dir.join("packs/medical.dict.yaml"),
            "---\nname: medical\n...\n心肌梗死\t100000\n",
        )
        .unwrap();

        // User override for `developer` + drop-in `.tsv` pack `custom_en`
        let user_dev_dir = user_dir.join("packs/developer");
        fs::create_dir_all(&user_dev_dir).unwrap();
        fs::write(
            user_dev_dir.join("manifest.json"),
            r#"{"id":"developer","name":"User Dev Override","version":"2.0","en_lexicon":"en.tsv","zh_phrases":"zh.tsv"}"#,
        )
        .unwrap();
        fs::write(user_dev_dir.join("en.tsv"), "tokio\tTokio\t-5.10\n").unwrap();
        fs::write(user_dev_dir.join("zh.tsv"), "词库\t2.15\n").unwrap();
        fs::write(
            user_dir.join("packs/custom_en.tsv"),
            "serde\tSerde\t-5.20\n",
        )
        .unwrap();

        let mgr = PackManager::discover(&data_dir, Some(&user_dir));
        let infos = mgr.list_packs();
        assert_eq!(infos.len(), 3);
        let dev = infos.iter().find(|p| p.id == "developer").unwrap();
        assert_eq!(dev.name, "User Dev Override");
        assert_eq!(dev.version, "2.0");
        assert_eq!(dev.en_word_count, 1);
        assert_eq!(dev.zh_phrase_count, 1);
        assert!(!dev.enabled);

        let med = infos.iter().find(|p| p.id == "medical").unwrap();
        assert_eq!(med.zh_phrase_count, 1);

        let custom = infos.iter().find(|p| p.id == "custom_en").unwrap();
        assert_eq!(custom.en_word_count, 1);

        let dict = TigerDict::from_yaml(
            "...\n词\t50000\tsz\n库\t50000\txyc\n库\t256\txy\n",
        )
        .unwrap();
        let r0 = mgr.revision();
        assert_eq!(r0, 1);

        let updated = mgr.set_enabled_packs(&["developer".to_string()], &dict);
        assert!(updated.iter().find(|p| p.id == "developer").unwrap().enabled);
        assert_eq!(mgr.revision(), 2);

        let ov = mgr.snapshot_overlay();
        assert_eq!(ov.lookup_en("tokio").map(|e| e.surface.as_str()), Some("Tokio"));
        assert!(ov.lookup_en("tokio").unwrap().is_tech);
        assert!(ov.has_en_prefix("tok"));
        assert!(ov.zh_phrase_weight(&['词', '库', '\0', '\0', '\0', '\0']).is_some());
        assert!(
            !ov.lookup_phrases("szxy").is_empty() || !ov.lookup_phrases("szxyc").is_empty(),
            "expected phrase_by_code entry for 词库"
        );

        // Idempotent call does not bump revision
        mgr.set_enabled_packs(&["developer".to_string()], &dict);
        assert_eq!(mgr.revision(), 2);

        // Disabling bumps revision and clears overlay
        mgr.set_enabled_packs(&[], &dict);
        assert_eq!(mgr.revision(), 3);
        assert!(mgr.snapshot_overlay().is_empty());

        let _ = fs::remove_dir_all(&data_dir);
        let _ = fs::remove_dir_all(&user_dir);
    }

    #[test]
    fn test_p0_phrase_weights_6char_is_tech_and_2code_std_gate() {
        let data_dir = temp_dir("p0_phrases");
        let pack_dir = data_dir.join("packs/tech_test");
        fs::create_dir_all(&pack_dir).unwrap();
        fs::write(
            pack_dir.join("manifest.json"),
            r#"{"id":"tech_test","name":"Tech","en_lexicon":"en.tsv","zh_phrases":"zh.tsv"}"#,
        )
        .unwrap();
        fs::write(
            pack_dir.join("en.tsv"),
            "qwen3\tQwen3\t-5.10\t1\nfoo\tfoo\t-6.20\t0\nbar\tBar\t-5.80\n",
        )
        .unwrap();
        // Include a high-weight phrase (> 1.90 -> clamped to MAX_PACK_PHRASE_W = 1.90),
        // an unweighted phrase (DEFAULT_PACK_PHRASE_W = 1.35), and a 6-char phrase!
        fs::write(
            pack_dir.join("zh.tsv"),
            "词库\t2.50\n内存池\n人工智能技术\t1.85\n",
        )
        .unwrap();

        let mgr = PackManager::discover(&data_dir, None);
        // `词` is explicit 2-code `sz`; `库` is 3-code `xyc` (derived 2-prefix `xy` is NOT explicit short!).
        let dict = TigerDict::from_yaml(
            "...\n词\t50000\tsz\n库\t50000\txyc\n内\t50000\taaa\n存\t50000\tbbb\n池\t50000\tccc\n",
        )
        .unwrap();
        let (ov, rev) = mgr.resolve_overlay(&["tech_test".to_string()], &dict);
        assert!(rev >= 2);
        // 4th column `is_tech` parsing (`1` / `0` / omitted default `true`)
        assert!(ov.lookup_en("qwen3").unwrap().is_tech);
        assert!(!ov.lookup_en("foo").unwrap().is_tech);
        assert!(ov.lookup_en("bar").unwrap().is_tech);

        // Monotonic W clamps: MAX_PACK_PHRASE_W == 1.90 (< 2.08), DEFAULT == 1.35, 6-char supported!
        let w_ciku = ov.zh_phrase_weight(&['词', '库', '\0', '\0', '\0', '\0']).unwrap();
        assert!((w_ciku - 1.90).abs() < 1e-12);
        let w_nc = ov.zh_phrase_weight(&['内', '存', '池', '\0', '\0', '\0']).unwrap();
        assert!((w_nc - 1.35).abs() < 1e-12);
        let w_6 = ov
            .zh_phrase_weight(&['人', '工', '智', '能', '技', '术'])
            .unwrap();
        assert!((w_6 - 1.85).abs() < 1e-12);

        // `2code` shortcut `szxy` has `requires_stem2 == true` (NEVER leaks into standard mode!),
        // while `std` key `szxyc` has `requires_stem2 == false` and accurate `is_explicit_short`.
        let p_2code = ov.lookup_phrases("szxy");
        assert_eq!(p_2code.len(), 1);
        assert!(p_2code[0].requires_stem2, "2code shortcut must require stem2");
        assert!(p_2code[0].chars[0].is_explicit_short);
        assert!(!p_2code[0].chars[1].is_explicit_short);

        let p_std = ov.lookup_phrases("szxyc");
        assert_eq!(p_std.len(), 1);
        assert!(!p_std[0].requires_stem2, "std key must work in standard mode");

        // Fallback char missing from `by_code` gets conservative rank 64 (never rank 1).
        let (_, is_exp, _, fb_rank) = lookup_char_code_meta(&dict, '龍', "zz");
        assert!(!is_exp);
        assert_eq!(fb_rank, 64);

        let _ = fs::remove_dir_all(&data_dir);
    }

    #[test]
    fn test_p1_6_pack_id_validation_path_traversal_and_symlink_escape_rejected() {
        let root = temp_dir("p1_6_sec");
        let data_dir = root.join("data");
        let packs_dir = data_dir.join("packs");
        fs::create_dir_all(&packs_dir).unwrap();

        // Secret file outside pack directory
        let outside_file = root.join("secret.tsv");
        fs::write(&outside_file, "secret\tSecret\t-4.0\t1\n").unwrap();

        // 1. Invalid pack_id containing `..` or `/`
        let bad_id_dir = packs_dir.join("bad_id_pack");
        fs::create_dir_all(&bad_id_dir).unwrap();
        fs::write(
            bad_id_dir.join("manifest.json"),
            r#"{"id":"../evil","name":"Evil"}"#,
        )
        .unwrap();

        // 2. Relative `../` traversal in `en_lexicon`
        let trav_dir = packs_dir.join("trav_pack");
        fs::create_dir_all(&trav_dir).unwrap();
        fs::write(
            trav_dir.join("manifest.json"),
            r#"{"id":"trav_pack","en_lexicon":"../../../secret.tsv"}"#,
        )
        .unwrap();

        // 3. Absolute path in `zh_phrases`
        let abs_dir = packs_dir.join("abs_pack");
        fs::create_dir_all(&abs_dir).unwrap();
        fs::write(
            abs_dir.join("manifest.json"),
            format!(
                r#"{{"id":"abs_pack","en_lexicon":"{}"}}"#,
                outside_file.to_string_lossy().replace('\\', "\\\\")
            ),
        )
        .unwrap();

        // 4. Symlink escape inside pack directory pointing outside (Unix)
        #[cfg(unix)]
        {
            let sym_dir = packs_dir.join("sym_pack");
            fs::create_dir_all(&sym_dir).unwrap();
            fs::write(
                sym_dir.join("manifest.json"),
                r#"{"id":"sym_pack","en_lexicon":"leak.tsv"}"#,
            )
            .unwrap();
            std::os::unix::fs::symlink(&outside_file, sym_dir.join("leak.tsv")).unwrap();
        }

        // 5. Valid pack must still load cleanly
        let ok_dir = packs_dir.join("valid_pack");
        fs::create_dir_all(&ok_dir).unwrap();
        fs::write(
            ok_dir.join("manifest.json"),
            r#"{"id":"valid_pack","en_lexicon":"ok.tsv"}"#,
        )
        .unwrap();
        fs::write(ok_dir.join("ok.tsv"), "tokio\tTokio\t-5.0\t1\n").unwrap();

        let mgr = PackManager::discover(&data_dir, None);
        let ids: Vec<String> = mgr.list_packs().into_iter().map(|p| p.id).collect();
        assert_eq!(ids, vec!["valid_pack".to_string()]);
        assert!(!is_valid_pack_id("../evil"));
        assert!(!is_valid_pack_id("bad/id"));
        assert!(!is_valid_pack_id(&"a".repeat(65)));
        assert!(is_valid_pack_id("dev-pack_v1.0"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_r2_register_pack_from_tsv_dropin_alnum_and_separate_std_stem2_caps() {
        // 1. `parse_dropin_tsv` accepts alphanumeric/dotted/hyphenated EN keys (`qwen3`, `next.js`, `utf-8`).
        let dropin = "\
qwen3\tQwen3\t-5.10\t1
next.js\tNext.js\t-5.20\t1
utf-8\tUTF-8\t-5.30\t1
词库\t1.75
";
        let (en_entries, zh_phrases) = parse_dropin_tsv(dropin);
        let en_keys: Vec<&str> = en_entries.iter().map(|e| e.lower.as_str()).collect();
        assert_eq!(en_keys, vec!["next.js", "qwen3", "utf-8"]);
        assert_eq!(zh_phrases.len(), 1);
        assert_eq!(zh_phrases[0].0, "词库");

        // 2. `register_pack_from_tsv` validates `pack_id`, registers in-memory, and rebuilds active overlay.
        let dict = TigerDict::from_yaml(
            "...\n甲\t50000\tab\n乙\t50000\tcd\n丙\t50000\tabx\n丁\t50000\tcdx\n戊\t50000\taby\n己\t50000\tcdy\n庚\t50000\tabz\n辛\t50000\tcdz\n壬\t50000\tabw\n癸\t50000\tcdw\n子\t50000\tabv\n丑\t50000\tcdv\n寅\t50000\tabu\n卯\t50000\tcdu\n",
        )
        .unwrap();
        let mgr = PackManager::empty();
        assert!(
            mgr.register_pack_from_tsv(r#"{"id":"../bad"}"#, None, None, &dict)
                .is_err()
        );

        let info1 = mgr
            .register_pack_from_tsv(
                r#"{"id":"wasm_dev","name":"WASM Dev","version":"1.0"}"#,
                Some("qwen3\tQwen3\t-5.10\t1\n"),
                Some("甲乙\t1.60\n"),
                &dict,
            )
            .expect("register wasm_dev");
        assert_eq!(info1.id, "wasm_dev");
        assert_eq!(info1.en_word_count, 1);
        assert_eq!(info1.zh_phrase_count, 1);
        assert!(!info1.enabled);

        mgr.set_enabled_packs(&["wasm_dev".to_string()], &dict);
        let rev_before = mgr.revision();
        assert_eq!(
            mgr.snapshot_overlay()
                .lookup_en("qwen3")
                .map(|e| e.surface.as_str()),
            Some("Qwen3")
        );

        // Re-registering an already-enabled pack invalidates cache and rebuilds overlay immediately.
        let info2 = mgr
            .register_pack_from_tsv(
                r#"{"id":"wasm_dev","name":"WASM Dev v2","version":"2.0"}"#,
                Some("next.js\tNext.js\t-5.05\t1\n"),
                // 6 higher-weight `2code`-only phrases (`requires_stem2 = true`) colliding on `abcd`
                // PLUS 1 lower-weight `std` phrase (`甲乙`, `requires_stem2 = false`) on `abcd`!
                Some(
                    "丙丁\t1.90\n戊己\t1.89\n庚辛\t1.88\n壬癸\t1.87\n子丑\t1.86\n寅卯\t1.85\n甲乙\t1.20\n",
                ),
                &dict,
            )
            .expect("re-register wasm_dev");
        assert!(info2.enabled);
        assert_eq!(info2.version, "2.0");
        assert!(mgr.revision() > rev_before);

        let ov = mgr.snapshot_overlay();
        assert!(ov.lookup_en("qwen3").is_none());
        assert_eq!(
            ov.lookup_en("next.js").map(|e| e.surface.as_str()),
            Some("Next.js")
        );
        assert!(ov.has_en_prefix("next."));

        // Separate top-6 caps: the 6 higher-weight `requires_stem2` phrases on `abcd` MUST NOT
        // crowd out the `std` (`!requires_stem2`) phrase `"甲乙"`!
        let abcd = ov.lookup_phrases("abcd");
        let std_hits: Vec<&str> = abcd
            .iter()
            .filter(|p| !p.requires_stem2)
            .map(|p| p.surface.as_str())
            .collect();
        let stem2_hits: Vec<&str> = abcd
            .iter()
            .filter(|p| p.requires_stem2)
            .map(|p| p.surface.as_str())
            .collect();
        assert_eq!(std_hits, vec!["甲乙"]);
        assert_eq!(stem2_hits.len(), 6);
    }
}
