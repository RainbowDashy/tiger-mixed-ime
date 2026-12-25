#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};

use serde::Deserialize;
use tiger_types::{InputScheme, PackInfo, SpanKind};

use crate::dict::{parse_rime_yaml, TigerDict};
use crate::lexicon::{parse_en_tsv, EnEntry};
use crate::lm::is_cjk_char;

const DEFAULT_PACK_PHRASE_W: f64 = 1.35;
const MIN_PACK_PHRASE_W: f64 = 0.40;
const MAX_PACK_PHRASE_W: f64 = 1.90;
const MAX_OVERLAY_PHRASES_PER_CODE: usize = 6;
const MAX_PHRASE_CHAR_LEN: usize = 6;
const MAX_SUBSET_OVERLAY_CACHE: usize = 64;
const FALLBACK_CHAR_RANK: u16 = 64;

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
struct PackManifest {
    id: String, name: String, description: String, version: String,
    en_lexicon: Option<String>, zh_phrases: Option<String>,
}

#[derive(Debug, Clone)]
struct LoadedPack {
    id: String, name: String, description: String, version: String,
    en_entries: Vec<EnEntry>, zh_phrases: Vec<(String, f64)>,
}

impl LoadedPack {
    fn to_info(&self, enabled: bool) -> PackInfo {
        PackInfo {
            id: self.id.clone(), name: self.name.clone(), description: self.description.clone(),
            version: self.version.clone(), en_word_count: self.en_entries.len(),
            zh_phrase_count: self.zh_phrases.len(), enabled,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OverlayPhraseChar {
    pub ch: char, pub code_start: u8, pub code_end: u8, pub kind: SpanKind,
    pub is_explicit_short: bool, pub cruise_only: bool, pub dict_rank: u16,
}

#[derive(Debug, Clone)]
pub struct OverlayPhrase {
    pub surface: String, pub weight: f64, pub chars: Vec<OverlayPhraseChar>, pub requires_stem2: bool,
}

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
    pub fn empty_ref() -> &'static Self { EMPTY_PACK_OVERLAY.get_or_init(Self::default) }
    pub fn is_empty(&self) -> bool { self.en_exact.is_empty() && self.zh_phrases_short.is_empty() && self.phrase_by_code.is_empty() }
    pub fn lookup_en(&self, lower: &str) -> Option<&EnEntry> {
        (!self.en_exact.is_empty() && lower.len() <= self.max_en_len).then(|| self.en_exact.get(lower)).flatten()
    }
    pub fn has_en_prefix(&self, p: &str) -> bool { !self.en_prefixes.is_empty() && p.len() <= self.max_en_len && self.en_prefixes.contains(p) }
    pub fn zh_phrase_weight(&self, key: &[char; 6]) -> Option<f64> { (!self.zh_phrases_short.is_empty()).then(|| self.zh_phrases_short.get(key).copied()).flatten() }
    pub fn max_pair_cohesion(&self, c1: char) -> f32 { self.max_pair_cohesion_first.get(&c1).copied().unwrap_or(0.0) }
    pub fn pair_cohesion(&self, c1: char, c2: char) -> f32 { self.pair_cohesion.get(&(c1, c2)).copied().unwrap_or(0.0) }
    pub fn lookup_phrases(&self, raw_code: &str) -> &[OverlayPhrase] {
        if self.phrase_by_code.is_empty() || raw_code.len() > self.max_phrase_code_len { &[] }
        else { self.phrase_by_code.get(raw_code).map_or(&[], Vec::as_slice) }
    }
}

struct ActivePackState {
    packs: BTreeMap<String, LoadedPack>,
    packs_version: u64,
    enabled_ids: Vec<String>,
    overlay: Arc<PackOverlay>,
    subset_cache: HashMap<(InputScheme, Vec<String>), (Arc<PackOverlay>, u64)>,
}

pub struct PackManager {
    empty_overlay: Arc<PackOverlay>,
    active: RwLock<ActivePackState>,
    revision: AtomicU64,
    next_subset_rev: AtomicU64,
}

impl PackManager {
    pub fn empty() -> Self { Self::from_packs(BTreeMap::new()) }

    pub fn discover(data_dir: &Path, user_dir: Option<&Path>) -> Self {
        let mut packs = BTreeMap::new();
        discover_packs_in_dir(&data_dir.join("packs"), &mut packs);
        if let Some(udir) = user_dir { discover_packs_in_dir(&udir.join("packs"), &mut packs); }
        Self::from_packs(packs)
    }

    fn from_packs(packs: BTreeMap<String, LoadedPack>) -> Self {
        let empty = Arc::new(PackOverlay::default());
        Self {
            empty_overlay: Arc::clone(&empty),
            active: RwLock::new(ActivePackState { packs, packs_version: 1, enabled_ids: Vec::new(), overlay: empty, subset_cache: HashMap::new() }),
            revision: AtomicU64::new(1),
            next_subset_rev: AtomicU64::new(2),
        }
    }

    fn read_state(&self) -> RwLockReadGuard<'_, ActivePackState> { self.active.read().unwrap_or_else(|p| p.into_inner()) }
    fn write_state(&self) -> RwLockWriteGuard<'_, ActivePackState> { self.active.write().unwrap_or_else(|p| p.into_inner()) }

    fn normalize_sorted_ids(packs: &BTreeMap<String, LoadedPack>, pack_ids: &[String]) -> Vec<String> {
        let mut out: Vec<String> = pack_ids.iter().map(|s| s.trim()).filter(|id| !id.is_empty() && packs.contains_key(*id)).map(str::to_string).collect();
        out.sort();
        out.dedup();
        out
    }

    pub fn register_pack_from_tsv(&self, manifest_json: &str, en_tsv: Option<&str>, zh_tsv: Option<&str>, dict: &TigerDict) -> Result<PackInfo, String> {
        let manifest: PackManifest = serde_json::from_str(manifest_json).map_err(|e| format!("Invalid pack manifest JSON: {e}"))?;
        let loaded = parse_manifest_pack(manifest, None, en_tsv, zh_tsv).ok_or_else(|| "Invalid pack_id".to_string())?;
        let mut info = loaded.to_info(false);
        let id = info.id.clone();
        let mut guard = self.write_state();
        guard.packs.insert(id.clone(), loaded);
        guard.packs_version = guard.packs_version.wrapping_add(1);
        guard.subset_cache.clear();
        info.enabled = guard.enabled_ids.iter().any(|eid| eid == &id);
        if info.enabled {
            let key = Self::normalize_sorted_ids(&guard.packs, &guard.enabled_ids);
            if key.is_empty() {
                guard.overlay = Arc::clone(&self.empty_overlay);
            } else {
                let selected: Vec<&LoadedPack> = key.iter().filter_map(|pid| guard.packs.get(pid)).collect();
                let built = Arc::new(build_pack_overlay(&selected, dict));
                let rev = self.next_subset_rev.fetch_add(1, Ordering::AcqRel);
                guard.subset_cache.insert((dict.scheme(), key), (Arc::clone(&built), rev));
                guard.overlay = built;
            }
            self.revision.fetch_add(1, Ordering::AcqRel);
        }
        Ok(info)
    }

    pub fn resolve_overlay(&self, enabled_packs: &[String], dict: &TigerDict) -> (Arc<PackOverlay>, u64) {
        if enabled_packs.is_empty() { return (Arc::clone(&self.empty_overlay), 1); }
        let scheme = dict.scheme();
        loop {
            let (key, selected_owned, snap_version) = {
                let guard = self.read_state();
                let key = Self::normalize_sorted_ids(&guard.packs, enabled_packs);
                if key.is_empty() { return (Arc::clone(&self.empty_overlay), 1); }
                let cache_key = (scheme, key.clone());
                if let Some((ov, rev)) = guard.subset_cache.get(&cache_key) { return (Arc::clone(ov), *rev); }
                let selected: Vec<LoadedPack> = key.iter().filter_map(|id| guard.packs.get(id).cloned()).collect();
                (key, selected, guard.packs_version)
            };
            let refs: Vec<&LoadedPack> = selected_owned.iter().collect();
            let built = Arc::new(build_pack_overlay(&refs, dict));
            let mut guard = self.write_state();
            if guard.packs_version != snap_version { continue; }
            let cache_key = (scheme, key);
            if let Some((ov, rev)) = guard.subset_cache.get(&cache_key) { return (Arc::clone(ov), *rev); }
            let rev = self.next_subset_rev.fetch_add(1, Ordering::AcqRel);
            if guard.subset_cache.len() >= MAX_SUBSET_OVERLAY_CACHE { guard.subset_cache.clear(); }
            guard.subset_cache.insert(cache_key, (Arc::clone(&built), rev));
            return (built, rev);
        }
    }

    pub fn revision(&self) -> u64 { self.revision.load(Ordering::Acquire) }
    pub fn snapshot_overlay(&self) -> Arc<PackOverlay> { Arc::clone(&self.read_state().overlay) }
    pub fn enabled_packs(&self) -> Vec<String> { self.read_state().enabled_ids.clone() }

    pub fn list_packs(&self) -> Vec<PackInfo> {
        let guard = self.read_state();
        let enabled_set: HashSet<&str> = guard.enabled_ids.iter().map(String::as_str).collect();
        guard.packs.values().map(|p| p.to_info(enabled_set.contains(p.id.as_str()))).collect()
    }

    pub fn set_enabled_packs(&self, pack_ids: &[String], dict: &TigerDict) -> Vec<PackInfo> {
        let normalized: Vec<String> = {
            let guard = self.read_state();
            let mut seen = HashSet::new();
            let norm: Vec<String> = pack_ids.iter().map(|s| s.trim())
                .filter(|id| !id.is_empty() && guard.packs.contains_key(*id) && seen.insert(*id))
                .map(str::to_string).collect();
            if guard.enabled_ids == norm { drop(guard); return self.list_packs(); }
            norm
        };
        let (new_overlay, _) = self.resolve_overlay(&normalized, dict);
        let mut guard = self.write_state();
        if guard.enabled_ids != normalized {
            guard.enabled_ids = normalized;
            guard.overlay = new_overlay;
            self.revision.fetch_add(1, Ordering::AcqRel);
        }
        drop(guard);
        self.list_packs()
    }
}

fn discover_packs_in_dir(packs_dir: &Path, out: &mut BTreeMap<String, LoadedPack>) {
    let Ok(entries) = fs::read_dir(packs_dir) else { return };
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|d| d.path())).collect();
    paths.sort();
    for path in paths {
        let loaded = if path.is_dir() { load_dir_pack(&path) } else if path.is_file() { load_single_file_pack(&path) } else { None };
        if let Some(pack) = loaded { out.insert(pack.id.clone(), pack); }
    }
}

fn is_valid_pack_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 64 && !id.contains("..") && id.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

fn parse_manifest_pack(manifest: PackManifest, fallback_id: Option<&str>, en_raw: Option<&str>, zh_raw: Option<&str>) -> Option<LoadedPack> {
    let id_raw = manifest.id.trim();
    let id = if id_raw.is_empty() { fallback_id?.trim() } else { id_raw }.to_string();
    if !is_valid_pack_id(&id) { return None; }
    let is_yaml = manifest.zh_phrases.as_deref().is_some_and(|p| p.trim().ends_with(".yaml"));
    let name = if manifest.name.trim().is_empty() { id.clone() } else { manifest.name.trim().to_string() };
    let en_entries = en_raw.map(parse_pack_en_tsv).unwrap_or_default();
    let zh_phrases = zh_raw.map(|r| if is_yaml { parse_rime_phrase_yaml(r) } else { parse_pack_zh_tsv(r) }).unwrap_or_default();
    Some(LoadedPack { id, name, description: manifest.description, version: manifest.version, en_entries, zh_phrases })
}

fn read_confined_pack_file(dir: &Path, rel: Option<&str>) -> Result<Option<String>, ()> {
    let Some(rel) = rel.map(str::trim).filter(|s| !s.is_empty()) else { return Ok(None) };
    let rel_path = Path::new(rel);
    if rel_path.is_absolute() || rel_path.components().any(|c| !matches!(c, std::path::Component::Normal(_) | std::path::Component::CurDir)) {
        return Err(());
    }
    let canonical_dir = fs::canonicalize(dir).map_err(|_| ())?;
    let candidate = dir.join(rel_path);
    if fs::symlink_metadata(&candidate).is_err() { return Ok(None); }
    let canonical_target = fs::canonicalize(&candidate).map_err(|_| ())?;
    if !canonical_target.starts_with(&canonical_dir) || !canonical_target.is_file() { return Err(()); }
    Ok(fs::read_to_string(&canonical_target).ok())
}

fn load_dir_pack(dir: &Path) -> Option<LoadedPack> {
    let manifest: PackManifest = serde_json::from_str(&fs::read_to_string(dir.join("manifest.json")).ok()?).ok()?;
    let en_raw = read_confined_pack_file(dir, manifest.en_lexicon.as_deref()).ok()?;
    let zh_raw = read_confined_pack_file(dir, manifest.zh_phrases.as_deref()).ok()?;
    parse_manifest_pack(manifest, dir.file_name().and_then(|n| n.to_str()), en_raw.as_deref(), zh_raw.as_deref())
}

fn load_single_file_pack(path: &Path) -> Option<LoadedPack> {
    let fname = path.file_name()?.to_str()?;
    let (stem, is_yaml) = fname.strip_suffix(".dict.yaml").map(|s| (s, true)).or_else(|| fname.strip_suffix(".tsv").map(|s| (s, false)))?;
    if !is_valid_pack_id(stem) { return None; }
    let content = fs::read_to_string(path).ok()?;
    let (en_entries, zh_phrases, description) = if is_yaml {
        (Vec::new(), parse_rime_phrase_yaml(&content), format!("Rime dictionary pack ({fname})"))
    } else {
        let (en, zh) = parse_dropin_tsv(&content);
        (en, zh, format!("Drop-in TSV pack ({fname})"))
    };
    (!en_entries.is_empty() || !zh_phrases.is_empty()).then(|| LoadedPack {
        id: stem.to_string(), name: stem.to_string(), description, version: "1.0.0".to_string(), en_entries, zh_phrases,
    })
}

fn parse_pack_en_tsv(content: &str) -> Vec<EnEntry> {
    let (mut entries, _) = parse_en_tsv(content, true);
    entries.sort_by(|a, b| a.lower.cmp(&b.lower));
    entries
}

fn normalize_phrase_weight(raw_w: f64, char_len: usize) -> f64 {
    if !raw_w.is_finite() || raw_w <= 0.0 { return DEFAULT_PACK_PHRASE_W; }
    let w = if raw_w > 10.0 { 0.155 * (raw_w + 1.0).ln() - 0.20 + 0.22 * (char_len as f64 - 2.0) } else { raw_w };
    w.clamp(MIN_PACK_PHRASE_W, MAX_PACK_PHRASE_W)
}

fn insert_cjk_phrase(by_phrase: &mut HashMap<String, f64>, word: &str, weight_str: Option<&str>) {
    let char_len = word.chars().count();
    if word == "phrase" || !(2..=MAX_PHRASE_CHAR_LEN).contains(&char_len) || !word.chars().all(is_cjk_char) { return; }
    let weight = weight_str.and_then(|s| s.trim().parse::<f64>().ok()).map_or(DEFAULT_PACK_PHRASE_W, |w| normalize_phrase_weight(w, char_len));
    by_phrase.entry(word.to_string()).and_modify(|cur| *cur = cur.max(weight)).or_insert(weight);
}

fn finalize_phrases(by_phrase: HashMap<String, f64>) -> Vec<(String, f64)> {
    let mut out: Vec<(String, f64)> = by_phrase.into_iter().collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

fn parse_pack_zh_tsv(content: &str) -> Vec<(String, f64)> {
    let mut by_phrase = HashMap::new();
    for raw_line in content.lines() {
        let line = raw_line.trim_end_matches('\r').trim();
        if !line.is_empty() && !line.starts_with('#') {
            let mut parts = line.split('\t');
            insert_cjk_phrase(&mut by_phrase, parts.next().unwrap_or("").trim(), parts.next());
        }
    }
    finalize_phrases(by_phrase)
}

fn parse_rime_phrase_yaml(content: &str) -> Vec<(String, f64)> {
    let (cols, body) = parse_rime_yaml(content);
    let mut by_phrase = HashMap::new();
    for (_, line) in body {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') { continue; }
        let parts: Vec<&str> = line.split('\t').collect();
        let word = cols.text.and_then(|i| parts.get(i).copied()).or_else(|| parts.first().copied()).map_or("", str::trim);
        let weight_str = if let Some(wi) = cols.weight {
            parts.get(wi).copied()
        } else if let Some(&p1) = parts.get(1) {
            if p1.trim().parse::<f64>().is_ok() { Some(p1) } else { parts.get(2).copied() }
        } else {
            None
        };
        insert_cjk_phrase(&mut by_phrase, word, weight_str);
    }
    finalize_phrases(by_phrase)
}

fn parse_dropin_tsv(content: &str) -> (Vec<EnEntry>, Vec<(String, f64)>) {
    let (mut en_lines, mut zh_lines) = (String::new(), String::new());
    for raw_line in content.lines() {
        let line = raw_line.trim_end_matches('\r').trim();
        if line.is_empty() || line.starts_with('#') { continue; }
        let parts: Vec<&str> = line.split('\t').collect();
        let col0 = parts[0].trim();
        if col0.is_empty() || col0 == "lower_key" || col0 == "phrase" { continue; }
        if parts.len() >= 3 && col0.bytes().any(|b| b.is_ascii_alphabetic())
            && col0.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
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
    if let Some((rank, e)) = dict.active_entries(code, false).find(|(_, e)| e.ch == ch) {
        return (e.kind, e.is_explicit_short, e.cruise_only_prefix, rank.min(u16::MAX as usize) as u16);
    }
    let kind = match code.len() { 2 => SpanKind::Primary2, 3 => SpanKind::Primary3, _ => SpanKind::Primary4 };
    (kind, false, code.len() == 2, FALLBACK_CHAR_RANK)
}

fn build_overlay_phrase_for_pass(surface: &str, chars: &[char], weight: f64, dict: &TigerDict, two_code_pass: bool) -> Option<(String, OverlayPhrase)> {
    let mut full_code = String::with_capacity(chars.len() * if two_code_pass { 2 } else { 3 });
    let mut steps = Vec::with_capacity(chars.len());
    let mut requires_stem2 = false;
    for &ch in chars {
        let opt = dict.optimal_sentence_code(ch, two_code_pass)?;
        let code = if two_code_pass && opt.len() >= 2 && opt.is_ascii() { opt[..2].to_string() }
            else if !two_code_pass && (2..=4).contains(&opt.len()) && opt.is_ascii() { opt }
            else { return None };
        let (kind, is_explicit_short, cruise_only, dict_rank) = lookup_char_code_meta(dict, ch, &code);
        let code_start = full_code.len();
        full_code.push_str(&code);
        let code_end = full_code.len();
        if code_end > u8::MAX as usize { return None; }
        requires_stem2 |= cruise_only || kind == SpanKind::Stem2 || (two_code_pass && !is_explicit_short);
        steps.push(OverlayPhraseChar { ch, code_start: code_start as u8, code_end: code_end as u8, kind, is_explicit_short, cruise_only, dict_rank });
    }
    Some((full_code, OverlayPhrase { surface: surface.to_string(), weight, chars: steps, requires_stem2 }))
}

fn build_pack_overlay(packs: &[&LoadedPack], dict: &TigerDict) -> PackOverlay {
    let (mut en_exact, mut en_prefixes, mut max_en_len) = (HashMap::<String, EnEntry>::new(), HashSet::new(), 0usize);
    let (mut zh_phrases_short, mut all_zh_phrases) = (HashMap::<[char; 6], f64>::new(), HashMap::<String, f64>::new());
    for pack in packs {
        for entry in &pack.en_entries {
            max_en_len = max_en_len.max(entry.lower.len());
            en_exact.entry(entry.lower.clone()).and_modify(|cur| if entry.log_prob > cur.log_prob { *cur = entry.clone(); }).or_insert_with(|| entry.clone());
        }
        for (phrase, weight) in &pack.zh_phrases {
            all_zh_phrases.entry(phrase.clone()).and_modify(|cur| *cur = cur.max(*weight)).or_insert(*weight);
        }
    }
    for lower in en_exact.keys() {
        if lower.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'-' | b'_')) {
            for end in 1..=lower.len() { en_prefixes.insert(lower[..end].to_string()); }
        }
    }

    let (mut pair_cohesion, mut max_pair_cohesion_first) = (HashMap::<(char, char), f32>::new(), HashMap::<char, f32>::new());
    let mut add_pair = |c1: char, c2: char, eff: f32| {
        pair_cohesion.entry((c1, c2)).and_modify(|v| *v = v.max(eff)).or_insert(eff);
        max_pair_cohesion_first.entry(c1).and_modify(|v| *v = v.max(eff)).or_insert(eff);
    };

    let (mut phrase_buckets, mut max_phrase_code_len) = (HashMap::<String, Vec<OverlayPhrase>>::new(), 0usize);
    for (phrase, &weight) in &all_zh_phrases {
        let chars: Vec<char> = phrase.chars().collect();
        let wlen = chars.len();
        if !(2..=MAX_PHRASE_CHAR_LEN).contains(&wlen) { continue; }
        let clamped_w = weight.clamp(MIN_PACK_PHRASE_W, MAX_PACK_PHRASE_W);
        let mut key = ['\0'; 6];
        for (i, &c) in chars.iter().enumerate() { key[i] = c; }
        zh_phrases_short.entry(key).and_modify(|cur| *cur = cur.max(clamped_w)).or_insert(clamped_w);

        let eff0 = if wlen == 2 { clamped_w as f32 } else { (0.78 * clamped_w) as f32 };
        if eff0 >= 0.80 { add_pair(chars[0], chars[1], eff0); }
        let eff_tail = (0.70 * clamped_w) as f32;
        if wlen >= 3 && eff_tail >= 0.85 {
            for win in chars[1..].windows(2) { add_pair(win[0], win[1], eff_tail); }
        }

        let mut inserted_std = None;
        if let Some((code_std, op_std)) = build_overlay_phrase_for_pass(phrase, &chars, clamped_w, dict, false) {
            max_phrase_code_len = max_phrase_code_len.max(code_std.len());
            inserted_std = Some(code_std.clone());
            phrase_buckets.entry(code_std).or_default().push(op_std);
        }
        if let Some((code_2, mut op_2)) = build_overlay_phrase_for_pass(phrase, &chars, clamped_w, dict, true) {
            if inserted_std.as_deref() != Some(code_2.as_str()) {
                op_2.requires_stem2 = true;
                max_phrase_code_len = max_phrase_code_len.max(code_2.len());
                phrase_buckets.entry(code_2).or_default().push(op_2);
            }
        }
    }

    let mut phrase_by_code = HashMap::with_capacity(phrase_buckets.len());
    for (code, mut list) in phrase_buckets {
        list.sort_by(|a, b| b.weight.total_cmp(&a.weight).then_with(|| a.requires_stem2.cmp(&b.requires_stem2)).then_with(|| a.surface.cmp(&b.surface)));
        let mut kept: Vec<OverlayPhrase> = Vec::with_capacity(list.len().min(MAX_OVERLAY_PHRASES_PER_CODE * 2));
        let (mut std_count, mut stem2_count) = (0usize, 0usize);
        for op in list {
            if kept.iter().any(|ex| ex.surface == op.surface) { continue; }
            let cnt = if op.requires_stem2 { &mut stem2_count } else { &mut std_count };
            if *cnt < MAX_OVERLAY_PHRASES_PER_CODE { *cnt += 1; kept.push(op); }
            if std_count >= MAX_OVERLAY_PHRASES_PER_CODE && stem2_count >= MAX_OVERLAY_PHRASES_PER_CODE { break; }
        }
        if !kept.is_empty() { phrase_by_code.insert(code, kept); }
    }

    PackOverlay { en_exact, en_prefixes, zh_phrases_short, pair_cohesion, max_pair_cohesion_first, phrase_by_code, max_phrase_code_len, max_en_len }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(tag: &str) -> Self {
            let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
            let dir = std::env::temp_dir().join(format!("tiger_packs_{tag}_{}_{nanos}", std::process::id()));
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
        fn write(&self, rel: &str, content: &str) {
            let p = self.0.join(rel);
            if let Some(parent) = p.parent() { fs::create_dir_all(parent).unwrap(); }
            fs::write(p, content).unwrap();
        }
    }
    impl Drop for TempDir { fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); } }

    #[test]
    fn test_discover_directory_dropin_and_user_override() {
        let (data_dir, user_dir) = (TempDir::new("data"), TempDir::new("user"));
        data_dir.write("packs/developer/manifest.json", r#"{"id":"developer","name":"Dev Pack","description":"Tech","version":"1.0","en_lexicon":"en.tsv","zh_phrases":"zh.tsv"}"#);
        data_dir.write("packs/developer/en.tsv", "rust\tRust\t-5.05\ngithub\tGitHub\t-5.05\n");
        data_dir.write("packs/developer/zh.tsv", "词库\t2.12\n内核态\t2.18\n");
        data_dir.write("packs/medical.dict.yaml", "---\nname: medical\n...\n心肌梗死\t100000\n");
        user_dir.write("packs/developer/manifest.json", r#"{"id":"developer","name":"User Dev Override","version":"2.0","en_lexicon":"en.tsv","zh_phrases":"zh.tsv"}"#);
        user_dir.write("packs/developer/en.tsv", "tokio\tTokio\t-5.10\n");
        user_dir.write("packs/developer/zh.tsv", "词库\t2.15\n");
        user_dir.write("packs/custom_en.tsv", "serde\tSerde\t-5.20\n");

        let mgr = PackManager::discover(&data_dir.0, Some(&user_dir.0));
        let infos = mgr.list_packs();
        assert_eq!(infos.len(), 3);
        let dev = infos.iter().find(|p| p.id == "developer").unwrap();
        assert_eq!((dev.name.as_str(), dev.version.as_str(), dev.en_word_count, dev.zh_phrase_count, dev.enabled), ("User Dev Override", "2.0", 1, 1, false));
        assert_eq!(infos.iter().find(|p| p.id == "medical").unwrap().zh_phrase_count, 1);
        assert_eq!(infos.iter().find(|p| p.id == "custom_en").unwrap().en_word_count, 1);

        let dict = TigerDict::from_yaml("...\n词\t50000\tsz\n库\t50000\txyc\n库\t256\txy\n").unwrap();
        assert_eq!(mgr.revision(), 1);
        assert!(mgr.set_enabled_packs(&["developer".to_string()], &dict).iter().find(|p| p.id == "developer").unwrap().enabled);
        assert_eq!(mgr.revision(), 2);

        let ov = mgr.snapshot_overlay();
        assert_eq!(ov.lookup_en("tokio").map(|e| (e.surface.as_str(), e.is_tech)), Some(("Tokio", true)));
        assert!(ov.has_en_prefix("tok") && ov.zh_phrase_weight(&['词', '库', '\0', '\0', '\0', '\0']).is_some());
        assert!(!ov.lookup_phrases("szxy").is_empty() || !ov.lookup_phrases("szxyc").is_empty());

        mgr.set_enabled_packs(&["developer".to_string()], &dict);
        assert_eq!(mgr.revision(), 2);
        mgr.set_enabled_packs(&[], &dict);
        assert!(mgr.revision() == 3 && mgr.snapshot_overlay().is_empty());
    }

    #[test]
    fn test_p0_phrase_weights_6char_is_tech_and_2code_std_gate() {
        let data_dir = TempDir::new("p0_phrases");
        data_dir.write("packs/tech_test/manifest.json", r#"{"id":"tech_test","name":"Tech","en_lexicon":"en.tsv","zh_phrases":"zh.tsv"}"#);
        data_dir.write("packs/tech_test/en.tsv", "qwen3\tQwen3\t-5.10\t1\nfoo\tfoo\t-6.20\t0\nbar\tBar\t-5.80\n");
        data_dir.write("packs/tech_test/zh.tsv", "词库\t2.50\n内存池\n人工智能技术\t1.85\n");

        let mgr = PackManager::discover(&data_dir.0, None);
        let dict = TigerDict::from_yaml("...\n词\t50000\tsz\n库\t50000\txyc\n内\t50000\taaa\n存\t50000\tbbb\n池\t50000\tccc\n").unwrap();
        let (ov, rev) = mgr.resolve_overlay(&["tech_test".to_string()], &dict);
        assert!(rev >= 2 && ov.lookup_en("qwen3").unwrap().is_tech && !ov.lookup_en("foo").unwrap().is_tech && ov.lookup_en("bar").unwrap().is_tech);
        assert!((ov.zh_phrase_weight(&['词', '库', '\0', '\0', '\0', '\0']).unwrap() - 1.90).abs() < 1e-12);
        assert!((ov.zh_phrase_weight(&['内', '存', '池', '\0', '\0', '\0']).unwrap() - 1.35).abs() < 1e-12);
        assert!((ov.zh_phrase_weight(&['人', '工', '智', '能', '技', '术']).unwrap() - 1.85).abs() < 1e-12);

        let (p_2code, p_std) = (ov.lookup_phrases("szxy"), ov.lookup_phrases("szxyc"));
        assert!(p_2code.len() == 1 && p_2code[0].requires_stem2 && p_2code[0].chars[0].is_explicit_short && !p_2code[0].chars[1].is_explicit_short);
        assert!(p_std.len() == 1 && !p_std[0].requires_stem2);

        let (_, is_exp, _, fb_rank) = lookup_char_code_meta(&dict, '龍', "zz");
        assert!(!is_exp && fb_rank == 64);
    }

    #[test]
    fn test_p1_6_pack_id_validation_path_traversal_and_symlink_escape_rejected() {
        let root = TempDir::new("p1_6_sec");
        root.write("secret.tsv", "secret\tSecret\t-4.0\t1\n");
        let outside = root.0.join("secret.tsv");
        root.write("data/packs/bad_id_pack/manifest.json", r#"{"id":"../evil","name":"Evil"}"#);
        root.write("data/packs/trav_pack/manifest.json", r#"{"id":"trav_pack","en_lexicon":"../../../secret.tsv"}"#);
        root.write("data/packs/abs_pack/manifest.json", &format!(r#"{{"id":"abs_pack","en_lexicon":"{}"}}"#, outside.to_string_lossy().replace('\\', "\\\\")));
        #[cfg(unix)]
        {
            root.write("data/packs/sym_pack/manifest.json", r#"{"id":"sym_pack","en_lexicon":"leak.tsv"}"#);
            std::os::unix::fs::symlink(&outside, root.0.join("data/packs/sym_pack/leak.tsv")).unwrap();
        }
        root.write("data/packs/valid_pack/manifest.json", r#"{"id":"valid_pack","en_lexicon":"ok.tsv"}"#);
        root.write("data/packs/valid_pack/ok.tsv", "tokio\tTokio\t-5.0\t1\n");

        let mgr = PackManager::discover(&root.0.join("data"), None);
        assert_eq!(mgr.list_packs().into_iter().map(|p| p.id).collect::<Vec<_>>(), vec!["valid_pack".to_string()]);
        assert!(!is_valid_pack_id("../evil") && !is_valid_pack_id("bad/id") && !is_valid_pack_id(&"a".repeat(65)) && is_valid_pack_id("dev-pack_v1.0"));
    }

    #[test]
    fn test_r2_register_pack_from_tsv_dropin_alnum_and_separate_std_stem2_caps() {
        let (en_entries, zh_phrases) = parse_dropin_tsv("qwen3\tQwen3\t-5.10\t1\nnext.js\tNext.js\t-5.20\t1\nutf-8\tUTF-8\t-5.30\t1\n词库\t1.75\n");
        assert_eq!(en_entries.iter().map(|e| e.lower.as_str()).collect::<Vec<_>>(), vec!["next.js", "qwen3", "utf-8"]);
        assert_eq!((zh_phrases.len(), zh_phrases[0].0.as_str()), (1, "词库"));

        let dict = TigerDict::from_yaml("...\n甲\t50000\tab\n乙\t50000\tcd\n丙\t50000\tabx\n丁\t50000\tcdx\n戊\t50000\taby\n己\t50000\tcdy\n庚\t50000\tabz\n辛\t50000\tcdz\n壬\t50000\tabw\n癸\t50000\tcdw\n子\t50000\tabv\n丑\t50000\tcdv\n寅\t50000\tabu\n卯\t50000\tcdu\n").unwrap();
        let mgr = PackManager::empty();
        assert!(mgr.register_pack_from_tsv(r#"{"id":"../bad"}"#, None, None, &dict).is_err());

        let info1 = mgr.register_pack_from_tsv(r#"{"id":"wasm_dev","name":"WASM Dev","version":"1.0"}"#, Some("qwen3\tQwen3\t-5.10\t1\n"), Some("甲乙\t1.60\n"), &dict).unwrap();
        assert_eq!((info1.id.as_str(), info1.en_word_count, info1.zh_phrase_count, info1.enabled), ("wasm_dev", 1, 1, false));

        mgr.set_enabled_packs(&["wasm_dev".to_string()], &dict);
        let rev_before = mgr.revision();
        assert_eq!(mgr.snapshot_overlay().lookup_en("qwen3").map(|e| e.surface.as_str()), Some("Qwen3"));

        let info2 = mgr.register_pack_from_tsv(
            r#"{"id":"wasm_dev","name":"WASM Dev v2","version":"2.0"}"#,
            Some("next.js\tNext.js\t-5.05\t1\n"),
            Some("丙丁\t1.90\n戊己\t1.89\n庚辛\t1.88\n壬癸\t1.87\n子丑\t1.86\n寅卯\t1.85\n甲乙\t1.20\n"),
            &dict,
        ).unwrap();
        assert!(info2.enabled && info2.version == "2.0" && mgr.revision() > rev_before);

        let ov = mgr.snapshot_overlay();
        assert!(ov.lookup_en("qwen3").is_none() && ov.lookup_en("next.js").map(|e| e.surface.as_str()) == Some("Next.js") && ov.has_en_prefix("next."));
        let abcd = ov.lookup_phrases("abcd");
        assert_eq!(abcd.iter().filter(|p| !p.requires_stem2).map(|p| p.surface.as_str()).collect::<Vec<_>>(), vec!["甲乙"]);
        assert_eq!(abcd.iter().filter(|p| p.requires_stem2).count(), 6);
    }
}
