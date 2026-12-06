//! Pure in-memory `UserStoreInner` for `wasm32` targets (`#![forbid(unsafe_code)]`, zero SQLite).
//! Supports personal habit learning, negative feedback, custom phrases, reverse-lookup notebook,
//! and `.tigersync` snapshot export/import (which the browser persists via `localStorage`).

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::RwLock;

use tiger_types::{
    CustomPhraseEntry, LookupNotebookEntry, UpsertPhraseRequest, UserHabitEntry, UserStoreSummary,
    UserSyncAppAffinity, UserSyncBigram, UserSyncHabit, UserSyncImportReport,
    UserSyncNegativeFeedback, UserSyncSnapshot,
};

use crate::companion::is_cjk_char;
use crate::{CommitSpanRecord, CompanionAssets};

static WASM_NOW_SECS: AtomicU64 = AtomicU64::new(0);

pub fn set_now_unix_secs(secs: u64) {
    WASM_NOW_SECS.store(secs, Ordering::Relaxed);
}

pub fn now_unix_secs() -> u64 {
    WASM_NOW_SECS.load(Ordering::Relaxed)
}

pub(crate) fn compute_entry_delta(pos_hits: u32, locked_hits: u32, neg_hits: u32) -> f64 {
    let lock_boost = if locked_hits > 0 {
        1.55 * ((1.0 + locked_hits as f64).ln())
    } else {
        0.0
    };
    let pos_boost = if pos_hits == 0 {
        0.0
    } else if locked_hits > 0 || neg_hits > 0 {
        0.55 * ((1.0 + pos_hits as f64).ln())
    } else {
        (0.22 * ((1.0 + pos_hits as f64).ln())).min(0.65)
    };
    let neg_penalty = if neg_hits > 0 {
        -1.65 * ((1.0 + neg_hits as f64).ln())
    } else {
        0.0
    };
    lock_boost + pos_boost + neg_penalty
}

pub fn compute_decayed_delta(
    pos_hits: u32,
    locked_hits: u32,
    neg_hits: u32,
    updated_at: u64,
    now_secs: u64,
    half_life_days: f64,
) -> f64 {
    let base = compute_entry_delta(pos_hits, locked_hits, neg_hits);
    if half_life_days <= 0.0 || updated_at == 0 || now_secs <= updated_at {
        return base;
    }
    let age_days = (now_secs - updated_at) as f64 / 86_400.0;
    base * 0.5_f64.powf(age_days / half_life_days)
}

fn compute_bigram_bonus(hits: u32) -> f64 {
    if hits == 0 {
        0.0
    } else {
        (0.35 * ((1.0 + hits as f64).ln())).min(1.4)
    }
}

fn compute_app_affinity_bonus(hits: u32) -> f64 {
    if hits == 0 {
        0.0
    } else {
        (0.25 * ((1.0 + hits as f64).ln())).min(0.85)
    }
}

fn compute_paired_correction_delta(pref_count: u32, rej_count: u32) -> f64 {
    let pos = if pref_count > 0 {
        1.15 * ((1.0 + pref_count as f64).ln())
    } else {
        0.0
    };
    let neg = if rej_count > 0 {
        -1.35 * ((1.0 + rej_count as f64).ln())
    } else {
        0.0
    };
    (pos + neg).clamp(-3.5, 3.0)
}

#[derive(Debug, Clone, Copy)]
struct HabitSlot {
    pos_hits: u32,
    locked_hits: u32,
    neg_hits: u32,
    net_delta: f64,
    updated_at: u64,
}

impl HabitSlot {
    fn new(pos_hits: u32, locked_hits: u32, neg_hits: u32, updated_at: u64) -> Self {
        Self {
            pos_hits,
            locked_hits,
            neg_hits,
            net_delta: compute_entry_delta(pos_hits, locked_hits, neg_hits),
            updated_at,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct BigramSlot {
    hits: u32,
    bonus: f64,
    updated_at: u64,
}

impl BigramSlot {
    fn new(hits: u32, updated_at: u64) -> Self {
        Self {
            hits,
            bonus: compute_bigram_bonus(hits),
            updated_at,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct AppAffinitySlot {
    hits: u32,
    bonus: f64,
    updated_at: u64,
}

impl AppAffinitySlot {
    fn new(hits: u32, updated_at: u64) -> Self {
        Self {
            hits,
            bonus: compute_app_affinity_bonus(hits),
            updated_at,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct NegFeedbackSlot {
    count: u32,
    updated_at: u64,
}

#[derive(Debug, Default)]
struct HotCache {
    global_habits: HashMap<String, HashMap<String, HabitSlot>>,
    ctx_habits: HashMap<char, HashMap<String, HashMap<String, HabitSlot>>>,
    extra_ctx_habits: HashMap<(String, String, String), HabitSlot>,
    bigrams: HashMap<(char, char), BigramSlot>,
    app_affinity: HashMap<String, HashMap<String, AppAffinitySlot>>,
    negative_feedback: HashMap<String, HashMap<(String, String), NegFeedbackSlot>>,
    paired_deltas: HashMap<String, HashMap<String, f64>>,
    cleared_before_epoch: u64,
    phrases: Vec<CustomPhraseEntry>,
    next_phrase_id: i64,
    inline_by_code: HashMap<String, Vec<CustomPhraseEntry>>,
    notebook: HashMap<String, LookupNotebookEntry>,
}

impl HotCache {
    fn seed_starter_phrases(&mut self) {
        let starters = [
            ("/mail", "dev@tiger-ime.local", "示例邮箱短语", 1),
            ("/gh", "https://github.com/tiger-mixed-ime", "仓库地址", 2),
            ("/sig", "—— 发送自虎码中英混输整句引擎", "快捷签名", 3),
        ];
        for (code, content, comment, sort_order) in starters {
            self.next_phrase_id += 1;
            self.phrases.push(CustomPhraseEntry {
                id: self.next_phrase_id,
                code: code.to_string(),
                content: content.to_string(),
                comment: comment.to_string(),
                sort_order,
                enabled: true,
            });
        }
        self.rebuild_inline_phrases();
    }

    fn put_habit(
        &mut self,
        raw_code: &str,
        context_prev: &str,
        surface: &str,
        pos_hits: u32,
        locked_hits: u32,
        neg_hits: u32,
        updated_at: u64,
    ) {
        let slot = HabitSlot::new(pos_hits, locked_hits, neg_hits, updated_at);
        if context_prev.is_empty() {
            self.global_habits
                .entry(raw_code.to_string())
                .or_default()
                .insert(surface.to_string(), slot);
        } else {
            let mut chars = context_prev.chars();
            if let (Some(ch), None) = (chars.next(), chars.next()) {
                self.ctx_habits
                    .entry(ch)
                    .or_default()
                    .entry(raw_code.to_string())
                    .or_default()
                    .insert(surface.to_string(), slot);
            } else {
                self.extra_ctx_habits.insert(
                    (
                        raw_code.to_string(),
                        context_prev.to_string(),
                        surface.to_string(),
                    ),
                    slot,
                );
            }
        }
    }

    fn get_habit(
        &self,
        raw_code: &str,
        context_prev: Option<char>,
        surface: &str,
    ) -> Option<HabitSlot> {
        match context_prev {
            None => self
                .global_habits
                .get(raw_code)
                .and_then(|m| m.get(surface))
                .copied(),
            Some(ch) => self
                .ctx_habits
                .get(&ch)
                .and_then(|m| m.get(raw_code))
                .and_then(|m| m.get(surface))
                .copied(),
        }
    }

    fn rebuild_inline_phrases(&mut self) {
        self.phrases
            .sort_by(|a, b| a.sort_order.cmp(&b.sort_order).then_with(|| a.id.cmp(&b.id)));
        self.inline_by_code.clear();
        for p in &self.phrases {
            if !p.enabled || p.code.starts_with('/') || p.code.starts_with(';') {
                continue;
            }
            self.inline_by_code
                .entry(p.code.to_ascii_lowercase())
                .or_default()
                .push(p.clone());
        }
    }

    fn rebuild_paired_deltas_for(&mut self, raw_code: &str) {
        let mut pref: HashMap<String, u32> = HashMap::new();
        let mut rej: HashMap<String, u32> = HashMap::new();
        if let Some(pairs) = self.negative_feedback.get(raw_code) {
            for ((rejected, preferred), slot) in pairs {
                *rej.entry(rejected.clone()).or_insert(0) += slot.count;
                *pref.entry(preferred.clone()).or_insert(0) += slot.count;
            }
        }
        let mut out = HashMap::new();
        for (surf, &rc) in &rej {
            let pc = pref.get(surf).copied().unwrap_or(0);
            let d = compute_paired_correction_delta(pc, rc);
            if d.abs() > 1e-9 {
                out.insert(surf.clone(), d);
            }
        }
        for (surf, &pc) in &pref {
            if !out.contains_key(surf) {
                let d = compute_paired_correction_delta(pc, 0);
                if d.abs() > 1e-9 {
                    out.insert(surf.clone(), d);
                }
            }
        }
        if out.is_empty() {
            self.paired_deltas.remove(raw_code);
        } else {
            self.paired_deltas.insert(raw_code.to_string(), out);
        }
    }

    fn rebuild_all_paired_deltas(&mut self) {
        let codes: Vec<String> = self.negative_feedback.keys().cloned().collect();
        self.paired_deltas.clear();
        for code in codes {
            self.rebuild_paired_deltas_for(&code);
        }
    }

    fn total_habit_count(&self) -> usize {
        let g: usize = self.global_habits.values().map(|m| m.len()).sum();
        let c: usize = self
            .ctx_habits
            .values()
            .flat_map(|m| m.values())
            .map(|m| m.len())
            .sum();
        g + c + self.extra_ctx_habits.len()
    }
}

pub(crate) struct UserStoreInner {
    db_path: String,
    cache: RwLock<HotCache>,
}

impl UserStoreInner {
    pub(crate) fn open(_db_path: &Path) -> Result<Self, String> {
        Self::open_in_memory()
    }

    pub(crate) fn open_in_memory() -> Result<Self, String> {
        let mut cache = HotCache::default();
        cache.seed_starter_phrases();
        Ok(Self {
            db_path: "browser://localStorage".to_string(),
            cache: RwLock::new(cache),
        })
    }

    pub(crate) fn query_span_delta(
        &self,
        prev_char: Option<char>,
        raw_code: &str,
        surface: &str,
    ) -> f64 {
        let guard = match self.cache.read() {
            Ok(g) => g,
            Err(_) => return 0.0,
        };
        let mut delta = 0.0;
        if let Some(slot) = guard.get_habit(raw_code, None, surface) {
            delta += slot.net_delta;
        }
        if let Some(prev) = prev_char {
            if let Some(slot) = guard.get_habit(raw_code, Some(prev), surface) {
                delta += slot.net_delta * 1.15;
            }
        }
        delta.clamp(-4.5, 4.5)
    }

    pub(crate) fn query_span_delta_at(
        &self,
        prev_char: Option<char>,
        raw_code: &str,
        surface: &str,
        now_secs: u64,
    ) -> f64 {
        self.query_span_delta_at_with_half_life(prev_char, raw_code, surface, now_secs, 30.0)
    }

    pub(crate) fn query_span_delta_with_half_life(
        &self,
        prev_char: Option<char>,
        raw_code: &str,
        surface: &str,
        half_life_days: f64,
    ) -> f64 {
        self.query_span_delta_at_with_half_life(
            prev_char,
            raw_code,
            surface,
            now_unix_secs(),
            half_life_days,
        )
    }

    fn query_span_delta_at_with_half_life(
        &self,
        prev_char: Option<char>,
        raw_code: &str,
        surface: &str,
        now_secs: u64,
        half_life_days: f64,
    ) -> f64 {
        let guard = match self.cache.read() {
            Ok(g) => g,
            Err(_) => return 0.0,
        };
        let mut delta = 0.0;
        if let Some(slot) = guard.get_habit(raw_code, None, surface) {
            delta += compute_decayed_delta(
                slot.pos_hits,
                slot.locked_hits,
                slot.neg_hits,
                slot.updated_at,
                now_secs,
                half_life_days,
            );
        }
        if let Some(prev) = prev_char {
            if let Some(slot) = guard.get_habit(raw_code, Some(prev), surface) {
                delta += compute_decayed_delta(
                    slot.pos_hits,
                    slot.locked_hits,
                    slot.neg_hits,
                    slot.updated_at,
                    now_secs,
                    half_life_days,
                ) * 1.15;
            }
        }
        delta.clamp(-4.5, 4.5)
    }

    pub(crate) fn query_bigram_bonus(&self, left_char: char, right_char: char) -> f64 {
        let guard = match self.cache.read() {
            Ok(g) => g,
            Err(_) => return 0.0,
        };
        guard
            .bigrams
            .get(&(left_char, right_char))
            .map(|b| b.bonus)
            .unwrap_or(0.0)
    }

    pub(crate) fn record_app_commit(&self, app_id: &str, surfaces: &[String]) {
        let app = app_id.trim();
        if app.is_empty() || surfaces.is_empty() {
            return;
        }
        let now = now_unix_secs();
        if let Ok(mut guard) = self.cache.write() {
            let m = guard.app_affinity.entry(app.to_string()).or_default();
            for s in surfaces {
                if s.is_empty() {
                    continue;
                }
                let prev = m.get(s).map(|slot| slot.hits).unwrap_or(0);
                m.insert(s.clone(), AppAffinitySlot::new(prev.saturating_add(1), now));
            }
        }
    }

    pub(crate) fn app_affinity_bonus(&self, app_id: &str, surface: &str) -> f64 {
        let guard = match self.cache.read() {
            Ok(g) => g,
            Err(_) => return 0.0,
        };
        guard
            .app_affinity
            .get(app_id)
            .and_then(|m| m.get(surface))
            .map(|s| s.bonus)
            .unwrap_or(0.0)
    }

    pub(crate) fn record_paired_correction(
        &self,
        raw_code: &str,
        rejected_surface: &str,
        preferred_surface: &str,
    ) {
        if raw_code.is_empty()
            || rejected_surface.is_empty()
            || preferred_surface.is_empty()
            || rejected_surface == preferred_surface
        {
            return;
        }
        let now = now_unix_secs();
        if let Ok(mut guard) = self.cache.write() {
            let entry = guard
                .negative_feedback
                .entry(raw_code.to_string())
                .or_default()
                .entry((rejected_surface.to_string(), preferred_surface.to_string()))
                .or_insert(NegFeedbackSlot {
                    count: 0,
                    updated_at: now,
                });
            entry.count = entry.count.saturating_add(1);
            entry.updated_at = now;
            guard.rebuild_paired_deltas_for(raw_code);
        }
    }

    pub(crate) fn paired_correction_delta(&self, raw_code: &str, surface: &str) -> f64 {
        let guard = match self.cache.read() {
            Ok(g) => g,
            Err(_) => return 0.0,
        };
        guard
            .paired_deltas
            .get(raw_code)
            .and_then(|m| m.get(surface))
            .copied()
            .unwrap_or(0.0)
    }

    pub(crate) fn match_inline_phrases(&self, raw_slice: &str) -> Vec<CustomPhraseEntry> {
        let guard = match self.cache.read() {
            Ok(g) => g,
            Err(_) => return Vec::new(),
        };
        guard
            .inline_by_code
            .get(&raw_slice.to_ascii_lowercase())
            .cloned()
            .unwrap_or_default()
    }

    pub(crate) fn list_custom_phrases(&self) -> Vec<CustomPhraseEntry> {
        let guard = match self.cache.read() {
            Ok(g) => g,
            Err(_) => return Vec::new(),
        };
        guard.phrases.clone()
    }

    pub(crate) fn record_commit(&self, spans: &[CommitSpanRecord], full_text: &str) {
        let now = now_unix_secs();
        if let Ok(mut guard) = self.cache.write() {
            for sp in spans {
                if sp.raw_code.is_empty() || sp.surface.is_empty() {
                    continue;
                }
                let lock_inc = u32::from(sp.was_semicolon_locked);
                let prev_global = guard.get_habit(&sp.raw_code, None, &sp.surface);
                let (p, l, n) = prev_global
                    .map(|s| (s.pos_hits, s.locked_hits, s.neg_hits))
                    .unwrap_or((0, 0, 0));
                guard.put_habit(
                    &sp.raw_code,
                    "",
                    &sp.surface,
                    p.saturating_add(1),
                    l.saturating_add(lock_inc),
                    n,
                    now,
                );

                if let Some(prev_ch) = sp.prev_char {
                    let prev_ctx = guard.get_habit(&sp.raw_code, Some(prev_ch), &sp.surface);
                    let (cp, cl, cn) = prev_ctx
                        .map(|s| (s.pos_hits, s.locked_hits, s.neg_hits))
                        .unwrap_or((0, 0, 0));
                    let ctx_str = prev_ch.to_string();
                    guard.put_habit(
                        &sp.raw_code,
                        &ctx_str,
                        &sp.surface,
                        cp.saturating_add(1),
                        cl.saturating_add(lock_inc),
                        cn,
                        now,
                    );
                }

                if let Some(ref beaten) = sp.beaten_top1_surface {
                    if !beaten.is_empty() && beaten != &sp.surface {
                        let entry = guard
                            .negative_feedback
                            .entry(sp.raw_code.clone())
                            .or_default()
                            .entry((beaten.clone(), sp.surface.clone()))
                            .or_insert(NegFeedbackSlot {
                                count: 0,
                                updated_at: now,
                            });
                        entry.count = entry.count.saturating_add(1);
                        entry.updated_at = now;
                        guard.rebuild_paired_deltas_for(&sp.raw_code);
                    }
                }
            }

            let chars: Vec<char> = full_text.chars().collect();
            for win in chars.windows(2) {
                let (a, b) = (win[0], win[1]);
                if is_cjk_char(a) && is_cjk_char(b) {
                    let prev_hits = guard.bigrams.get(&(a, b)).map(|s| s.hits).unwrap_or(0);
                    guard
                        .bigrams
                        .insert((a, b), BigramSlot::new(prev_hits.saturating_add(1), now));
                }
            }
        }
    }

    pub(crate) fn record_negative_feedback(&self, spans: &[(Option<char>, String, String)]) {
        let now = now_unix_secs();
        if let Ok(mut guard) = self.cache.write() {
            for (prev_char, raw_code, surface) in spans {
                if raw_code.is_empty() || surface.is_empty() {
                    continue;
                }
                let prev_global = guard.get_habit(raw_code, None, surface);
                let (p, l, n) = prev_global
                    .map(|s| (s.pos_hits, s.locked_hits, s.neg_hits))
                    .unwrap_or((0, 0, 0));
                guard.put_habit(raw_code, "", surface, p, l, n.saturating_add(1), now);

                if let Some(prev_ch) = *prev_char {
                    let prev_ctx = guard.get_habit(raw_code, Some(prev_ch), surface);
                    let (cp, cl, cn) = prev_ctx
                        .map(|s| (s.pos_hits, s.locked_hits, s.neg_hits))
                        .unwrap_or((0, 0, 0));
                    let ctx_str = prev_ch.to_string();
                    guard.put_habit(
                        raw_code,
                        &ctx_str,
                        surface,
                        cp,
                        cl,
                        cn.saturating_add(1),
                        now,
                    );
                }
            }
        }
    }

    pub(crate) fn record_reverse_lookup(&self, text: &str, assets: &CompanionAssets) {
        let now = now_unix_secs();
        if let Ok(mut guard) = self.cache.write() {
            for ch in text.chars() {
                if !is_cjk_char(ch) {
                    continue;
                }
                let key = ch.to_string();
                let root = assets.root_info(ch);
                let entry = guard
                    .notebook
                    .entry(key.clone())
                    .or_insert_with(|| LookupNotebookEntry {
                        ch: key,
                        pinyin: root.map(|r| r.tone_pinyin.clone()).unwrap_or_default(),
                        full_code: root.map(|r| r.full_code.clone()).unwrap_or_default(),
                        short_code: root.map(|r| r.short_code.clone()).unwrap_or_default(),
                        root_split: root.map(|r| r.annotated_split.clone()).unwrap_or_default(),
                        lookup_count: 0,
                        updated_at: now,
                    });
                entry.lookup_count = entry.lookup_count.saturating_add(1);
                entry.updated_at = now;
            }
        }
    }

    pub(crate) fn upsert_phrase(
        &self,
        req: UpsertPhraseRequest,
    ) -> Result<CustomPhraseEntry, String> {
        let code = req.code.trim().to_string();
        if code.is_empty() {
            return Err("Custom phrase trigger code cannot be empty".to_string());
        }
        if req.content.trim().is_empty() {
            return Err("Custom phrase content cannot be empty".to_string());
        }
        let mut guard = self
            .cache
            .write()
            .map_err(|_| "UserStore cache poisoned".to_string())?;
        let entry = if let Some(id) = req.id {
            if let Some(existing) = guard.phrases.iter_mut().find(|p| p.id == id) {
                existing.code = code;
                existing.content = req.content;
                existing.comment = req.comment;
                existing.sort_order = req.sort_order;
                existing.enabled = req.enabled;
                existing.clone()
            } else {
                let entry = CustomPhraseEntry {
                    id,
                    code,
                    content: req.content,
                    comment: req.comment,
                    sort_order: req.sort_order,
                    enabled: req.enabled,
                };
                guard.next_phrase_id = guard.next_phrase_id.max(id);
                guard.phrases.push(entry.clone());
                entry
            }
        } else {
            guard.next_phrase_id += 1;
            let entry = CustomPhraseEntry {
                id: guard.next_phrase_id,
                code,
                content: req.content,
                comment: req.comment,
                sort_order: req.sort_order,
                enabled: req.enabled,
            };
            guard.phrases.push(entry.clone());
            entry
        };
        guard.rebuild_inline_phrases();
        Ok(entry)
    }

    pub(crate) fn delete_phrase(&self, id: i64) -> Result<(), String> {
        let mut guard = self
            .cache
            .write()
            .map_err(|_| "UserStore cache poisoned".to_string())?;
        guard.phrases.retain(|p| p.id != id);
        guard.rebuild_inline_phrases();
        Ok(())
    }

    pub(crate) fn clear_habits(
        &self,
        clear_phrases: bool,
        clear_notebook: bool,
    ) -> Result<(), String> {
        let now = now_unix_secs();
        let mut guard = self
            .cache
            .write()
            .map_err(|_| "UserStore cache poisoned".to_string())?;
        guard.global_habits.clear();
        guard.ctx_habits.clear();
        guard.extra_ctx_habits.clear();
        guard.bigrams.clear();
        guard.app_affinity.clear();
        guard.negative_feedback.clear();
        guard.paired_deltas.clear();
        guard.cleared_before_epoch = guard.cleared_before_epoch.max(now);
        if clear_phrases {
            guard.phrases.clear();
            guard.inline_by_code.clear();
        }
        if clear_notebook {
            guard.notebook.clear();
        }
        Ok(())
    }

    pub(crate) fn export_sync_snapshot(&self) -> UserSyncSnapshot {
        let now = now_unix_secs();
        let guard = match self.cache.read() {
            Ok(g) => g,
            Err(_) => {
                return UserSyncSnapshot {
                    version: 1,
                    exported_at_secs: now,
                    cleared_before_epoch: 0,
                    habits: Vec::new(),
                    bigrams: Vec::new(),
                    app_affinity: Vec::new(),
                    negative_feedback: Vec::new(),
                }
            }
        };

        let mut habits = Vec::new();
        for (raw_code, surfs) in &guard.global_habits {
            for (surface, slot) in surfs {
                habits.push(UserSyncHabit {
                    raw_code: raw_code.clone(),
                    context_prev: String::new(),
                    surface: surface.clone(),
                    pos_hits: slot.pos_hits,
                    locked_hits: slot.locked_hits,
                    neg_hits: slot.neg_hits,
                    updated_at: slot.updated_at,
                });
            }
        }
        for (prev_ch, by_code) in &guard.ctx_habits {
            let ctx = prev_ch.to_string();
            for (raw_code, surfs) in by_code {
                for (surface, slot) in surfs {
                    habits.push(UserSyncHabit {
                        raw_code: raw_code.clone(),
                        context_prev: ctx.clone(),
                        surface: surface.clone(),
                        pos_hits: slot.pos_hits,
                        locked_hits: slot.locked_hits,
                        neg_hits: slot.neg_hits,
                        updated_at: slot.updated_at,
                    });
                }
            }
        }
        for ((raw_code, ctx, surface), slot) in &guard.extra_ctx_habits {
            habits.push(UserSyncHabit {
                raw_code: raw_code.clone(),
                context_prev: ctx.clone(),
                surface: surface.clone(),
                pos_hits: slot.pos_hits,
                locked_hits: slot.locked_hits,
                neg_hits: slot.neg_hits,
                updated_at: slot.updated_at,
            });
        }

        let bigrams = guard
            .bigrams
            .iter()
            .map(|((l, r), slot)| UserSyncBigram {
                left_char: l.to_string(),
                right_char: r.to_string(),
                hits: slot.hits,
                updated_at: slot.updated_at,
            })
            .collect();

        let mut app_affinity = Vec::new();
        for (app_id, surfs) in &guard.app_affinity {
            for (surface, slot) in surfs {
                app_affinity.push(UserSyncAppAffinity {
                    app_id: app_id.clone(),
                    surface: surface.clone(),
                    hits: slot.hits,
                    updated_at: slot.updated_at,
                });
            }
        }

        let mut negative_feedback = Vec::new();
        for (raw_code, pairs) in &guard.negative_feedback {
            for ((rejected, preferred), slot) in pairs {
                negative_feedback.push(UserSyncNegativeFeedback {
                    raw_code: raw_code.clone(),
                    rejected_surface: rejected.clone(),
                    preferred_surface: preferred.clone(),
                    count: slot.count,
                    updated_at: slot.updated_at,
                });
            }
        }

        UserSyncSnapshot {
            version: 1,
            exported_at_secs: now,
            cleared_before_epoch: guard.cleared_before_epoch,
            habits,
            bigrams,
            app_affinity,
            negative_feedback,
        }
    }

    pub(crate) fn import_sync_snapshot(
        &self,
        snapshot: &UserSyncSnapshot,
    ) -> Result<UserSyncImportReport, String> {
        let mut guard = self
            .cache
            .write()
            .map_err(|_| "UserStore cache poisoned".to_string())?;
        let watermark = guard.cleared_before_epoch.max(snapshot.cleared_before_epoch);
        guard.cleared_before_epoch = watermark;

        let mut habits_merged = 0usize;
        for h in &snapshot.habits {
            if h.updated_at < watermark {
                continue;
            }
            let ctx_char = {
                let mut cs = h.context_prev.chars();
                match (cs.next(), cs.next()) {
                    (Some(c), None) => Some(c),
                    _ => None,
                }
            };
            let existing = if h.context_prev.is_empty() {
                guard.get_habit(&h.raw_code, None, &h.surface)
            } else if let Some(c) = ctx_char {
                guard.get_habit(&h.raw_code, Some(c), &h.surface)
            } else {
                guard
                    .extra_ctx_habits
                    .get(&(
                        h.raw_code.clone(),
                        h.context_prev.clone(),
                        h.surface.clone(),
                    ))
                    .copied()
            };
            let (p, l, n, u) = existing
                .map(|s| {
                    (
                        s.pos_hits.max(h.pos_hits),
                        s.locked_hits.max(h.locked_hits),
                        s.neg_hits.max(h.neg_hits),
                        s.updated_at.max(h.updated_at),
                    )
                })
                .unwrap_or((h.pos_hits, h.locked_hits, h.neg_hits, h.updated_at));
            guard.put_habit(&h.raw_code, &h.context_prev, &h.surface, p, l, n, u);
            habits_merged += 1;
        }

        let mut bigrams_merged = 0usize;
        for b in &snapshot.bigrams {
            if b.updated_at < watermark {
                continue;
            }
            if let (Some(l), Some(r)) = (b.left_char.chars().next(), b.right_char.chars().next()) {
                let prev = guard.bigrams.get(&(l, r)).copied();
                let (hits, updated) = prev
                    .map(|s| (s.hits.max(b.hits), s.updated_at.max(b.updated_at)))
                    .unwrap_or((b.hits, b.updated_at));
                guard.bigrams.insert((l, r), BigramSlot::new(hits, updated));
                bigrams_merged += 1;
            }
        }

        let mut app_affinity_merged = 0usize;
        for a in &snapshot.app_affinity {
            if a.updated_at < watermark {
                continue;
            }
            let m = guard.app_affinity.entry(a.app_id.clone()).or_default();
            let prev = m.get(&a.surface).copied();
            let (hits, updated) = prev
                .map(|s| (s.hits.max(a.hits), s.updated_at.max(a.updated_at)))
                .unwrap_or((a.hits, a.updated_at));
            m.insert(a.surface.clone(), AppAffinitySlot::new(hits, updated));
            app_affinity_merged += 1;
        }

        let mut negative_feedback_merged = 0usize;
        for nf in &snapshot.negative_feedback {
            if nf.updated_at < watermark {
                continue;
            }
            let m = guard
                .negative_feedback
                .entry(nf.raw_code.clone())
                .or_default();
            let key = (nf.rejected_surface.clone(), nf.preferred_surface.clone());
            let prev = m.get(&key).copied();
            let (count, updated) = prev
                .map(|s| (s.count.max(nf.count), s.updated_at.max(nf.updated_at)))
                .unwrap_or((nf.count, nf.updated_at));
            m.insert(
                key,
                NegFeedbackSlot {
                    count,
                    updated_at: updated,
                },
            );
            negative_feedback_merged += 1;
        }
        guard.rebuild_all_paired_deltas();

        Ok(UserSyncImportReport {
            habits_merged,
            bigrams_merged,
            app_affinity_merged,
            negative_feedback_merged,
            total_habits: guard.total_habit_count(),
        })
    }

    pub(crate) fn summary(&self) -> UserStoreSummary {
        let guard = match self.cache.read() {
            Ok(g) => g,
            Err(_) => {
                return UserStoreSummary {
                    db_path: self.db_path.clone(),
                    wal_enabled: false,
                    habit_count: 0,
                    bigram_count: 0,
                    custom_phrase_count: 0,
                    notebook_count: 0,
                    top_habits: Vec::new(),
                    custom_phrases: Vec::new(),
                    recent_lookups: Vec::new(),
                }
            }
        };

        let mut top_habits: Vec<UserHabitEntry> = Vec::new();
        for (raw_code, surfs) in &guard.global_habits {
            for (surface, slot) in surfs {
                top_habits.push(UserHabitEntry {
                    raw_code: raw_code.clone(),
                    context_prev: String::new(),
                    surface: surface.clone(),
                    pos_hits: slot.pos_hits,
                    locked_hits: slot.locked_hits,
                    neg_hits: slot.neg_hits,
                    net_delta: slot.net_delta,
                    updated_at: slot.updated_at,
                });
            }
        }
        for (prev_ch, by_code) in &guard.ctx_habits {
            let ctx = prev_ch.to_string();
            for (raw_code, surfs) in by_code {
                for (surface, slot) in surfs {
                    top_habits.push(UserHabitEntry {
                        raw_code: raw_code.clone(),
                        context_prev: ctx.clone(),
                        surface: surface.clone(),
                        pos_hits: slot.pos_hits,
                        locked_hits: slot.locked_hits,
                        neg_hits: slot.neg_hits,
                        net_delta: slot.net_delta,
                        updated_at: slot.updated_at,
                    });
                }
            }
        }
        top_habits.sort_by(|a, b| {
            b.net_delta
                .abs()
                .partial_cmp(&a.net_delta.abs())
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.updated_at.cmp(&a.updated_at))
        });
        top_habits.truncate(40);

        let mut recent_lookups: Vec<LookupNotebookEntry> =
            guard.notebook.values().cloned().collect();
        recent_lookups.sort_by(|a, b| {
            b.updated_at
                .cmp(&a.updated_at)
                .then_with(|| b.lookup_count.cmp(&a.lookup_count))
        });
        recent_lookups.truncate(40);

        UserStoreSummary {
            db_path: self.db_path.clone(),
            wal_enabled: false,
            habit_count: guard.total_habit_count(),
            bigram_count: guard.bigrams.len(),
            custom_phrase_count: guard.phrases.len(),
            notebook_count: guard.notebook.len(),
            top_habits,
            custom_phrases: guard.phrases.clone(),
            recent_lookups,
        }
    }
}
