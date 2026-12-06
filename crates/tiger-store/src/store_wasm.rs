//! Pure in-memory `UserStoreInner` for `wasm32` targets (`#![forbid(unsafe_code)]`, zero SQLite).
//! Supports logical `commit_tick` EMA decay, margin-driven jumps, personal entities, paired
//! negative feedback, custom phrases, reverse-lookup notebook, and `.tigersync` v1/v2 CRDT sync.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::RwLock;

use tiger_types::{
    CustomPhraseEntry, LookupNotebookEntry, UpsertPhraseRequest, UserStoreSummary,
    UserSyncImportReport, UserSyncSnapshot,
};

use crate::companion::{expand_macros_now, is_cjk_char};
use crate::{
    compute_entry_delta, plan_commit_ops, CommitSpanRecord, CommitUndoOps, CompanionAssets,
    HotCache, PersonalEntityEntry, RevertEntityOp, RevertNegFeedbackOp,
    DEFAULT_HABIT_HALF_LIFE_TICKS,
};

static WASM_NOW_SECS: AtomicU64 = AtomicU64::new(0);

pub fn set_now_unix_secs(secs: u64) {
    WASM_NOW_SECS.store(secs, Ordering::Relaxed);
}

pub fn now_unix_secs() -> u64 {
    WASM_NOW_SECS.load(Ordering::Relaxed)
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

pub(crate) struct UserStoreInner {
    db_path: String,
    cache: RwLock<HotCache>,
    next_phrase_id: AtomicU64,
    revision: AtomicU64,
    commit_tick: AtomicU64,
}

impl UserStoreInner {
    pub(crate) fn open(_db_path: &Path) -> Result<Self, String> {
        Self::open_in_memory()
    }

    pub(crate) fn open_in_memory() -> Result<Self, String> {
        Ok(Self {
            db_path: "browser://localStorage".to_string(),
            cache: RwLock::new(HotCache::default()),
            next_phrase_id: AtomicU64::new(0),
            revision: AtomicU64::new(1),
            commit_tick: AtomicU64::new(0),
        })
    }

    #[inline]
    pub(crate) fn revision(&self) -> u64 {
        self.revision.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn commit_tick(&self) -> u64 {
        self.commit_tick.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn advance_commit_ticks(&self, delta: u64) -> u64 {
        if delta == 0 {
            return self.commit_tick();
        }
        let max_tick = i64::MAX as u64;
        let prev = self
            .commit_tick
            .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                Some(cur.saturating_add(delta).min(max_tick))
            })
            .unwrap_or(max_tick);
        prev.saturating_add(delta).min(max_tick)
    }

    #[inline]
    pub(crate) fn flush(&self) {}

    #[inline]
    pub(crate) fn flush_checked(&self) -> Result<(), String> {
        Ok(())
    }

    #[inline]
    pub(crate) fn query_span_delta(
        &self,
        prev_char: Option<char>,
        raw_code: &str,
        surface: &str,
    ) -> f64 {
        self.query_span_delta_with_half_life_ticks(
            prev_char,
            raw_code,
            surface,
            DEFAULT_HABIT_HALF_LIFE_TICKS,
        )
    }

    #[inline]
    pub(crate) fn query_span_delta_at(
        &self,
        prev_char: Option<char>,
        raw_code: &str,
        surface: &str,
        _now_secs: u64,
    ) -> f64 {
        self.query_span_delta(prev_char, raw_code, surface)
    }

    #[inline]
    pub(crate) fn query_span_delta_with_half_life_ticks(
        &self,
        prev_char: Option<char>,
        raw_code: &str,
        surface: &str,
        half_life_ticks: u64,
    ) -> f64 {
        if raw_code.is_empty() || surface.is_empty() {
            return 0.0;
        }
        let tick = self.commit_tick();
        let cache = self.cache.read().unwrap_or_else(|p| p.into_inner());
        cache.query_span_delta(prev_char, raw_code, surface, tick, half_life_ticks)
    }

    #[inline]
    pub(crate) fn query_span_delta_with_half_life(
        &self,
        prev_char: Option<char>,
        raw_code: &str,
        surface: &str,
        half_life_days: f64,
    ) -> f64 {
        let half_life_ticks = if half_life_days <= 0.0 {
            0
        } else {
            (((half_life_days / 45.0) * (DEFAULT_HABIT_HALF_LIFE_TICKS as f64)).round() as u64)
                .max(1)
        };
        self.query_span_delta_with_half_life_ticks(prev_char, raw_code, surface, half_life_ticks)
    }

    #[inline]
    pub(crate) fn query_bigram_bonus(&self, left_char: char, right_char: char) -> f64 {
        self.query_bigram_bonus_with_half_life_ticks(
            left_char,
            right_char,
            DEFAULT_HABIT_HALF_LIFE_TICKS,
        )
    }

    #[inline]
    pub(crate) fn query_bigram_bonus_with_half_life_ticks(
        &self,
        left_char: char,
        right_char: char,
        half_life_ticks: u64,
    ) -> f64 {
        let tick = self.commit_tick();
        let cache = self.cache.read().unwrap_or_else(|p| p.into_inner());
        cache.query_bigram_bonus(left_char, right_char, tick, half_life_ticks)
    }

    #[inline]
    pub(crate) fn paired_correction_delta(&self, raw_code: &str, surface: &str) -> f64 {
        self.paired_correction_delta_with_half_life_ticks(
            raw_code,
            surface,
            DEFAULT_HABIT_HALF_LIFE_TICKS,
        )
    }

    #[inline]
    pub(crate) fn paired_correction_delta_with_half_life_ticks(
        &self,
        raw_code: &str,
        surface: &str,
        half_life_ticks: u64,
    ) -> f64 {
        if raw_code.is_empty() || surface.is_empty() {
            return 0.0;
        }
        let tick = self.commit_tick();
        let cache = self.cache.read().unwrap_or_else(|p| p.into_inner());
        cache.paired_correction_delta(raw_code, surface, tick, half_life_ticks)
    }

    #[inline]
    pub(crate) fn lookup_personal_entities(&self, raw_code: &str) -> Vec<(String, f64, u32)> {
        self.lookup_personal_entities_with_half_life_ticks(raw_code, DEFAULT_HABIT_HALF_LIFE_TICKS)
    }

    #[inline]
    pub(crate) fn lookup_personal_entities_with_half_life_ticks(
        &self,
        raw_code: &str,
        half_life_ticks: u64,
    ) -> Vec<(String, f64, u32)> {
        if raw_code.is_empty() {
            return Vec::new();
        }
        let tick = self.commit_tick();
        let cache = self.cache.read().unwrap_or_else(|p| p.into_inner());
        cache.lookup_personal_entities(raw_code, tick, half_life_ticks)
    }

    pub(crate) fn list_personal_entities_with_half_life_ticks(
        &self,
        half_life_ticks: u64,
    ) -> Vec<PersonalEntityEntry> {
        let tick = self.commit_tick();
        let cache = self.cache.read().unwrap_or_else(|p| p.into_inner());
        cache.list_personal_entities(tick, half_life_ticks)
    }

    pub(crate) fn match_inline_phrases(&self, raw_slice: &str) -> Vec<CustomPhraseEntry> {
        if raw_slice.is_empty() || raw_slice.starts_with('/') || raw_slice.starts_with(';') {
            return Vec::new();
        }
        let cache = self.cache.read().unwrap_or_else(|p| p.into_inner());
        let Some(entries) = cache.inline_by_code.get(raw_slice) else {
            return Vec::new();
        };
        entries
            .iter()
            .map(|e| {
                let mut cloned = e.clone();
                if cloned.content.contains('{') {
                    cloned.content = expand_macros_now(&cloned.content);
                }
                cloned
            })
            .collect()
    }

    pub(crate) fn list_custom_phrases(&self) -> Vec<CustomPhraseEntry> {
        let cache = self.cache.read().unwrap_or_else(|p| p.into_inner());
        cache.phrases.clone()
    }

    pub(crate) fn record_commit_with_half_life_ticks(
        &self,
        spans: &[CommitSpanRecord],
        _full_text: &str,
        half_life_ticks: u64,
    ) -> CommitUndoOps {
        let plan = plan_commit_ops(spans);
        if plan.habit_ops.is_empty() && plan.bigram_ops.is_empty() {
            return CommitUndoOps::default();
        }
        let ts = now_unix_secs();
        let tick = self.commit_tick();
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        let (undo_ops, _) = cache.apply_commit_plan(plan, tick, ts, half_life_ticks);
        self.revision.fetch_add(1, Ordering::AcqRel);
        undo_ops
    }

    pub(crate) fn revert_commit_with_half_life_ticks(
        &self,
        ops: &CommitUndoOps,
        half_life_ticks: u64,
    ) {
        if ops.is_empty() {
            return;
        }
        let tick = self.commit_tick();
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        let mutations = cache.apply_revert_commit(ops, tick, half_life_ticks);
        if !mutations.is_empty() {
            self.revision.fetch_add(1, Ordering::AcqRel);
        }
    }

    pub(crate) fn record_negative_feedback_with_half_life_ticks(
        &self,
        spans: &[(Option<char>, String, String)],
        half_life_ticks: u64,
    ) {
        if spans.is_empty() {
            return;
        }
        let ts = now_unix_secs();
        let tick = self.commit_tick();
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        let mutations = cache.apply_negative_feedback(spans, tick, ts, half_life_ticks);
        if !mutations.is_empty() {
            self.revision.fetch_add(1, Ordering::AcqRel);
        }
    }

    pub(crate) fn record_paired_correction_with_half_life_ticks(
        &self,
        raw_code: &str,
        rejected_surface: &str,
        preferred_surface: &str,
        half_life_ticks: u64,
    ) -> Option<RevertNegFeedbackOp> {
        let ts = now_unix_secs();
        let tick = self.commit_tick();
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        let (undo_op, _) = cache.apply_paired_correction(
            raw_code,
            rejected_surface,
            preferred_surface,
            tick,
            ts,
            half_life_ticks,
        )?;
        self.revision.fetch_add(1, Ordering::AcqRel);
        Some(undo_op)
    }

    pub(crate) fn record_personal_entity_with_half_life_ticks(
        &self,
        raw_code: &str,
        surface: &str,
        margin_jump_nats: Option<f64>,
        half_life_ticks: u64,
    ) -> Option<RevertEntityOp> {
        let ts = now_unix_secs();
        let tick = self.commit_tick();
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        let (undo_op, _) = cache.apply_personal_entity(
            raw_code,
            surface,
            margin_jump_nats,
            tick,
            ts,
            half_life_ticks,
        )?;
        self.revision.fetch_add(1, Ordering::AcqRel);
        Some(undo_op)
    }

    pub(crate) fn record_reverse_lookup(&self, text: &str, assets: &CompanionAssets) {
        let ts = now_unix_secs();
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        for ch in text.chars() {
            if !is_cjk_char(ch) {
                continue;
            }
            let key = ch.to_string();
            let root = assets.root_info(ch);
            let entry = cache
                .notebook
                .entry(key.clone())
                .or_insert_with(|| LookupNotebookEntry {
                    ch: key,
                    pinyin: root.map(|r| r.tone_pinyin.clone()).unwrap_or_default(),
                    full_code: root.map(|r| r.full_code.clone()).unwrap_or_default(),
                    short_code: root.map(|r| r.short_code.clone()).unwrap_or_default(),
                    root_split: root.map(|r| r.annotated_split.clone()).unwrap_or_default(),
                    lookup_count: 0,
                    updated_at: ts,
                });
            entry.lookup_count = entry.lookup_count.saturating_add(1);
            entry.updated_at = ts;
        }
    }

    pub(crate) fn upsert_phrase(
        &self,
        req: UpsertPhraseRequest,
    ) -> Result<CustomPhraseEntry, String> {
        let code = req.code.trim().to_string();
        if code.is_empty() {
            return Err("Custom phrase trigger code must not be empty".to_string());
        }
        if code.chars().any(char::is_whitespace) {
            return Err("Custom phrase trigger code must not contain whitespace".to_string());
        }
        if req.content.is_empty() {
            return Err("Custom phrase content must not be empty".to_string());
        }
        let comment = req.comment.trim().to_string();
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());

        let entry = if let Some(id) = req.id.filter(|&i| i > 0) {
            if let Some(existing) = cache.phrases.iter_mut().find(|p| p.id == id) {
                existing.code = code;
                existing.content = req.content;
                existing.comment = comment;
                existing.sort_order = req.sort_order;
                existing.enabled = req.enabled;
                existing.clone()
            } else {
                let entry = CustomPhraseEntry {
                    id,
                    code,
                    content: req.content,
                    comment,
                    sort_order: req.sort_order,
                    enabled: req.enabled,
                };
                let _ = self.next_phrase_id.fetch_max(id as u64, Ordering::AcqRel);
                cache.phrases.push(entry.clone());
                entry
            }
        } else if let Some(existing) = cache
            .phrases
            .iter_mut()
            .find(|p| p.code == code && p.content == req.content)
        {
            existing.comment = comment;
            existing.sort_order = req.sort_order;
            existing.enabled = req.enabled;
            existing.clone()
        } else {
            let id = (self.next_phrase_id.fetch_add(1, Ordering::AcqRel) + 1) as i64;
            let entry = CustomPhraseEntry {
                id,
                code,
                content: req.content,
                comment,
                sort_order: req.sort_order,
                enabled: req.enabled,
            };
            cache.phrases.push(entry.clone());
            entry
        };

        cache.rebuild_inline_phrases();
        self.revision.fetch_add(1, Ordering::AcqRel);
        Ok(entry)
    }

    pub(crate) fn delete_phrase(&self, id: i64) -> Result<(), String> {
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        cache.phrases.retain(|p| p.id != id);
        cache.rebuild_inline_phrases();
        self.revision.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    pub(crate) fn forget_habit(&self, query: &str) -> Result<usize, String> {
        let q = query.trim();
        if q.is_empty() {
            return Ok(0);
        }
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        let deleted = cache.forget_habit(q);
        if deleted > 0 {
            self.revision.fetch_add(1, Ordering::AcqRel);
        }
        Ok(deleted)
    }

    pub(crate) fn clear_habits(
        &self,
        clear_phrases: bool,
        clear_notebook: bool,
    ) -> Result<(), String> {
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        let cleared_at = now_unix_secs()
            .saturating_add(1)
            .max(cache.cleared_before_epoch);
        cache.clear_all_habits(cleared_at, clear_phrases, clear_notebook);
        self.revision.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    pub(crate) fn export_sync_snapshot_with_half_life_ticks(
        &self,
        half_life_ticks: u64,
    ) -> UserSyncSnapshot {
        let tick = self.commit_tick();
        let now = now_unix_secs();
        let cache = self.cache.read().unwrap_or_else(|p| p.into_inner());
        cache.export_sync_snapshot(tick, now, half_life_ticks)
    }

    pub(crate) fn import_sync_snapshot_with_half_life_ticks(
        &self,
        snapshot: &UserSyncSnapshot,
        half_life_ticks: u64,
    ) -> Result<UserSyncImportReport, String> {
        if snapshot.version != 1 && snapshot.version != 2 {
            return Err(format!(
                "Unsupported sync snapshot version: {}",
                snapshot.version
            ));
        }
        let tick = self.commit_tick();
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        let plan = cache.plan_import_sync_snapshot(snapshot, tick, half_life_ticks);
        let report = cache.apply_import_sync_plan(plan);
        self.revision.fetch_add(1, Ordering::AcqRel);
        Ok(report)
    }

    pub(crate) fn summary_with_half_life_ticks(&self, half_life_ticks: u64) -> UserStoreSummary {
        let tick = self.commit_tick();
        let cache = self.cache.read().unwrap_or_else(|p| p.into_inner());
        cache.summary(&self.db_path, false, tick, half_life_ticks)
    }
}
