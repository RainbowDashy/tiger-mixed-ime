use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::{Mutex, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{params, Connection, OptionalExtension};
use tiger_types::{
    CustomPhraseEntry, LookupNotebookEntry, UpsertPhraseRequest, UserHabitEntry, UserStoreSummary,
};

use crate::companion::{expand_macros_now, is_cjk_char};
use crate::{CommitSpanRecord, CompanionAssets};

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
}

impl BigramSlot {
    fn new(hits: u32) -> Self {
        Self {
            hits,
            bonus: compute_bigram_bonus(hits),
        }
    }
}

#[derive(Debug, Default)]
struct HotCache {
    /// Global `(raw_code, "", surface)` habits -> zero-allocation `&str` lookup.
    global_habits: HashMap<String, HashMap<String, HabitSlot>>,
    /// Contextual `(prev_char, raw_code, surface)` habits -> zero-allocation `(char, &str, &str)` lookup.
    ctx_habits: HashMap<char, HashMap<String, HashMap<String, HabitSlot>>>,
    /// Fallback for any multi-char `context_prev` rows if ever present in DB.
    extra_ctx_habits: HashMap<(String, String, String), HabitSlot>,
    /// Personal adjacent CJK bigrams `(left_char, right_char)`.
    bigrams: HashMap<(char, char), BigramSlot>,
    /// All custom phrases sorted by `(sort_order ASC, id ASC)`.
    phrases: Vec<CustomPhraseEntry>,
    /// Enabled inline custom phrases (excluding `/` and `;` triggers) indexed by `code`.
    inline_by_code: HashMap<String, Vec<CustomPhraseEntry>>,
    /// Reverse-lookup notebook keyed by single character string.
    notebook: HashMap<String, LookupNotebookEntry>,
}

impl HotCache {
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

    fn get_habit(&self, raw_code: &str, context_prev: Option<char>, surface: &str) -> Option<HabitSlot> {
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
            if p.enabled && !p.code.is_empty() && !p.code.starts_with('/') && !p.code.starts_with(';')
            {
                self.inline_by_code
                    .entry(p.code.clone())
                    .or_default()
                    .push(p.clone());
            }
        }
    }
}

pub(crate) struct UserStoreInner {
    db_path: String,
    wal_enabled: bool,
    conn: Mutex<Connection>,
    cache: RwLock<HotCache>,
}

/// Calibrated habit delta in nats:
/// - `;` lock boost: `1.55 * ln(1 + locked_hits)`
/// - Positive boost: `0.55 * ln(1 + pos_hits)` if `locked_hits > 0 || neg_hits > 0`,
///   else passive boost `(0.22 * ln(1 + pos_hits)).min(0.65)`
/// - Negative penalty: `-1.65 * ln(1 + neg_hits)`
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

fn compute_bigram_bonus(hits: u32) -> f64 {
    if hits == 0 {
        0.0
    } else {
        (0.35 * ((1.0 + hits as f64).ln())).min(1.4)
    }
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

impl UserStoreInner {
    pub(crate) fn open(db_path: &Path) -> Result<Self, String> {
        if let Some(parent) = db_path.parent() {
            if !parent.as_os_str().is_empty() && !parent.exists() {
                fs::create_dir_all(parent).map_err(|e| {
                    format!("Failed creating directory {}: {e}", parent.display())
                })?;
            }
        }
        let conn = Connection::open(db_path)
            .map_err(|e| format!("Failed opening SQLite DB {}: {e}", db_path.display()))?;
        Self::initialize(conn, db_path.display().to_string(), true)
    }

    pub(crate) fn open_in_memory() -> Result<Self, String> {
        let conn = Connection::open_in_memory()
            .map_err(|e| format!("Failed opening in-memory SQLite DB: {e}"))?;
        Self::initialize(conn, ":memory:".to_string(), false)
    }

    fn initialize(
        conn: Connection,
        db_path: String,
        seed_starter_phrases: bool,
    ) -> Result<Self, String> {
        conn.execute_batch("PRAGMA busy_timeout = 3000;")
            .map_err(|e| format!("Failed setting busy_timeout: {e}"))?;
        let mode: String = conn
            .query_row("PRAGMA journal_mode = WAL;", [], |row| row.get(0))
            .map_err(|e| format!("Failed setting journal_mode=WAL: {e}"))?;
        conn.execute_batch("PRAGMA synchronous = NORMAL;")
            .map_err(|e| format!("Failed setting synchronous=NORMAL: {e}"))?;
        let wal_enabled = mode.eq_ignore_ascii_case("wal");

        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS code_habits (
                raw_code TEXT NOT NULL,
                context_prev TEXT NOT NULL,
                surface TEXT NOT NULL,
                pos_hits INTEGER NOT NULL DEFAULT 0,
                locked_hits INTEGER NOT NULL DEFAULT 0,
                neg_hits INTEGER NOT NULL DEFAULT 0,
                updated_at INTEGER NOT NULL,
                PRIMARY KEY (raw_code, context_prev, surface)
            );
            CREATE TABLE IF NOT EXISTS user_bigrams (
                left_char TEXT NOT NULL,
                right_char TEXT NOT NULL,
                hits INTEGER NOT NULL DEFAULT 0,
                updated_at INTEGER NOT NULL,
                PRIMARY KEY (left_char, right_char)
            );
            CREATE TABLE IF NOT EXISTS custom_phrases (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                code TEXT NOT NULL,
                content TEXT NOT NULL,
                comment TEXT NOT NULL DEFAULT '',
                sort_order INTEGER NOT NULL DEFAULT 1,
                enabled INTEGER NOT NULL DEFAULT 1
            );
            CREATE TABLE IF NOT EXISTS lookup_notebook (
                ch TEXT PRIMARY KEY,
                pinyin TEXT NOT NULL,
                full_code TEXT NOT NULL,
                short_code TEXT NOT NULL,
                root_split TEXT NOT NULL,
                lookup_count INTEGER NOT NULL DEFAULT 1,
                updated_at INTEGER NOT NULL
            );",
        )
        .map_err(|e| format!("Failed initializing UserStore schema: {e}"))?;

        if seed_starter_phrases {
            Self::maybe_seed_starter_phrases(&conn)?;
        }

        let cache = Self::load_cache_from_db(&conn)?;

        Ok(Self {
            db_path,
            wal_enabled,
            conn: Mutex::new(conn),
            cache: RwLock::new(cache),
        })
    }

    fn maybe_seed_starter_phrases(conn: &Connection) -> Result<(), String> {
        let seeded: Option<String> = conn
            .query_row(
                "SELECT value FROM meta WHERE key = 'seeded_defaults'",
                [],
                |row| row.get(0),
            )
            .optional()
            .map_err(|e| format!("Failed querying meta table: {e}"))?;

        if seeded.is_some() {
            return Ok(());
        }

        let phrase_count: i64 = conn
            .query_row("SELECT COUNT(*) FROM custom_phrases", [], |row| row.get(0))
            .map_err(|e| format!("Failed counting custom_phrases: {e}"))?;

        if phrase_count == 0 {
            let defaults: &[(&str, &str, &str, i32)] = &[
                ("/gh", "https://github.com/", "GitHub 链接", 1),
                ("/sig", "Best regards,", "英文签名", 1),
                ("/shrug", r"¯\_(ツ)_/¯", "耸肩颜文字", 1),
                ("myime", "虎码二三四码混输", "编码内联短语示例", 1),
            ];
            for &(code, content, comment, sort_order) in defaults {
                conn.execute(
                    "INSERT INTO custom_phrases (code, content, comment, sort_order, enabled)
                     VALUES (?1, ?2, ?3, ?4, 1)",
                    params![code, content, comment, sort_order],
                )
                .map_err(|e| format!("Failed seeding starter phrase {code}: {e}"))?;
            }
        }

        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('seeded_defaults', '1')",
            [],
        )
        .map_err(|e| format!("Failed setting seeded_defaults flag: {e}"))?;

        Ok(())
    }

    fn load_cache_from_db(conn: &Connection) -> Result<HotCache, String> {
        let mut cache = HotCache::default();

        {
            let mut stmt = conn
                .prepare(
                    "SELECT raw_code, context_prev, surface, pos_hits, locked_hits, neg_hits, updated_at
                     FROM code_habits",
                )
                .map_err(|e| format!("Failed preparing code_habits query: {e}"))?;
            let rows = stmt
                .query_map([], |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, i64>(3)?.max(0) as u32,
                        row.get::<_, i64>(4)?.max(0) as u32,
                        row.get::<_, i64>(5)?.max(0) as u32,
                        row.get::<_, i64>(6)?.max(0) as u64,
                    ))
                })
                .map_err(|e| format!("Failed reading code_habits: {e}"))?;

            for row in rows {
                let (raw_code, context_prev, surface, pos, locked, neg, ts) =
                    row.map_err(|e| format!("Row error in code_habits: {e}"))?;
                cache.put_habit(&raw_code, &context_prev, &surface, pos, locked, neg, ts);
            }
        }

        {
            let mut stmt = conn
                .prepare("SELECT left_char, right_char, hits, updated_at FROM user_bigrams")
                .map_err(|e| format!("Failed preparing user_bigrams query: {e}"))?;
            let rows = stmt
                .query_map([], |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, i64>(2)?.max(0) as u32,
                        row.get::<_, i64>(3)?.max(0) as u64,
                    ))
                })
                .map_err(|e| format!("Failed reading user_bigrams: {e}"))?;

            for row in rows {
                let (l_str, r_str, hits, _ts) =
                    row.map_err(|e| format!("Row error in user_bigrams: {e}"))?;
                let mut lc = l_str.chars();
                let mut rc = r_str.chars();
                if let (Some(c1), None, Some(c2), None) =
                    (lc.next(), lc.next(), rc.next(), rc.next())
                {
                    cache.bigrams.insert((c1, c2), BigramSlot::new(hits));
                }
            }
        }

        {
            let mut stmt = conn
                .prepare(
                    "SELECT id, code, content, comment, sort_order, enabled
                     FROM custom_phrases
                     ORDER BY sort_order ASC, id ASC",
                )
                .map_err(|e| format!("Failed preparing custom_phrases query: {e}"))?;
            let rows = stmt
                .query_map([], |row| {
                    Ok(CustomPhraseEntry {
                        id: row.get(0)?,
                        code: row.get(1)?,
                        content: row.get(2)?,
                        comment: row.get(3)?,
                        sort_order: row.get(4)?,
                        enabled: row.get::<_, i64>(5)? != 0,
                    })
                })
                .map_err(|e| format!("Failed reading custom_phrases: {e}"))?;

            for row in rows {
                cache
                    .phrases
                    .push(row.map_err(|e| format!("Row error in custom_phrases: {e}"))?);
            }
            cache.rebuild_inline_phrases();
        }

        {
            let mut stmt = conn
                .prepare(
                    "SELECT ch, pinyin, full_code, short_code, root_split, lookup_count, updated_at
                     FROM lookup_notebook",
                )
                .map_err(|e| format!("Failed preparing lookup_notebook query: {e}"))?;
            let rows = stmt
                .query_map([], |row| {
                    Ok(LookupNotebookEntry {
                        ch: row.get(0)?,
                        pinyin: row.get(1)?,
                        full_code: row.get(2)?,
                        short_code: row.get(3)?,
                        root_split: row.get(4)?,
                        lookup_count: row.get::<_, i64>(5)?.max(0) as u32,
                        updated_at: row.get::<_, i64>(6)?.max(0) as u64,
                    })
                })
                .map_err(|e| format!("Failed reading lookup_notebook: {e}"))?;

            for row in rows {
                let entry = row.map_err(|e| format!("Row error in lookup_notebook: {e}"))?;
                cache.notebook.insert(entry.ch.clone(), entry);
            }
        }

        Ok(cache)
    }

    #[inline]
    pub(crate) fn query_span_delta(
        &self,
        prev_char: Option<char>,
        raw_code: &str,
        surface: &str,
    ) -> f64 {
        if raw_code.is_empty() || surface.is_empty() {
            return 0.0;
        }
        let cache = self.cache.read().unwrap_or_else(|p| p.into_inner());
        if cache.global_habits.is_empty() && cache.ctx_habits.is_empty() {
            return 0.0;
        }

        let global_delta = cache
            .global_habits
            .get(raw_code)
            .and_then(|m| m.get(surface))
            .map_or(0.0, |s| s.net_delta);

        let ctx_delta = match prev_char {
            Some(ch) => cache
                .ctx_habits
                .get(&ch)
                .and_then(|m| m.get(raw_code))
                .and_then(|m| m.get(surface))
                .map_or(0.0, |s| s.net_delta),
            None => 0.0,
        };

        let sum = global_delta + 0.85 * ctx_delta;
        if sum == 0.0 {
            0.0
        } else {
            sum.clamp(-4.5, 4.8)
        }
    }

    #[inline]
    pub(crate) fn query_bigram_bonus(&self, left_char: char, right_char: char) -> f64 {
        let cache = self.cache.read().unwrap_or_else(|p| p.into_inner());
        if cache.bigrams.is_empty() {
            return 0.0;
        }
        cache
            .bigrams
            .get(&(left_char, right_char))
            .map_or(0.0, |b| b.bonus)
    }

    #[inline]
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

    pub(crate) fn record_commit(&self, spans: &[CommitSpanRecord], full_text: &str) {
        if spans.is_empty() && full_text.is_empty() {
            return;
        }
        let ts = now_unix_secs();
        let mut conn = self.conn.lock().unwrap_or_else(|p| p.into_inner());
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());

        let has_personal_phrase_or_lock = spans.iter().any(|sp| {
            sp.was_semicolon_locked
                || sp
                    .beaten_top1_surface
                    .as_deref()
                    .is_some_and(|b| !b.is_empty() && b != sp.surface)
                || sp.surface.chars().filter(|&c| is_cjk_char(c)).count() >= 2
                || cache.inline_by_code.contains_key(&sp.raw_code)
        });

        let Ok(tx) = conn.transaction() else {
            return;
        };

        let mut pending_habit_updates: Vec<(String, Option<char>, String, u32, u32, u32)> =
            Vec::new();

        for sp in spans {
            if sp.raw_code.is_empty() || sp.surface.is_empty() {
                continue;
            }
            if sp.was_semicolon_locked {
                pending_habit_updates.push((
                    sp.raw_code.clone(),
                    None,
                    sp.surface.clone(),
                    1,
                    1,
                    0,
                ));
                if let Some(ch) = sp.prev_char {
                    pending_habit_updates.push((
                        sp.raw_code.clone(),
                        Some(ch),
                        sp.surface.clone(),
                        1,
                        1,
                        0,
                    ));
                }
            } else if let Some(beaten) = sp
                .beaten_top1_surface
                .as_deref()
                .filter(|b| !b.is_empty() && *b != sp.surface)
            {
                pending_habit_updates.push((
                    sp.raw_code.clone(),
                    None,
                    sp.surface.clone(),
                    2,
                    1,
                    0,
                ));
                pending_habit_updates.push((
                    sp.raw_code.clone(),
                    None,
                    beaten.to_string(),
                    0,
                    0,
                    1,
                ));
                if let Some(ch) = sp.prev_char {
                    pending_habit_updates.push((
                        sp.raw_code.clone(),
                        Some(ch),
                        sp.surface.clone(),
                        2,
                        1,
                        0,
                    ));
                    pending_habit_updates.push((
                        sp.raw_code.clone(),
                        Some(ch),
                        beaten.to_string(),
                        0,
                        0,
                        1,
                    ));
                }
            } else if sp.raw_code.len() >= 2 {
                pending_habit_updates.push((
                    sp.raw_code.clone(),
                    None,
                    sp.surface.clone(),
                    1,
                    0,
                    0,
                ));
                if let Some(ch) = sp.prev_char {
                    pending_habit_updates.push((
                        sp.raw_code.clone(),
                        Some(ch),
                        sp.surface.clone(),
                        1,
                        0,
                        0,
                    ));
                }
            }
        }

        let mut ctx_buf = String::with_capacity(4);
        for (raw_code, ctx_char, surface, d_pos, d_lock, d_neg) in &pending_habit_updates {
            ctx_buf.clear();
            if let Some(c) = ctx_char {
                ctx_buf.push(*c);
            }
            let _ = tx.execute(
                "INSERT INTO code_habits (raw_code, context_prev, surface, pos_hits, locked_hits, neg_hits, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
                 ON CONFLICT(raw_code, context_prev, surface) DO UPDATE SET
                     pos_hits = code_habits.pos_hits + excluded.pos_hits,
                     locked_hits = code_habits.locked_hits + excluded.locked_hits,
                     neg_hits = code_habits.neg_hits + excluded.neg_hits,
                     updated_at = excluded.updated_at",
                params![
                    raw_code,
                    &ctx_buf,
                    surface,
                    *d_pos as i64,
                    *d_lock as i64,
                    *d_neg as i64,
                    ts as i64
                ],
            );
        }

        let mut cjk_pairs: Vec<(char, char)> = Vec::new();
        if has_personal_phrase_or_lock && !full_text.is_empty() {
            let chars: Vec<char> = full_text.chars().collect();
            for pair in chars.windows(2) {
                if is_cjk_char(pair[0]) && is_cjk_char(pair[1]) {
                    cjk_pairs.push((pair[0], pair[1]));
                }
            }
            let mut l_str = String::with_capacity(4);
            let mut r_str = String::with_capacity(4);
            for &(c1, c2) in &cjk_pairs {
                l_str.clear();
                r_str.clear();
                l_str.push(c1);
                r_str.push(c2);
                let _ = tx.execute(
                    "INSERT INTO user_bigrams (left_char, right_char, hits, updated_at)
                     VALUES (?1, ?2, 1, ?3)
                     ON CONFLICT(left_char, right_char) DO UPDATE SET
                         hits = user_bigrams.hits + 1,
                         updated_at = excluded.updated_at",
                    params![&l_str, &r_str, ts as i64],
                );
            }
        }

        if tx.commit().is_ok() {
            for (raw_code, ctx_char, surface, d_pos, d_lock, d_neg) in pending_habit_updates {
                let prev = cache.get_habit(&raw_code, ctx_char, &surface);
                let (old_pos, old_lock, old_neg) = prev
                    .map(|s| (s.pos_hits, s.locked_hits, s.neg_hits))
                    .unwrap_or((0, 0, 0));
                ctx_buf.clear();
                if let Some(c) = ctx_char {
                    ctx_buf.push(c);
                }
                cache.put_habit(
                    &raw_code,
                    &ctx_buf,
                    &surface,
                    old_pos.saturating_add(d_pos),
                    old_lock.saturating_add(d_lock),
                    old_neg.saturating_add(d_neg),
                    ts,
                );
            }
            for (c1, c2) in cjk_pairs {
                let new_hits = cache
                    .bigrams
                    .get(&(c1, c2))
                    .map_or(1, |b| b.hits.saturating_add(1));
                cache.bigrams.insert((c1, c2), BigramSlot::new(new_hits));
            }
        }
    }

    pub(crate) fn record_negative_feedback(&self, spans: &[(Option<char>, String, String)]) {
        if spans.is_empty() {
            return;
        }
        let ts = now_unix_secs();
        let mut conn = self.conn.lock().unwrap_or_else(|p| p.into_inner());
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());

        let Ok(tx) = conn.transaction() else {
            return;
        };

        let mut targets: Vec<(String, Option<char>, String)> = Vec::with_capacity(spans.len() * 2);
        for (prev_char, raw_code, surface) in spans {
            if raw_code.is_empty() || surface.is_empty() {
                continue;
            }
            targets.push((raw_code.clone(), None, surface.clone()));
            if let Some(ch) = *prev_char {
                targets.push((raw_code.clone(), Some(ch), surface.clone()));
            }
        }

        let mut ctx_buf = String::with_capacity(4);
        for (raw_code, ctx_char, surface) in &targets {
            ctx_buf.clear();
            if let Some(c) = ctx_char {
                ctx_buf.push(*c);
            }
            let _ = tx.execute(
                "INSERT INTO code_habits (raw_code, context_prev, surface, pos_hits, locked_hits, neg_hits, updated_at)
                 VALUES (?1, ?2, ?3, 0, 0, 2, ?4)
                 ON CONFLICT(raw_code, context_prev, surface) DO UPDATE SET
                     pos_hits = MAX(0, code_habits.pos_hits - 1),
                     neg_hits = code_habits.neg_hits + 2,
                     updated_at = excluded.updated_at",
                params![raw_code, &ctx_buf, surface, ts as i64],
            );
        }

        if tx.commit().is_ok() {
            for (raw_code, ctx_char, surface) in targets {
                let prev = cache.get_habit(&raw_code, ctx_char, &surface);
                let (old_pos, old_lock, old_neg) = prev
                    .map(|s| (s.pos_hits, s.locked_hits, s.neg_hits))
                    .unwrap_or((0, 0, 0));
                ctx_buf.clear();
                if let Some(c) = ctx_char {
                    ctx_buf.push(c);
                }
                cache.put_habit(
                    &raw_code,
                    &ctx_buf,
                    &surface,
                    old_pos.saturating_sub(1),
                    old_lock,
                    old_neg.saturating_add(2),
                    ts,
                );
            }
        }
    }

    pub(crate) fn record_reverse_lookup(&self, text: &str, assets: &CompanionAssets) {
        let cjk_chars: Vec<char> = text.chars().filter(|&c| is_cjk_char(c)).collect();
        if cjk_chars.is_empty() {
            return;
        }
        let ts = now_unix_secs();
        let mut conn = self.conn.lock().unwrap_or_else(|p| p.into_inner());
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());

        let Ok(tx) = conn.transaction() else {
            return;
        };

        let mut updates: Vec<(String, String, String, String, String)> =
            Vec::with_capacity(cjk_chars.len());
        for ch in cjk_chars {
            let ch_str = ch.to_string();
            let (pinyin, full_code, short_code, root_split) = match assets.root_info(ch) {
                Some(info) => (
                    info.tone_pinyin.clone(),
                    info.full_code.clone(),
                    info.short_code.clone(),
                    info.annotated_split.clone(),
                ),
                None => (String::new(), String::new(), String::new(), String::new()),
            };
            let _ = tx.execute(
                "INSERT INTO lookup_notebook (ch, pinyin, full_code, short_code, root_split, lookup_count, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, 1, ?6)
                 ON CONFLICT(ch) DO UPDATE SET
                     pinyin = CASE WHEN excluded.pinyin != '' THEN excluded.pinyin ELSE lookup_notebook.pinyin END,
                     full_code = CASE WHEN excluded.full_code != '' THEN excluded.full_code ELSE lookup_notebook.full_code END,
                     short_code = CASE WHEN excluded.short_code != '' THEN excluded.short_code ELSE lookup_notebook.short_code END,
                     root_split = CASE WHEN excluded.root_split != '' THEN excluded.root_split ELSE lookup_notebook.root_split END,
                     lookup_count = lookup_notebook.lookup_count + 1,
                     updated_at = excluded.updated_at",
                params![&ch_str, &pinyin, &full_code, &short_code, &root_split, ts as i64],
            );
            updates.push((ch_str, pinyin, full_code, short_code, root_split));
        }

        if tx.commit().is_ok() {
            for (ch_str, pinyin, full_code, short_code, root_split) in updates {
                let entry = cache
                    .notebook
                    .entry(ch_str.clone())
                    .or_insert_with(|| LookupNotebookEntry {
                        ch: ch_str,
                        pinyin: String::new(),
                        full_code: String::new(),
                        short_code: String::new(),
                        root_split: String::new(),
                        lookup_count: 0,
                        updated_at: ts,
                    });
                if !pinyin.is_empty() {
                    entry.pinyin = pinyin;
                }
                if !full_code.is_empty() {
                    entry.full_code = full_code;
                }
                if !short_code.is_empty() {
                    entry.short_code = short_code;
                }
                if !root_split.is_empty() {
                    entry.root_split = root_split;
                }
                entry.lookup_count = entry.lookup_count.saturating_add(1);
                entry.updated_at = ts;
            }
        }
    }

    pub(crate) fn upsert_phrase(&self, req: UpsertPhraseRequest) -> Result<CustomPhraseEntry, String> {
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

        let content = req.content;
        let comment = req.comment.trim().to_string();
        let sort_order = req.sort_order;
        let enabled = req.enabled;
        let enabled_int: i64 = if enabled { 1 } else { 0 };

        let conn = self.conn.lock().unwrap_or_else(|p| p.into_inner());
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());

        let final_id = if let Some(id) = req.id.filter(|&i| i > 0) {
            let changed = conn
                .execute(
                    "UPDATE custom_phrases
                     SET code = ?1, content = ?2, comment = ?3, sort_order = ?4, enabled = ?5
                     WHERE id = ?6",
                    params![&code, &content, &comment, sort_order, enabled_int, id],
                )
                .map_err(|e| format!("Failed updating custom phrase #{id}: {e}"))?;
            if changed > 0 {
                id
            } else {
                conn.execute(
                    "INSERT INTO custom_phrases (id, code, content, comment, sort_order, enabled)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                    params![id, &code, &content, &comment, sort_order, enabled_int],
                )
                .map_err(|e| format!("Failed inserting custom phrase #{id}: {e}"))?;
                id
            }
        } else {
            let existing_id: Option<i64> = conn
                .query_row(
                    "SELECT id FROM custom_phrases WHERE code = ?1 AND content = ?2 LIMIT 1",
                    params![&code, &content],
                    |row| row.get(0),
                )
                .optional()
                .map_err(|e| format!("Failed checking existing custom phrase: {e}"))?;

            if let Some(id) = existing_id {
                conn.execute(
                    "UPDATE custom_phrases
                     SET comment = ?1, sort_order = ?2, enabled = ?3
                     WHERE id = ?4",
                    params![&comment, sort_order, enabled_int, id],
                )
                .map_err(|e| format!("Failed updating existing custom phrase #{id}: {e}"))?;
                id
            } else {
                conn.execute(
                    "INSERT INTO custom_phrases (code, content, comment, sort_order, enabled)
                     VALUES (?1, ?2, ?3, ?4, ?5)",
                    params![&code, &content, &comment, sort_order, enabled_int],
                )
                .map_err(|e| format!("Failed inserting custom phrase: {e}"))?;
                conn.last_insert_rowid()
            }
        };

        let entry = CustomPhraseEntry {
            id: final_id,
            code,
            content,
            comment,
            sort_order,
            enabled,
        };

        if let Some(slot) = cache.phrases.iter_mut().find(|p| p.id == final_id) {
            *slot = entry.clone();
        } else {
            cache.phrases.push(entry.clone());
        }
        cache.rebuild_inline_phrases();

        Ok(entry)
    }

    pub(crate) fn delete_phrase(&self, id: i64) -> Result<(), String> {
        let conn = self.conn.lock().unwrap_or_else(|p| p.into_inner());
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());

        conn.execute("DELETE FROM custom_phrases WHERE id = ?1", params![id])
            .map_err(|e| format!("Failed deleting custom phrase #{id}: {e}"))?;

        cache.phrases.retain(|p| p.id != id);
        cache.rebuild_inline_phrases();
        Ok(())
    }

    pub(crate) fn clear_habits(
        &self,
        clear_phrases: bool,
        clear_notebook: bool,
    ) -> Result<(), String> {
        let mut conn = self.conn.lock().unwrap_or_else(|p| p.into_inner());
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());

        let tx = conn
            .transaction()
            .map_err(|e| format!("Failed starting clear_habits transaction: {e}"))?;

        tx.execute_batch("DELETE FROM code_habits; DELETE FROM user_bigrams;")
            .map_err(|e| format!("Failed clearing code_habits/user_bigrams: {e}"))?;

        if clear_phrases {
            tx.execute_batch("DELETE FROM custom_phrases;")
                .map_err(|e| format!("Failed clearing custom_phrases: {e}"))?;
        }
        if clear_notebook {
            tx.execute_batch("DELETE FROM lookup_notebook;")
                .map_err(|e| format!("Failed clearing lookup_notebook: {e}"))?;
        }

        tx.commit()
            .map_err(|e| format!("Failed committing clear_habits: {e}"))?;

        cache.global_habits.clear();
        cache.ctx_habits.clear();
        cache.extra_ctx_habits.clear();
        cache.bigrams.clear();
        if clear_phrases {
            cache.phrases.clear();
            cache.inline_by_code.clear();
        }
        if clear_notebook {
            cache.notebook.clear();
        }

        Ok(())
    }

    pub(crate) fn summary(&self) -> UserStoreSummary {
        let cache = self.cache.read().unwrap_or_else(|p| p.into_inner());

        let mut all_habits: Vec<UserHabitEntry> = Vec::new();
        for (raw_code, by_surf) in &cache.global_habits {
            for (surface, slot) in by_surf {
                all_habits.push(UserHabitEntry {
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
        for (ctx_ch, by_code) in &cache.ctx_habits {
            let ctx_str = ctx_ch.to_string();
            for (raw_code, by_surf) in by_code {
                for (surface, slot) in by_surf {
                    all_habits.push(UserHabitEntry {
                        raw_code: raw_code.clone(),
                        context_prev: ctx_str.clone(),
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
        for ((raw_code, ctx_str, surface), slot) in &cache.extra_ctx_habits {
            all_habits.push(UserHabitEntry {
                raw_code: raw_code.clone(),
                context_prev: ctx_str.clone(),
                surface: surface.clone(),
                pos_hits: slot.pos_hits,
                locked_hits: slot.locked_hits,
                neg_hits: slot.neg_hits,
                net_delta: slot.net_delta,
                updated_at: slot.updated_at,
            });
        }

        let habit_count = all_habits.len();
        all_habits.sort_by(|a, b| {
            b.net_delta
                .abs()
                .total_cmp(&a.net_delta.abs())
                .then_with(|| b.updated_at.cmp(&a.updated_at))
                .then_with(|| a.raw_code.cmp(&b.raw_code))
                .then_with(|| a.surface.cmp(&b.surface))
        });
        all_habits.truncate(50);

        let mut recent_lookups: Vec<LookupNotebookEntry> =
            cache.notebook.values().cloned().collect();
        let notebook_count = recent_lookups.len();
        recent_lookups.sort_by(|a, b| {
            b.updated_at
                .cmp(&a.updated_at)
                .then_with(|| b.lookup_count.cmp(&a.lookup_count))
                .then_with(|| a.ch.cmp(&b.ch))
        });
        recent_lookups.truncate(50);

        UserStoreSummary {
            db_path: self.db_path.clone(),
            wal_enabled: self.wal_enabled,
            habit_count,
            bigram_count: cache.bigrams.len(),
            custom_phrase_count: cache.phrases.len(),
            notebook_count,
            top_habits: all_habits,
            custom_phrases: cache.phrases.clone(),
            recent_lookups,
        }
    }
}
