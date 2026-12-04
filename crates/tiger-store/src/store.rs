use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::{Mutex, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{params, Connection, OptionalExtension};
use tiger_types::{
    CustomPhraseEntry, LookupNotebookEntry, UpsertPhraseRequest, UserHabitEntry, UserStoreSummary,
    UserSyncAppAffinity, UserSyncBigram, UserSyncHabit, UserSyncImportReport,
    UserSyncNegativeFeedback, UserSyncSnapshot,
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
    /// Global `(raw_code, "", surface)` habits -> zero-allocation `&str` lookup.
    global_habits: HashMap<String, HashMap<String, HabitSlot>>,
    /// Contextual `(prev_char, raw_code, surface)` habits -> zero-allocation `(char, &str, &str)` lookup.
    ctx_habits: HashMap<char, HashMap<String, HashMap<String, HabitSlot>>>,
    /// Fallback for any multi-char `context_prev` rows if ever present in DB.
    extra_ctx_habits: HashMap<(String, String, String), HabitSlot>,
    /// Personal adjacent CJK bigrams `(left_char, right_char)`.
    bigrams: HashMap<(char, char), BigramSlot>,
    /// Per-app surface affinity `app_id -> surface -> slot`.
    app_affinity: HashMap<String, HashMap<String, AppAffinitySlot>>,
    /// Paired negative feedback `raw_code -> (rejected_surface, preferred_surface) -> slot`.
    negative_feedback: HashMap<String, HashMap<(String, String), NegFeedbackSlot>>,
    /// Precomputed O(1) paired correction deltas `raw_code -> surface -> delta`.
    paired_deltas: HashMap<String, HashMap<String, f64>>,
    /// Tombstone watermark persisted in `store_meta.cleared_before_epoch`.
    cleared_before_epoch: u64,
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

    fn rebuild_paired_deltas_for(&mut self, raw_code: &str) {
        let Some(pairs) = self.negative_feedback.get(raw_code) else {
            self.paired_deltas.remove(raw_code);
            return;
        };
        if pairs.is_empty() {
            self.paired_deltas.remove(raw_code);
            return;
        }

        let mut counts: HashMap<&str, (u32, u32)> = HashMap::new();
        for ((rejected, preferred), slot) in pairs {
            if slot.count == 0 {
                continue;
            }
            let rej_entry = counts.entry(rejected.as_str()).or_insert((0, 0));
            rej_entry.0 = rej_entry.0.saturating_add(slot.count);
            let pref_entry = counts.entry(preferred.as_str()).or_insert((0, 0));
            pref_entry.1 = pref_entry.1.saturating_add(slot.count);
        }

        let mut deltas: HashMap<String, f64> = HashMap::with_capacity(counts.len());
        for (surface, (rej_count, pref_count)) in counts {
            let delta = compute_paired_correction_delta(pref_count, rej_count);
            if delta != 0.0 {
                deltas.insert(surface.to_string(), delta);
            }
        }

        if deltas.is_empty() {
            self.paired_deltas.remove(raw_code);
        } else {
            self.paired_deltas.insert(raw_code.to_string(), deltas);
        }
    }

    fn total_habit_count(&self) -> usize {
        let global: usize = self.global_habits.values().map(HashMap::len).sum();
        let ctx: usize = self
            .ctx_habits
            .values()
            .flat_map(|by_code| by_code.values())
            .map(HashMap::len)
            .sum();
        global + ctx + self.extra_ctx_habits.len()
    }
}

pub(crate) struct UserStoreInner {
    db_path: String,
    wal_enabled: bool,
    conn: Mutex<Connection>,
    cache: RwLock<HotCache>,
}

pub const DEFAULT_HABIT_HALF_LIFE_DAYS: f64 = 45.0;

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

/// Apply exponential time decay with `half_life_days` to a learned habit entry.
///
/// If `half_life_days <= 0.0`, `updated_at == 0`, or `now_secs <= updated_at`,
/// the undecayed base delta is returned unchanged.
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

pub fn now_unix_secs() -> u64 {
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
            );
            CREATE TABLE IF NOT EXISTS store_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS app_affinity (
                app_id TEXT NOT NULL,
                surface TEXT NOT NULL,
                hits INTEGER NOT NULL DEFAULT 0,
                updated_at INTEGER NOT NULL,
                PRIMARY KEY (app_id, surface)
            );
            CREATE TABLE IF NOT EXISTS negative_feedback (
                raw_code TEXT NOT NULL,
                rejected_surface TEXT NOT NULL,
                preferred_surface TEXT NOT NULL,
                count INTEGER NOT NULL DEFAULT 0,
                updated_at INTEGER NOT NULL,
                PRIMARY KEY (raw_code, rejected_surface, preferred_surface)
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
                let (l_str, r_str, hits, ts) =
                    row.map_err(|e| format!("Row error in user_bigrams: {e}"))?;
                let mut lc = l_str.chars();
                let mut rc = r_str.chars();
                if let (Some(c1), None, Some(c2), None) =
                    (lc.next(), lc.next(), rc.next(), rc.next())
                {
                    cache.bigrams.insert((c1, c2), BigramSlot::new(hits, ts));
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

        if let Some(raw_val) = conn
            .query_row(
                "SELECT value FROM store_meta WHERE key = 'cleared_before_epoch'",
                [],
                |row| row.get::<_, String>(0),
            )
            .optional()
            .map_err(|e| format!("Failed querying store_meta: {e}"))?
        {
            if let Ok(parsed) = raw_val.trim().parse::<u64>() {
                cache.cleared_before_epoch = parsed;
            }
        }

        {
            let mut stmt = conn
                .prepare("SELECT app_id, surface, hits, updated_at FROM app_affinity")
                .map_err(|e| format!("Failed preparing app_affinity query: {e}"))?;
            let rows = stmt
                .query_map([], |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, i64>(2)?.max(0) as u32,
                        row.get::<_, i64>(3)?.max(0) as u64,
                    ))
                })
                .map_err(|e| format!("Failed reading app_affinity: {e}"))?;

            for row in rows {
                let (app_id, surface, hits, ts) =
                    row.map_err(|e| format!("Row error in app_affinity: {e}"))?;
                if !app_id.is_empty() && !surface.is_empty() {
                    cache
                        .app_affinity
                        .entry(app_id)
                        .or_default()
                        .insert(surface, AppAffinitySlot::new(hits, ts));
                }
            }
        }

        {
            let mut stmt = conn
                .prepare(
                    "SELECT raw_code, rejected_surface, preferred_surface, count, updated_at
                     FROM negative_feedback",
                )
                .map_err(|e| format!("Failed preparing negative_feedback query: {e}"))?;
            let rows = stmt
                .query_map([], |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, i64>(3)?.max(0) as u32,
                        row.get::<_, i64>(4)?.max(0) as u64,
                    ))
                })
                .map_err(|e| format!("Failed reading negative_feedback: {e}"))?;

            for row in rows {
                let (raw_code, rejected, preferred, count, ts) =
                    row.map_err(|e| format!("Row error in negative_feedback: {e}"))?;
                if !raw_code.is_empty()
                    && !rejected.is_empty()
                    && !preferred.is_empty()
                    && rejected != preferred
                {
                    cache
                        .negative_feedback
                        .entry(raw_code)
                        .or_default()
                        .insert(
                            (rejected, preferred),
                            NegFeedbackSlot {
                                count,
                                updated_at: ts,
                            },
                        );
                }
            }

            let codes: Vec<String> = cache.negative_feedback.keys().cloned().collect();
            for code in codes {
                cache.rebuild_paired_deltas_for(&code);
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
        self.query_span_delta_at_with_half_life(
            prev_char,
            raw_code,
            surface,
            now_unix_secs(),
            DEFAULT_HABIT_HALF_LIFE_DAYS,
        )
    }

    #[inline]
    pub(crate) fn query_span_delta_at(
        &self,
        prev_char: Option<char>,
        raw_code: &str,
        surface: &str,
        now_secs: u64,
    ) -> f64 {
        self.query_span_delta_at_with_half_life(
            prev_char,
            raw_code,
            surface,
            now_secs,
            DEFAULT_HABIT_HALF_LIFE_DAYS,
        )
    }

    #[inline]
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

    #[inline]
    fn query_span_delta_at_with_half_life(
        &self,
        prev_char: Option<char>,
        raw_code: &str,
        surface: &str,
        now: u64,
        half_life_days: f64,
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
            .map_or(0.0, |s| {
                compute_decayed_delta(
                    s.pos_hits,
                    s.locked_hits,
                    s.neg_hits,
                    s.updated_at,
                    now,
                    half_life_days,
                )
            });

        let ctx_delta = match prev_char {
            Some(ch) => cache
                .ctx_habits
                .get(&ch)
                .and_then(|m| m.get(raw_code))
                .and_then(|m| m.get(surface))
                .map_or(0.0, |s| {
                    compute_decayed_delta(
                        s.pos_hits,
                        s.locked_hits,
                        s.neg_hits,
                        s.updated_at,
                        now,
                        half_life_days,
                    )
                }),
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
    pub(crate) fn app_affinity_bonus(&self, app_id: &str, surface: &str) -> f64 {
        if app_id.is_empty() || surface.is_empty() {
            return 0.0;
        }
        let cache = self.cache.read().unwrap_or_else(|p| p.into_inner());
        if cache.app_affinity.is_empty() {
            return 0.0;
        }
        cache
            .app_affinity
            .get(app_id)
            .and_then(|m| m.get(surface))
            .map_or(0.0, |s| s.bonus)
    }

    #[inline]
    pub(crate) fn paired_correction_delta(&self, raw_code: &str, surface: &str) -> f64 {
        if raw_code.is_empty() || surface.is_empty() {
            return 0.0;
        }
        let cache = self.cache.read().unwrap_or_else(|p| p.into_inner());
        if cache.paired_deltas.is_empty() {
            return 0.0;
        }
        cache
            .paired_deltas
            .get(raw_code)
            .and_then(|m| m.get(surface))
            .copied()
            .unwrap_or(0.0)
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
                cache.bigrams.insert((c1, c2), BigramSlot::new(new_hits, ts));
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

    pub(crate) fn record_app_commit(&self, app_id: &str, surfaces: &[String]) {
        if app_id.is_empty() || surfaces.is_empty() {
            return;
        }
        let non_empty: Vec<&str> = surfaces
            .iter()
            .map(String::as_str)
            .filter(|s| !s.is_empty())
            .collect();
        if non_empty.is_empty() {
            return;
        }

        let ts = now_unix_secs();
        let mut conn = self.conn.lock().unwrap_or_else(|p| p.into_inner());
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());

        let Ok(tx) = conn.transaction() else {
            return;
        };

        for surface in &non_empty {
            let _ = tx.execute(
                "INSERT INTO app_affinity (app_id, surface, hits, updated_at)
                 VALUES (?1, ?2, 1, ?3)
                 ON CONFLICT(app_id, surface) DO UPDATE SET
                     hits = app_affinity.hits + 1,
                     updated_at = excluded.updated_at",
                params![app_id, surface, ts as i64],
            );
        }

        if tx.commit().is_ok() {
            let by_surface = cache.app_affinity.entry(app_id.to_string()).or_default();
            for surface in non_empty {
                let new_hits = by_surface
                    .get(surface)
                    .map_or(1, |s| s.hits.saturating_add(1));
                by_surface.insert(surface.to_string(), AppAffinitySlot::new(new_hits, ts));
            }
        }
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

        let ts = now_unix_secs();
        let conn = self.conn.lock().unwrap_or_else(|p| p.into_inner());
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());

        let res = conn.execute(
            "INSERT INTO negative_feedback (raw_code, rejected_surface, preferred_surface, count, updated_at)
             VALUES (?1, ?2, ?3, 1, ?4)
             ON CONFLICT(raw_code, rejected_surface, preferred_surface) DO UPDATE SET
                 count = negative_feedback.count + 1,
                 updated_at = excluded.updated_at",
            params![raw_code, rejected_surface, preferred_surface, ts as i64],
        );

        if res.is_ok() {
            let by_pair = cache
                .negative_feedback
                .entry(raw_code.to_string())
                .or_default();
            let key = (rejected_surface.to_string(), preferred_surface.to_string());
            let new_count = by_pair.get(&key).map_or(1, |s| s.count.saturating_add(1));
            by_pair.insert(
                key,
                NegFeedbackSlot {
                    count: new_count,
                    updated_at: ts,
                },
            );
            cache.rebuild_paired_deltas_for(raw_code);
        }
    }

    pub(crate) fn clear_habits(
        &self,
        clear_phrases: bool,
        clear_notebook: bool,
    ) -> Result<(), String> {
        let mut conn = self.conn.lock().unwrap_or_else(|p| p.into_inner());
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());

        let cleared_at = now_unix_secs().max(cache.cleared_before_epoch);

        let tx = conn
            .transaction()
            .map_err(|e| format!("Failed starting clear_habits transaction: {e}"))?;

        tx.execute_batch(
            "DELETE FROM code_habits;
             DELETE FROM user_bigrams;
             DELETE FROM app_affinity;
             DELETE FROM negative_feedback;",
        )
        .map_err(|e| format!("Failed clearing habit tables: {e}"))?;

        tx.execute(
            "INSERT INTO store_meta (key, value) VALUES ('cleared_before_epoch', ?1)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![cleared_at.to_string()],
        )
        .map_err(|e| format!("Failed recording cleared_before_epoch tombstone: {e}"))?;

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
        cache.app_affinity.clear();
        cache.negative_feedback.clear();
        cache.paired_deltas.clear();
        cache.cleared_before_epoch = cleared_at;
        if clear_phrases {
            cache.phrases.clear();
            cache.inline_by_code.clear();
        }
        if clear_notebook {
            cache.notebook.clear();
        }

        Ok(())
    }

    pub(crate) fn export_sync_snapshot(&self) -> UserSyncSnapshot {
        let cache = self.cache.read().unwrap_or_else(|p| p.into_inner());

        let mut habits: Vec<UserSyncHabit> = Vec::with_capacity(cache.total_habit_count());
        for (raw_code, by_surf) in &cache.global_habits {
            for (surface, slot) in by_surf {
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
        for (ctx_ch, by_code) in &cache.ctx_habits {
            let ctx_str = ctx_ch.to_string();
            for (raw_code, by_surf) in by_code {
                for (surface, slot) in by_surf {
                    habits.push(UserSyncHabit {
                        raw_code: raw_code.clone(),
                        context_prev: ctx_str.clone(),
                        surface: surface.clone(),
                        pos_hits: slot.pos_hits,
                        locked_hits: slot.locked_hits,
                        neg_hits: slot.neg_hits,
                        updated_at: slot.updated_at,
                    });
                }
            }
        }
        for ((raw_code, ctx_str, surface), slot) in &cache.extra_ctx_habits {
            habits.push(UserSyncHabit {
                raw_code: raw_code.clone(),
                context_prev: ctx_str.clone(),
                surface: surface.clone(),
                pos_hits: slot.pos_hits,
                locked_hits: slot.locked_hits,
                neg_hits: slot.neg_hits,
                updated_at: slot.updated_at,
            });
        }
        habits.sort_by(|a, b| {
            a.raw_code
                .cmp(&b.raw_code)
                .then_with(|| a.context_prev.cmp(&b.context_prev))
                .then_with(|| a.surface.cmp(&b.surface))
        });

        let mut bigrams: Vec<UserSyncBigram> = cache
            .bigrams
            .iter()
            .map(|((l, r), slot)| UserSyncBigram {
                left_char: l.to_string(),
                right_char: r.to_string(),
                hits: slot.hits,
                updated_at: slot.updated_at,
            })
            .collect();
        bigrams.sort_by(|a, b| {
            a.left_char
                .cmp(&b.left_char)
                .then_with(|| a.right_char.cmp(&b.right_char))
        });

        let mut app_affinity: Vec<UserSyncAppAffinity> = Vec::new();
        for (app_id, by_surf) in &cache.app_affinity {
            for (surface, slot) in by_surf {
                app_affinity.push(UserSyncAppAffinity {
                    app_id: app_id.clone(),
                    surface: surface.clone(),
                    hits: slot.hits,
                    updated_at: slot.updated_at,
                });
            }
        }
        app_affinity.sort_by(|a, b| {
            a.app_id
                .cmp(&b.app_id)
                .then_with(|| a.surface.cmp(&b.surface))
        });

        let mut negative_feedback: Vec<UserSyncNegativeFeedback> = Vec::new();
        for (raw_code, by_pair) in &cache.negative_feedback {
            for ((rejected_surface, preferred_surface), slot) in by_pair {
                negative_feedback.push(UserSyncNegativeFeedback {
                    raw_code: raw_code.clone(),
                    rejected_surface: rejected_surface.clone(),
                    preferred_surface: preferred_surface.clone(),
                    count: slot.count,
                    updated_at: slot.updated_at,
                });
            }
        }
        negative_feedback.sort_by(|a, b| {
            a.raw_code
                .cmp(&b.raw_code)
                .then_with(|| a.rejected_surface.cmp(&b.rejected_surface))
                .then_with(|| a.preferred_surface.cmp(&b.preferred_surface))
        });

        UserSyncSnapshot {
            version: 1,
            exported_at_secs: now_unix_secs(),
            cleared_before_epoch: cache.cleared_before_epoch,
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
        if snapshot.version == 0 || snapshot.version > 1 {
            return Err(format!(
                "Unsupported sync snapshot version: {}",
                snapshot.version
            ));
        }

        let mut conn = self.conn.lock().unwrap_or_else(|p| p.into_inner());
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());

        let effective_cleared = cache
            .cleared_before_epoch
            .max(snapshot.cleared_before_epoch);

        let tx = conn
            .transaction()
            .map_err(|e| format!("Failed starting import_sync_snapshot transaction: {e}"))?;

        tx.execute(
            "INSERT INTO store_meta (key, value) VALUES ('cleared_before_epoch', ?1)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![effective_cleared.to_string()],
        )
        .map_err(|e| format!("Failed updating cleared_before_epoch tombstone: {e}"))?;

        if effective_cleared > 0 {
            let cutoff = effective_cleared as i64;
            tx.execute("DELETE FROM code_habits WHERE updated_at < ?1", params![cutoff])
                .map_err(|e| format!("Failed purging stale code_habits: {e}"))?;
            tx.execute(
                "DELETE FROM user_bigrams WHERE updated_at < ?1",
                params![cutoff],
            )
            .map_err(|e| format!("Failed purging stale user_bigrams: {e}"))?;
            tx.execute(
                "DELETE FROM app_affinity WHERE updated_at < ?1",
                params![cutoff],
            )
            .map_err(|e| format!("Failed purging stale app_affinity: {e}"))?;
            tx.execute(
                "DELETE FROM negative_feedback WHERE updated_at < ?1",
                params![cutoff],
            )
            .map_err(|e| format!("Failed purging stale negative_feedback: {e}"))?;
        }

        let mut habits_merged = 0usize;
        for h in &snapshot.habits {
            if h.raw_code.is_empty() || h.surface.is_empty() || h.updated_at < effective_cleared {
                continue;
            }
            tx.execute(
                "INSERT INTO code_habits (raw_code, context_prev, surface, pos_hits, locked_hits, neg_hits, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
                 ON CONFLICT(raw_code, context_prev, surface) DO UPDATE SET
                     pos_hits = MAX(code_habits.pos_hits, excluded.pos_hits),
                     locked_hits = MAX(code_habits.locked_hits, excluded.locked_hits),
                     neg_hits = MAX(code_habits.neg_hits, excluded.neg_hits),
                     updated_at = MAX(code_habits.updated_at, excluded.updated_at)",
                params![
                    &h.raw_code,
                    &h.context_prev,
                    &h.surface,
                    h.pos_hits as i64,
                    h.locked_hits as i64,
                    h.neg_hits as i64,
                    h.updated_at as i64,
                ],
            )
            .map_err(|e| format!("Failed merging sync habit: {e}"))?;
            habits_merged += 1;
        }

        let mut bigrams_merged = 0usize;
        for b in &snapshot.bigrams {
            if b.left_char.chars().count() != 1
                || b.right_char.chars().count() != 1
                || b.updated_at < effective_cleared
            {
                continue;
            }
            tx.execute(
                "INSERT INTO user_bigrams (left_char, right_char, hits, updated_at)
                 VALUES (?1, ?2, ?3, ?4)
                 ON CONFLICT(left_char, right_char) DO UPDATE SET
                     hits = MAX(user_bigrams.hits, excluded.hits),
                     updated_at = MAX(user_bigrams.updated_at, excluded.updated_at)",
                params![&b.left_char, &b.right_char, b.hits as i64, b.updated_at as i64],
            )
            .map_err(|e| format!("Failed merging sync bigram: {e}"))?;
            bigrams_merged += 1;
        }

        let mut app_affinity_merged = 0usize;
        for a in &snapshot.app_affinity {
            if a.app_id.is_empty() || a.surface.is_empty() || a.updated_at < effective_cleared {
                continue;
            }
            tx.execute(
                "INSERT INTO app_affinity (app_id, surface, hits, updated_at)
                 VALUES (?1, ?2, ?3, ?4)
                 ON CONFLICT(app_id, surface) DO UPDATE SET
                     hits = MAX(app_affinity.hits, excluded.hits),
                     updated_at = MAX(app_affinity.updated_at, excluded.updated_at)",
                params![&a.app_id, &a.surface, a.hits as i64, a.updated_at as i64],
            )
            .map_err(|e| format!("Failed merging sync app_affinity: {e}"))?;
            app_affinity_merged += 1;
        }

        let mut negative_feedback_merged = 0usize;
        for n in &snapshot.negative_feedback {
            if n.raw_code.is_empty()
                || n.rejected_surface.is_empty()
                || n.preferred_surface.is_empty()
                || n.rejected_surface == n.preferred_surface
                || n.updated_at < effective_cleared
            {
                continue;
            }
            tx.execute(
                "INSERT INTO negative_feedback (raw_code, rejected_surface, preferred_surface, count, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5)
                 ON CONFLICT(raw_code, rejected_surface, preferred_surface) DO UPDATE SET
                     count = MAX(negative_feedback.count, excluded.count),
                     updated_at = MAX(negative_feedback.updated_at, excluded.updated_at)",
                params![
                    &n.raw_code,
                    &n.rejected_surface,
                    &n.preferred_surface,
                    n.count as i64,
                    n.updated_at as i64,
                ],
            )
            .map_err(|e| format!("Failed merging sync negative_feedback: {e}"))?;
            negative_feedback_merged += 1;
        }

        tx.commit()
            .map_err(|e| format!("Failed committing import_sync_snapshot: {e}"))?;

        *cache = Self::load_cache_from_db(&conn)?;
        let total_habits = cache.total_habit_count();

        Ok(UserSyncImportReport {
            habits_merged,
            bigrams_merged,
            app_affinity_merged,
            negative_feedback_merged,
            total_habits,
        })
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
