use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::Mutex;
use std::thread::{self, JoinHandle};

use rusqlite::{params, Connection, OptionalExtension, Row, TransactionBehavior};
use tiger_types::{
    CustomPhraseEntry, InputScheme, LookupNotebookEntry, UpsertPhraseRequest,
    UserSyncForgetTombstone, UserSyncSchemeFloor,
};

use crate::{
    compute_bigram_bonus, compute_legacy_habit_weight, crdt_join_candidate_override,
    traditional_to_simplified, BigramSlot, CandidateOverrideSlot, DraftPhraseSlot, HabitSlot,
    HotCache, NegFeedbackSlot, PersonalEntitySlot, RowMutation, SqliteBatchMutations,
    MAX_PERSISTENT_U64,
};

const WRITER_QUEUE_CAPACITY: usize = 1024;
const WRITER_MAX_BATCH: usize = 256;

#[inline]
fn scheme_opt_to_db(scheme: Option<InputScheme>) -> &'static str {
    match scheme {
        None => "",
        Some(InputScheme::Tiger) => "tiger",
        Some(InputScheme::MohuZrm) => "mohu_zrm",
    }
}

#[inline]
fn scheme_opt_from_db(s: &str) -> Option<InputScheme> {
    match s {
        "tiger" => Some(InputScheme::Tiger),
        "mohu_zrm" => Some(InputScheme::MohuZrm),
        _ => None,
    }
}

pub(crate) struct SyncPersistMeta {
    pub cleared_before_epoch: u64,
    pub reset_floor: u64,
    pub scheme_floors: Vec<UserSyncSchemeFloor>,
    pub forget_tombstones: Vec<UserSyncForgetTombstone>,
}

pub(crate) enum WriteCmd {
    SetCommitTick { tick: u64 },
    BatchMutations(SqliteBatchMutations),
    SyncBatch {
        mutations: SqliteBatchMutations,
        reply: SyncSender<Result<(), String>>,
    },
    SyncSnapshotPersist {
        meta: SyncPersistMeta,
        mutations: SqliteBatchMutations,
        reply: SyncSender<Result<(), String>>,
    },
    UpsertNotebook(Vec<LookupNotebookEntry>),
    UpsertPhrase {
        req: UpsertPhraseRequest,
        code: String,
        comment: String,
        reply: SyncSender<Result<CustomPhraseEntry, String>>,
    },
    DeletePhrase { id: i64, reply: SyncSender<Result<(), String>> },
    ClearHabits {
        cleared_at: u64,
        reset_floor: u64,
        hlc_ts: u64,
        causal_gen: u64,
        clear_phrases: bool,
        clear_notebook: bool,
        reply: SyncSender<Result<(), String>>,
    },
    Flush { ack: SyncSender<Result<(), String>> },
    Shutdown,
}

pub(crate) struct SqliteBackend {
    writer_tx: SyncSender<WriteCmd>,
    writer_handle: Mutex<Option<JoinHandle<()>>>,
}

pub(crate) struct OpenedSqlite {
    pub backend: SqliteBackend,
    pub db_path: String,
    pub wal_enabled: bool,
    pub initial_tick: u64,
    pub cache: HotCache,
}

fn query_rows<T, F>(conn: &Connection, sql: &str, mut map_fn: F) -> Result<Vec<T>, String>
where
    F: FnMut(&Row<'_>) -> rusqlite::Result<T>,
{
    let mut stmt = conn.prepare(sql).map_err(|e| format!("SQLite prepare failed: {e}"))?;
    let rows = stmt.query_map([], &mut map_fn).map_err(|e| format!("SQLite query failed: {e}"))?;
    rows.collect::<rusqlite::Result<Vec<T>>>().map_err(|e| format!("SQLite row error: {e}"))
}

fn read_meta_u64(conn: &Connection, key: &str) -> Result<Option<u64>, String> {
    Ok(conn
        .query_row("SELECT value FROM store_meta WHERE key = ?1", params![key], |r| r.get::<_, String>(0))
        .optional()
        .map_err(|e| format!("Failed reading store_meta.{key}: {e}"))?
        .and_then(|s| s.trim().parse::<u64>().ok())
        .map(|v| v.min(MAX_PERSISTENT_U64)))
}

fn upsert_meta_u64(tx: &rusqlite::Transaction<'_>, key: &str, val: u64) -> rusqlite::Result<()> {
    tx.execute(
        "INSERT INTO store_meta (key, value) VALUES (?1, ?2) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        params![key, val.min(MAX_PERSISTENT_U64).to_string()],
    )?;
    Ok(())
}

fn upsert_meta_hlc_pair(tx: &rusqlite::Transaction<'_>, hlc_ts: u64, causal_gen: u64) -> rusqlite::Result<()> {
    upsert_meta_u64(tx, "hlc_ts", hlc_ts)?;
    upsert_meta_u64(tx, "causal_gen", causal_gen)
}

fn migrate_schema(conn: &mut Connection, initial_tick: u64) -> Result<(), String> {
    let mut ver = read_meta_u64(conn, "schema_version")?.unwrap_or(0) as u32;
    if ver >= 6 {
        return Ok(());
    }

    let tx = conn.transaction().map_err(|e| format!("Schema migration tx failed: {e}"))?;
    if ver < 2 {
        let mut missing_w = [false; 3];
        for (idx, table) in ["code_habits", "user_bigrams", "negative_feedback"].iter().enumerate() {
            let cols = query_rows(&tx, &format!("PRAGMA table_info({table})"), |r| r.get::<_, String>(1))?;
            if !cols.iter().any(|c| c == "weight") {
                missing_w[idx] = true;
                tx.execute_batch(&format!("ALTER TABLE {table} ADD COLUMN weight REAL NOT NULL DEFAULT 0.0;"))
                    .map_err(|e| format!("Failed migrating {table}.weight: {e}"))?;
            }
            if !cols.iter().any(|c| c == "last_tick") {
                tx.execute_batch(&format!("ALTER TABLE {table} ADD COLUMN last_tick INTEGER NOT NULL DEFAULT 0;"))
                    .map_err(|e| format!("Failed migrating {table}.last_tick: {e}"))?;
            }
        }
        if missing_w[0] {
            for (rc, ctx, surf, p, l, n) in query_rows(
                &tx,
                "SELECT raw_code, context_prev, surface, pos_hits, locked_hits, neg_hits FROM code_habits",
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, i64>(3)?.max(0) as u32,
                        r.get::<_, i64>(4)?.max(0) as u32,
                        r.get::<_, i64>(5)?.max(0) as u32,
                    ))
                },
            )? {
                tx.execute(
                    "UPDATE code_habits SET weight = ?1, last_tick = ?2 WHERE raw_code = ?3 AND context_prev = ?4 AND surface = ?5",
                    params![compute_legacy_habit_weight(&ctx, p, l, n), initial_tick as i64, rc, ctx, surf],
                )
                .map_err(|e| format!("Backfill code_habits: {e}"))?;
            }
        }
        if missing_w[1] {
            for (l, r, hits) in query_rows(&tx, "SELECT left_char, right_char, hits FROM user_bigrams", |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, i64>(2)?.max(0) as u32))
            })? {
                tx.execute(
                    "UPDATE user_bigrams SET weight = ?1, last_tick = ?2 WHERE left_char = ?3 AND right_char = ?4",
                    params![compute_bigram_bonus(hits), initial_tick as i64, l, r],
                )
                .map_err(|e| format!("Backfill user_bigrams: {e}"))?;
            }
        }
        if missing_w[2] {
            tx.execute(
                "UPDATE negative_feedback SET weight = MAX(0.0, CAST(count AS REAL)), last_tick = ?1",
                params![initial_tick as i64],
            )
            .map_err(|e| format!("Backfill negative_feedback: {e}"))?;
        }
        ver = 2;
    }

    if ver < 3 {
        tx.execute_batch(
            "CREATE TABLE IF NOT EXISTS draft_phrases (raw_code TEXT NOT NULL, surface TEXT NOT NULL, hits INTEGER NOT NULL, pending_jump REAL NOT NULL DEFAULT 0.0, regime_tag INTEGER NOT NULL DEFAULT 0, last_tick INTEGER NOT NULL DEFAULT 0, updated_at INTEGER NOT NULL, write_gen INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (raw_code, surface));
             CREATE TABLE IF NOT EXISTS sync_scheme_floors (scheme TEXT PRIMARY KEY, cleared_before_epoch INTEGER NOT NULL DEFAULT 0, reset_floor INTEGER NOT NULL DEFAULT 0);
             CREATE TABLE IF NOT EXISTS sync_forget_tombstones (query TEXT NOT NULL, scheme TEXT NOT NULL, forgotten_at_secs INTEGER NOT NULL, reset_floor INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (query, scheme));",
        )
        .map_err(|e| format!("Schema v3 tables: {e}"))?;
        ver = 3;
    }

    if ver < 4 {
        for table in ["code_habits", "negative_feedback", "personal_entities", "draft_phrases"] {
            let cols = query_rows(&tx, &format!("PRAGMA table_info({table})"), |r| r.get::<_, String>(1))?;
            if !cols.iter().any(|c| c == "write_gen") {
                tx.execute_batch(&format!("ALTER TABLE {table} ADD COLUMN write_gen INTEGER NOT NULL DEFAULT 0;"))
                    .map_err(|e| format!("Failed migrating {table}.write_gen: {e}"))?;
            }
        }
        let bg_cols = query_rows(&tx, "PRAGMA table_info(user_bigrams)", |r| r.get::<_, String>(1))?;
        if !bg_cols.iter().any(|c| c == "scheme") {
            tx.execute_batch(
                "CREATE TABLE user_bigrams_v4 (scheme TEXT NOT NULL DEFAULT 'tiger', left_char TEXT NOT NULL, right_char TEXT NOT NULL, hits INTEGER NOT NULL DEFAULT 0, weight REAL NOT NULL DEFAULT 0.0, last_tick INTEGER NOT NULL DEFAULT 0, updated_at INTEGER NOT NULL, write_gen INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (scheme, left_char, right_char));
                 INSERT INTO user_bigrams_v4 (scheme, left_char, right_char, hits, weight, last_tick, updated_at, write_gen)
                 SELECT 'tiger', left_char, right_char, hits, weight, last_tick, updated_at, 0 FROM user_bigrams;
                 DROP TABLE user_bigrams;
                 ALTER TABLE user_bigrams_v4 RENAME TO user_bigrams;",
            )
            .map_err(|e| format!("Failed migrating user_bigrams to v4: {e}"))?;
        } else if !bg_cols.iter().any(|c| c == "write_gen") {
            tx.execute_batch("ALTER TABLE user_bigrams ADD COLUMN write_gen INTEGER NOT NULL DEFAULT 0;")
                .map_err(|e| format!("Failed migrating user_bigrams.write_gen: {e}"))?;
        }

        // Normalize legacy pre-v4 floors to 0 (preserving epoch-only semantics for write_gen = 0 rows)
        // while folding observed timestamps and legacy counters into durable HLC `(hlc_ts, causal_gen)`.
        let old_ce = read_meta_u64(&tx, "cleared_before_epoch")?.unwrap_or(0);
        let old_rf = read_meta_u64(&tx, "reset_floor")?.unwrap_or(0);
        let mut mig_ts = read_meta_u64(&tx, "hlc_ts")?.unwrap_or(0).max(old_ce);
        let mut mig_gen = read_meta_u64(&tx, "causal_gen")?.unwrap_or(0).max(old_rf);
        for (ce, rf) in query_rows(&tx, "SELECT cleared_before_epoch, reset_floor FROM sync_scheme_floors", |r| {
            Ok((r.get::<_, i64>(0)?.max(0) as u64, r.get::<_, i64>(1)?.max(0) as u64))
        })? {
            mig_ts = mig_ts.max(ce);
            mig_gen = mig_gen.max(rf);
        }
        for (ft, rf) in query_rows(&tx, "SELECT forgotten_at_secs, reset_floor FROM sync_forget_tombstones", |r| {
            Ok((r.get::<_, i64>(0)?.max(0) as u64, r.get::<_, i64>(1)?.max(0) as u64))
        })? {
            mig_ts = mig_ts.max(ft);
            mig_gen = mig_gen.max(rf);
        }
        for tbl in ["code_habits", "user_bigrams", "negative_feedback", "personal_entities", "draft_phrases"] {
            let max_t: i64 = tx
                .query_row(&format!("SELECT COALESCE(MAX(updated_at), 0) FROM {tbl}"), [], |r| r.get(0))
                .map_err(|e| format!("Migrate max updated_at {tbl}: {e}"))?;
            mig_ts = mig_ts.max(max_t.max(0) as u64);
        }
        if mig_ts > 0 || mig_gen > 0 {
            upsert_meta_hlc_pair(&tx, mig_ts, mig_gen).map_err(|e| format!("Migrate HLC: {e}"))?;
        }
        if old_rf > 0 {
            upsert_meta_u64(&tx, "reset_floor", 0).map_err(|e| format!("Normalize legacy reset_floor: {e}"))?;
        }
        tx.execute("UPDATE sync_scheme_floors SET reset_floor = 0 WHERE reset_floor != 0", [])
            .map_err(|e| format!("Normalize legacy sync_scheme_floors.reset_floor: {e}"))?;
        tx.execute("UPDATE sync_forget_tombstones SET reset_floor = 0 WHERE reset_floor != 0", [])
            .map_err(|e| format!("Normalize legacy sync_forget_tombstones.reset_floor: {e}"))?;
        ver = 4;
    }

    if ver < 5 {
        for table in ["code_habits", "user_bigrams", "negative_feedback", "personal_entities"] {
            let cols = query_rows(&tx, &format!("PRAGMA table_info({table})"), |r| r.get::<_, String>(1))?;
            if !cols.iter().any(|c| c == "orig_weight") {
                tx.execute_batch(&format!(
                    "ALTER TABLE {table} ADD COLUMN orig_weight REAL NOT NULL DEFAULT 0.0;\
                     UPDATE {table} SET orig_weight = weight;"
                ))
                .map_err(|e| format!("Failed migrating {table}.orig_weight: {e}"))?;
            }
        }
        ver = 5;
    }

    if ver < 6 {
        tx.execute_batch(
            "CREATE TABLE IF NOT EXISTS candidate_overrides (scheme_code TEXT NOT NULL, surface TEXT NOT NULL, op_kind INTEGER NOT NULL, pin_slot INTEGER NOT NULL DEFAULT 0, updated_at INTEGER NOT NULL, write_gen INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (scheme_code, surface));",
        )
        .map_err(|e| format!("Schema v6 candidate_overrides: {e}"))?;
    }

    upsert_meta_u64(&tx, "schema_version", 6).map_err(|e| format!("Record schema_version: {e}"))?;
    tx.commit().map_err(|e| format!("Commit schema migration: {e}"))?;
    Ok(())
}

fn apply_batch_mutations_tx(tx: &rusqlite::Transaction<'_>, m: &SqliteBatchMutations) -> rusqlite::Result<()> {
    for ov in &m.overrides {
        match ov {
            RowMutation::Upsert((sc, surf), s) => {
                tx.execute(
                    "INSERT INTO candidate_overrides (scheme_code, surface, op_kind, pin_slot, updated_at, write_gen)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6)
                     ON CONFLICT(scheme_code, surface) DO UPDATE SET
                         op_kind = excluded.op_kind, pin_slot = excluded.pin_slot,
                         updated_at = excluded.updated_at, write_gen = excluded.write_gen",
                    params![sc, surf, i64::from(s.op_kind), i64::from(s.pin_slot), s.updated_at as i64, s.write_gen as i64],
                )?;
            }
            RowMutation::Delete((sc, surf)) => {
                tx.execute(
                    "DELETE FROM candidate_overrides WHERE scheme_code = ?1 AND surface = ?2",
                    params![sc, surf],
                )?;
            }
        }
    }

    for h in &m.habits {
        match h {
            RowMutation::Upsert((rc, ctx, surf), s) => {
                tx.execute(
                    "INSERT INTO code_habits (raw_code, context_prev, surface, pos_hits, locked_hits, neg_hits, weight, last_tick, updated_at, write_gen, orig_weight)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
                     ON CONFLICT(raw_code, context_prev, surface) DO UPDATE SET
                         pos_hits = excluded.pos_hits, locked_hits = excluded.locked_hits, neg_hits = excluded.neg_hits,
                         weight = excluded.weight, last_tick = excluded.last_tick, updated_at = excluded.updated_at, write_gen = excluded.write_gen, orig_weight = excluded.orig_weight",
                    params![rc, ctx, surf, s.pos_hits as i64, s.locked_hits as i64, s.neg_hits as i64, s.weight, s.last_tick as i64, s.updated_at as i64, s.write_gen as i64, s.weight],
                )?;
            }
            RowMutation::Delete((rc, ctx, surf)) => {
                tx.execute(
                    "DELETE FROM code_habits WHERE raw_code = ?1 AND context_prev = ?2 AND surface = ?3",
                    params![rc, ctx, surf],
                )?;
            }
        }
    }

    let (mut lb, mut rb) = (String::with_capacity(4), String::with_capacity(4));
    for b in &m.bigrams {
        match b {
            RowMutation::Upsert((scheme, l, r), s) => {
                lb.clear();
                rb.clear();
                lb.push(*l);
                rb.push(*r);
                tx.execute(
                    "INSERT INTO user_bigrams (scheme, left_char, right_char, hits, weight, last_tick, updated_at, write_gen, orig_weight)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
                     ON CONFLICT(scheme, left_char, right_char) DO UPDATE SET
                         hits = excluded.hits, weight = excluded.weight, last_tick = excluded.last_tick, updated_at = excluded.updated_at, write_gen = excluded.write_gen, orig_weight = excluded.orig_weight",
                    params![scheme.as_str(), &lb, &rb, s.hits as i64, s.weight, s.last_tick as i64, s.updated_at as i64, s.write_gen as i64, s.weight],
                )?;
            }
            RowMutation::Delete((scheme, l, r)) => {
                lb.clear();
                rb.clear();
                lb.push(*l);
                rb.push(*r);
                tx.execute(
                    "DELETE FROM user_bigrams WHERE scheme = ?1 AND left_char = ?2 AND right_char = ?3",
                    params![scheme.as_str(), &lb, &rb],
                )?;
            }
        }
    }

    for ent in &m.entities {
        match ent {
            RowMutation::Upsert((rc, surf), s) => {
                tx.execute(
                    "INSERT INTO personal_entities (raw_code, surface, weight, confirmations, last_tick, updated_at, write_gen, orig_weight)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
                     ON CONFLICT(raw_code, surface) DO UPDATE SET
                         weight = excluded.weight, confirmations = excluded.confirmations, last_tick = excluded.last_tick, updated_at = excluded.updated_at, write_gen = excluded.write_gen, orig_weight = excluded.orig_weight",
                    params![rc, surf, s.weight, s.confirmations as i64, s.last_tick as i64, s.updated_at as i64, s.write_gen as i64, s.weight],
                )?;
            }
            RowMutation::Delete((rc, surf)) => {
                tx.execute("DELETE FROM personal_entities WHERE raw_code = ?1 AND surface = ?2", params![rc, surf])?;
            }
        }
    }

    for nf in &m.neg_feedback {
        match nf {
            RowMutation::Upsert((rc, rej, pref), s) => {
                tx.execute(
                    "INSERT INTO negative_feedback (raw_code, rejected_surface, preferred_surface, count, weight, last_tick, updated_at, write_gen, orig_weight)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
                     ON CONFLICT(raw_code, rejected_surface, preferred_surface) DO UPDATE SET
                         count = excluded.count, weight = excluded.weight, last_tick = excluded.last_tick, updated_at = excluded.updated_at, write_gen = excluded.write_gen, orig_weight = excluded.orig_weight",
                    params![rc, rej, pref, s.count as i64, s.weight, s.last_tick as i64, s.updated_at as i64, s.write_gen as i64, s.weight],
                )?;
            }
            RowMutation::Delete((rc, rej, pref)) => {
                tx.execute(
                    "DELETE FROM negative_feedback WHERE raw_code = ?1 AND rejected_surface = ?2 AND preferred_surface = ?3",
                    params![rc, rej, pref],
                )?;
            }
        }
    }

    for dr in &m.drafts {
        match dr {
            RowMutation::Upsert((rc, surf), s) => {
                tx.execute(
                    "INSERT INTO draft_phrases (raw_code, surface, hits, pending_jump, regime_tag, last_tick, updated_at, write_gen)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
                     ON CONFLICT(raw_code, surface) DO UPDATE SET
                         hits = excluded.hits, pending_jump = excluded.pending_jump, regime_tag = excluded.regime_tag,
                         last_tick = excluded.last_tick, updated_at = excluded.updated_at, write_gen = excluded.write_gen",
                    params![rc, surf, s.hits as i64, s.pending_jump, i64::from(s.regime_tag), s.last_tick as i64, s.updated_at as i64, s.write_gen as i64],
                )?;
            }
            RowMutation::Delete((rc, surf)) => {
                tx.execute("DELETE FROM draft_phrases WHERE raw_code = ?1 AND surface = ?2", params![rc, surf])?;
            }
        }
    }

    for &id in &m.delete_phrase_ids {
        tx.execute("DELETE FROM custom_phrases WHERE id = ?1", params![id])?;
    }

    if let Some(ft) = &m.upsert_forget_tombstone {
        tx.execute(
            "INSERT INTO sync_forget_tombstones (query, scheme, forgotten_at_secs, reset_floor)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(query, scheme) DO UPDATE SET
                 forgotten_at_secs = excluded.forgotten_at_secs, reset_floor = excluded.reset_floor",
            params![&ft.query, scheme_opt_to_db(ft.scheme), ft.forgotten_at_secs as i64, ft.reset_floor as i64],
        )?;
    }

    if let Some(sf) = &m.upsert_scheme_floor {
        tx.execute(
            "INSERT INTO sync_scheme_floors (scheme, cleared_before_epoch, reset_floor)
             VALUES (?1, ?2, ?3)
             ON CONFLICT(scheme) DO UPDATE SET
                 cleared_before_epoch = excluded.cleared_before_epoch, reset_floor = excluded.reset_floor",
            params![sf.scheme.as_str(), sf.cleared_before_epoch as i64, sf.reset_floor as i64],
        )?;
        tx.execute(
            "DELETE FROM sync_forget_tombstones WHERE scheme = ?1 AND (forgotten_at_secs < ?2 OR (forgotten_at_secs = ?2 AND reset_floor <= ?3))",
            params![sf.scheme.as_str(), sf.cleared_before_epoch as i64, sf.reset_floor as i64],
        )?;
    }

    if let Some((hlc_ts, cg)) = m.hlc {
        upsert_meta_hlc_pair(tx, hlc_ts, cg)?;
    }
    Ok(())
}

fn execute_upsert_phrase_db(conn: &Connection, req: UpsertPhraseRequest, code: String, comment: String) -> Result<CustomPhraseEntry, String> {
    let (content, sort_order, enabled, en_i) = (req.content, req.sort_order, req.enabled, i64::from(req.enabled));
    let final_id = if let Some(id) = req.id.filter(|&i| i > 0) {
        let changed = conn
            .execute(
                "UPDATE custom_phrases SET code = ?1, content = ?2, comment = ?3, sort_order = ?4, enabled = ?5 WHERE id = ?6",
                params![&code, &content, &comment, sort_order, en_i, id],
            )
            .map_err(|e| format!("Update phrase #{id}: {e}"))?;
        if changed == 0 {
            conn.execute(
                "INSERT INTO custom_phrases (id, code, content, comment, sort_order, enabled) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![id, &code, &content, &comment, sort_order, en_i],
            )
            .map_err(|e| format!("Insert phrase #{id}: {e}"))?;
        }
        id
    } else if let Some(id) = conn
        .query_row("SELECT id FROM custom_phrases WHERE code = ?1 AND content = ?2 LIMIT 1", params![&code, &content], |r| r.get::<_, i64>(0))
        .optional()
        .map_err(|e| format!("Check phrase: {e}"))?
    {
        conn.execute("UPDATE custom_phrases SET comment = ?1, sort_order = ?2, enabled = ?3 WHERE id = ?4", params![&comment, sort_order, en_i, id])
            .map_err(|e| format!("Update phrase #{id}: {e}"))?;
        id
    } else {
        conn.execute("INSERT INTO custom_phrases (code, content, comment, sort_order, enabled) VALUES (?1, ?2, ?3, ?4, ?5)", params![&code, &content, &comment, sort_order, en_i])
            .map_err(|e| format!("Insert phrase: {e}"))?;
        conn.last_insert_rowid()
    };
    Ok(CustomPhraseEntry { id: final_id, code, content, comment, sort_order, enabled })
}

fn writer_loop(mut conn: Connection, rx: Receiver<WriteCmd>, initial_tick: u64) {
    let (mut persisted_tick, mut pending_async_err) = (initial_tick, None::<String>);

    while let Ok(first_cmd) = rx.recv() {
        if matches!(first_cmd, WriteCmd::Shutdown) {
            break;
        }
        let (mut batch, mut shutdown_after) = (vec![first_cmd], false);
        while batch.len() < WRITER_MAX_BATCH {
            match rx.try_recv() {
                Ok(WriteCmd::Shutdown) => {
                    shutdown_after = true;
                    break;
                }
                Ok(cmd) => batch.push(cmd),
                Err(_) => break,
            }
        }

        let (mut target_tick, mut idx) = (persisted_tick, 0usize);
        while idx < batch.len() {
            let start = idx;
            while idx < batch.len()
                && matches!(
                    &batch[idx],
                    WriteCmd::SetCommitTick { .. } | WriteCmd::BatchMutations(_) | WriteCmd::UpsertNotebook(_) | WriteCmd::Flush { .. }
                )
            {
                idx += 1;
            }

            if idx > start {
                if batch[start..idx].iter().any(|c| !matches!(c, WriteCmd::Flush { .. })) {
                    match conn.transaction_with_behavior(TransactionBehavior::Immediate) {
                        Ok(tx) => {
                            let res: rusqlite::Result<()> = (|| {
                                for cmd in &batch[start..idx] {
                                    match cmd {
                                        WriteCmd::SetCommitTick { tick } => target_tick = target_tick.max(*tick),
                                        WriteCmd::BatchMutations(m) => {
                                            if let Some(t) = m.set_commit_tick {
                                                target_tick = target_tick.max(t);
                                            }
                                            apply_batch_mutations_tx(&tx, m)?;
                                        }
                                        WriteCmd::UpsertNotebook(entries) => {
                                            for e in entries {
                                                tx.execute(
                                                    "INSERT INTO lookup_notebook (ch, pinyin, full_code, short_code, root_split, lookup_count, updated_at)
                                                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
                                                     ON CONFLICT(ch) DO UPDATE SET
                                                         pinyin = excluded.pinyin, full_code = excluded.full_code, short_code = excluded.short_code,
                                                         root_split = excluded.root_split, lookup_count = excluded.lookup_count, updated_at = excluded.updated_at",
                                                    params![&e.ch, &e.pinyin, &e.full_code, &e.short_code, &e.root_split, e.lookup_count as i64, e.updated_at as i64],
                                                )?;
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                                if target_tick > persisted_tick {
                                    upsert_meta_u64(&tx, "commit_tick", target_tick)?;
                                }
                                Ok(())
                            })();
                            match res.and_then(|()| tx.commit()) {
                                Ok(()) => persisted_tick = persisted_tick.max(target_tick),
                                Err(e) => {
                                    let msg = format!("tiger-store writer batch failed: {e}");
                                    eprintln!("{msg}");
                                    pending_async_err = Some(msg);
                                    target_tick = persisted_tick;
                                }
                            }
                        }
                        Err(e) => {
                            let msg = format!("tiger-store writer tx start failed: {e}");
                            eprintln!("{msg}");
                            pending_async_err = Some(msg);
                            target_tick = persisted_tick;
                        }
                    }
                }
                let acks: Vec<_> = batch
                    .drain(start..idx)
                    .filter_map(|c| if let WriteCmd::Flush { ack } = c { Some(ack) } else { None })
                    .collect();
                if !acks.is_empty() {
                    let res = pending_async_err.take().map_or(Ok(()), Err);
                    for ack in acks {
                        let _ = ack.send(res.clone());
                    }
                }
                idx = start;
                continue;
            }

            match batch.remove(idx) {
                WriteCmd::SyncBatch { mutations, reply } => {
                    let res = (|| -> Result<(), String> {
                        let tx = conn.transaction().map_err(|e| format!("sync batch tx: {e}"))?;
                        apply_batch_mutations_tx(&tx, &mutations).map_err(|e| format!("sync batch apply: {e}"))?;
                        if let Some(t) = mutations.set_commit_tick.filter(|&t| t > persisted_tick) {
                            upsert_meta_u64(&tx, "commit_tick", t).map_err(|e| format!("sync batch tick: {e}"))?;
                        }
                        tx.commit().map_err(|e| format!("sync batch commit: {e}"))?;
                        if let Some(t) = mutations.set_commit_tick {
                            persisted_tick = persisted_tick.max(t);
                            target_tick = persisted_tick;
                        }
                        Ok(())
                    })();
                    let _ = reply.send(res);
                }
                WriteCmd::SyncSnapshotPersist { meta, mutations, reply } => {
                    let res = (|| -> Result<(), String> {
                        let tx = conn.transaction().map_err(|e| format!("sync import tx: {e}"))?;
                        upsert_meta_u64(&tx, "cleared_before_epoch", meta.cleared_before_epoch)
                            .map_err(|e| format!("sync import tombstone: {e}"))?;
                        upsert_meta_u64(&tx, "reset_floor", meta.reset_floor)
                            .map_err(|e| format!("sync import reset_floor: {e}"))?;
                        tx.execute_batch("DELETE FROM sync_scheme_floors; DELETE FROM sync_forget_tombstones;")
                            .map_err(|e| format!("sync import clear tombstones: {e}"))?;
                        for sf in &meta.scheme_floors {
                            tx.execute(
                                "INSERT INTO sync_scheme_floors (scheme, cleared_before_epoch, reset_floor) VALUES (?1, ?2, ?3)",
                                params![sf.scheme.as_str(), sf.cleared_before_epoch as i64, sf.reset_floor as i64],
                            )
                            .map_err(|e| format!("sync import scheme_floor: {e}"))?;
                        }
                        for ft in &meta.forget_tombstones {
                            tx.execute(
                                "INSERT INTO sync_forget_tombstones (query, scheme, forgotten_at_secs, reset_floor) VALUES (?1, ?2, ?3, ?4)",
                                params![&ft.query, scheme_opt_to_db(ft.scheme), ft.forgotten_at_secs as i64, ft.reset_floor as i64],
                            )
                            .map_err(|e| format!("sync import forget_tombstone: {e}"))?;
                        }
                        apply_batch_mutations_tx(&tx, &mutations).map_err(|e| format!("sync import mutations: {e}"))?;
                        tx.commit().map_err(|e| format!("sync import commit: {e}"))
                    })();
                    let _ = reply.send(res);
                }
                WriteCmd::UpsertPhrase { req, code, comment, reply } => {
                    let _ = reply.send(execute_upsert_phrase_db(&conn, req, code, comment));
                }
                WriteCmd::DeletePhrase { id, reply } => {
                    let _ = reply.send(
                        conn.execute("DELETE FROM custom_phrases WHERE id = ?1", params![id])
                            .map(|_| ())
                            .map_err(|e| format!("Delete phrase #{id}: {e}")),
                    );
                }
                WriteCmd::ClearHabits { cleared_at, reset_floor, hlc_ts, causal_gen, clear_phrases, clear_notebook, reply } => {
                    let res = (|| -> Result<(), String> {
                        let tx = conn.transaction().map_err(|e| format!("clear_habits tx: {e}"))?;
                        tx.execute_batch("DELETE FROM code_habits; DELETE FROM user_bigrams; DELETE FROM negative_feedback; DELETE FROM personal_entities; DELETE FROM draft_phrases;")
                            .map_err(|e| format!("clear_habits: {e}"))?;
                        tx.execute(
                            "DELETE FROM sync_scheme_floors WHERE cleared_before_epoch < ?1 OR (cleared_before_epoch = ?1 AND reset_floor <= ?2)",
                            params![cleared_at as i64, reset_floor as i64],
                        )
                        .map_err(|e| format!("clear_habits scheme_floors: {e}"))?;
                        tx.execute(
                            "DELETE FROM sync_forget_tombstones WHERE forgotten_at_secs < ?1 OR (forgotten_at_secs = ?1 AND reset_floor <= ?2)",
                            params![cleared_at as i64, reset_floor as i64],
                        )
                        .map_err(|e| format!("clear_habits forget_tombstones: {e}"))?;
                        upsert_meta_u64(&tx, "cleared_before_epoch", cleared_at).map_err(|e| format!("clear_habits tombstone: {e}"))?;
                        upsert_meta_u64(&tx, "reset_floor", reset_floor).map_err(|e| format!("clear_habits reset_floor: {e}"))?;
                        upsert_meta_hlc_pair(&tx, hlc_ts, causal_gen).map_err(|e| format!("clear_habits hlc: {e}"))?;
                        if clear_phrases {
                            tx.execute_batch("DELETE FROM custom_phrases;").map_err(|e| format!("clear custom_phrases: {e}"))?;
                        }
                        if clear_notebook {
                            tx.execute_batch("DELETE FROM lookup_notebook;").map_err(|e| format!("clear lookup_notebook: {e}"))?;
                        }
                        tx.commit().map_err(|e| format!("clear_habits commit: {e}"))
                    })();
                    let _ = reply.send(res);
                }
                _ => {}
            }
        }
        if shutdown_after {
            break;
        }
    }
}

impl SqliteBackend {
    pub(crate) fn open(db_path: &Path) -> Result<OpenedSqlite, String> {
        if let Some(parent) = db_path.parent().filter(|p| !p.as_os_str().is_empty() && !p.exists()) {
            fs::create_dir_all(parent).map_err(|e| format!("Create dir {}: {e}", parent.display()))?;
        }
        let conn = Connection::open(db_path).map_err(|e| format!("Open SQLite {}: {e}", db_path.display()))?;
        Self::initialize(conn, db_path.display().to_string(), true)
    }

    pub(crate) fn open_in_memory() -> Result<OpenedSqlite, String> {
        let conn = Connection::open_in_memory().map_err(|e| format!("Open in-memory SQLite: {e}"))?;
        Self::initialize(conn, ":memory:".to_string(), false)
    }

    fn initialize(mut conn: Connection, db_path: String, seed_starter_phrases: bool) -> Result<OpenedSqlite, String> {
        conn.execute_batch("PRAGMA busy_timeout = 3000;").map_err(|e| format!("busy_timeout: {e}"))?;
        let mode: String = conn.query_row("PRAGMA journal_mode = WAL;", [], |r| r.get(0)).map_err(|e| format!("journal_mode=WAL: {e}"))?;
        conn.execute_batch("PRAGMA synchronous = NORMAL;").map_err(|e| format!("synchronous=NORMAL: {e}"))?;
        let wal_enabled = mode.eq_ignore_ascii_case("wal");

        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
             CREATE TABLE IF NOT EXISTS store_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
             CREATE TABLE IF NOT EXISTS code_habits (raw_code TEXT NOT NULL, context_prev TEXT NOT NULL, surface TEXT NOT NULL, pos_hits INTEGER NOT NULL DEFAULT 0, locked_hits INTEGER NOT NULL DEFAULT 0, neg_hits INTEGER NOT NULL DEFAULT 0, weight REAL NOT NULL DEFAULT 0.0, last_tick INTEGER NOT NULL DEFAULT 0, updated_at INTEGER NOT NULL, write_gen INTEGER NOT NULL DEFAULT 0, orig_weight REAL NOT NULL DEFAULT 0.0, PRIMARY KEY (raw_code, context_prev, surface));
             CREATE TABLE IF NOT EXISTS user_bigrams (scheme TEXT NOT NULL DEFAULT 'tiger', left_char TEXT NOT NULL, right_char TEXT NOT NULL, hits INTEGER NOT NULL DEFAULT 0, weight REAL NOT NULL DEFAULT 0.0, last_tick INTEGER NOT NULL DEFAULT 0, updated_at INTEGER NOT NULL, write_gen INTEGER NOT NULL DEFAULT 0, orig_weight REAL NOT NULL DEFAULT 0.0, PRIMARY KEY (scheme, left_char, right_char));
             CREATE TABLE IF NOT EXISTS custom_phrases (id INTEGER PRIMARY KEY AUTOINCREMENT, code TEXT NOT NULL, content TEXT NOT NULL, comment TEXT NOT NULL DEFAULT '', sort_order INTEGER NOT NULL DEFAULT 1, enabled INTEGER NOT NULL DEFAULT 1);
             CREATE TABLE IF NOT EXISTS lookup_notebook (ch TEXT PRIMARY KEY, pinyin TEXT NOT NULL, full_code TEXT NOT NULL, short_code TEXT NOT NULL, root_split TEXT NOT NULL, lookup_count INTEGER NOT NULL DEFAULT 1, updated_at INTEGER NOT NULL);
             CREATE TABLE IF NOT EXISTS negative_feedback (raw_code TEXT NOT NULL, rejected_surface TEXT NOT NULL, preferred_surface TEXT NOT NULL, count INTEGER NOT NULL DEFAULT 0, weight REAL NOT NULL DEFAULT 0.0, last_tick INTEGER NOT NULL DEFAULT 0, updated_at INTEGER NOT NULL, write_gen INTEGER NOT NULL DEFAULT 0, orig_weight REAL NOT NULL DEFAULT 0.0, PRIMARY KEY (raw_code, rejected_surface, preferred_surface));
             CREATE TABLE IF NOT EXISTS personal_entities (raw_code TEXT NOT NULL, surface TEXT NOT NULL, weight REAL NOT NULL, confirmations INTEGER NOT NULL, last_tick INTEGER NOT NULL, updated_at INTEGER NOT NULL, write_gen INTEGER NOT NULL DEFAULT 0, orig_weight REAL NOT NULL DEFAULT 0.0, PRIMARY KEY (raw_code, surface));
             CREATE TABLE IF NOT EXISTS draft_phrases (raw_code TEXT NOT NULL, surface TEXT NOT NULL, hits INTEGER NOT NULL, pending_jump REAL NOT NULL DEFAULT 0.0, regime_tag INTEGER NOT NULL DEFAULT 0, last_tick INTEGER NOT NULL DEFAULT 0, updated_at INTEGER NOT NULL, write_gen INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (raw_code, surface));
             CREATE TABLE IF NOT EXISTS candidate_overrides (scheme_code TEXT NOT NULL, surface TEXT NOT NULL, op_kind INTEGER NOT NULL, pin_slot INTEGER NOT NULL DEFAULT 0, updated_at INTEGER NOT NULL, write_gen INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (scheme_code, surface));
             CREATE TABLE IF NOT EXISTS sync_scheme_floors (scheme TEXT PRIMARY KEY, cleared_before_epoch INTEGER NOT NULL DEFAULT 0, reset_floor INTEGER NOT NULL DEFAULT 0);
             CREATE TABLE IF NOT EXISTS sync_forget_tombstones (query TEXT NOT NULL, scheme TEXT NOT NULL, forgotten_at_secs INTEGER NOT NULL, reset_floor INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (query, scheme));",
        )
        .map_err(|e| format!("Init schema: {e}"))?;

        let initial_tick = read_meta_u64(&conn, "commit_tick")?.unwrap_or(0);
        migrate_schema(&mut conn, initial_tick)?;
        if seed_starter_phrases {
            maybe_seed_starter_phrases(&conn)?;
        }
        let (cache, trim_mutations) = load_cache_from_conn(&conn, initial_tick)?;
        if !trim_mutations.is_empty() {
            let tx = conn.transaction().map_err(|e| format!("Fanout trim tx: {e}"))?;
            apply_batch_mutations_tx(&tx, &trim_mutations).map_err(|e| format!("Persist fanout trim: {e}"))?;
            tx.commit().map_err(|e| format!("Commit fanout trim: {e}"))?;
        }
        let (writer_tx, writer_rx) = mpsc::sync_channel(WRITER_QUEUE_CAPACITY);
        let handle = thread::Builder::new()
            .name("tiger-store-writer".to_string())
            .spawn(move || writer_loop(conn, writer_rx, initial_tick))
            .map_err(|e| format!("Spawn SQLite writer: {e}"))?;

        Ok(OpenedSqlite { backend: Self { writer_tx, writer_handle: Mutex::new(Some(handle)) }, db_path, wal_enabled, initial_tick, cache })
    }

    #[inline]
    pub(crate) fn send_async(&self, cmd: WriteCmd) {
        let _ = self.writer_tx.send(cmd);
    }

    pub(crate) fn flush_locked(&self) -> Result<(), String> {
        self.call_sync(|ack| WriteCmd::Flush { ack })
    }

    pub(crate) fn call_sync<T, F>(&self, build: F) -> Result<T, String>
    where
        F: FnOnce(SyncSender<Result<T, String>>) -> WriteCmd,
    {
        let (tx, rx) = mpsc::sync_channel(1);
        self.writer_tx.send(build(tx)).map_err(|_| "UserStore writer thread stopped".to_string())?;
        rx.recv().map_err(|_| "UserStore writer thread disconnected".to_string())?
    }

    pub(crate) fn shutdown(&self) {
        let _ = self.writer_tx.send(WriteCmd::Shutdown);
        if let Ok(mut g) = self.writer_handle.lock() {
            if let Some(h) = g.take() {
                let _ = h.join();
            }
        }
    }
}

fn maybe_seed_starter_phrases(conn: &Connection) -> Result<(), String> {
    if conn
        .query_row("SELECT value FROM meta WHERE key = 'seeded_defaults'", [], |r| r.get::<_, String>(0))
        .optional()
        .map_err(|e| format!("meta query: {e}"))?
        .is_some()
    {
        return Ok(());
    }
    if conn.query_row("SELECT COUNT(*) FROM custom_phrases", [], |r| r.get::<_, i64>(0)).map_err(|e| format!("count phrases: {e}"))? == 0 {
        for (code, content, comment) in [
            ("/gh", "https://github.com/", "GitHub 链接"),
            ("/sig", "Best regards,", "英文签名"),
            ("/shrug", r"¯\_(ツ)_/¯", "耸肩颜文字"),
            ("myime", "虎码二三四码混输", "编码内联短语示例"),
        ] {
            conn.execute("INSERT INTO custom_phrases (code, content, comment, sort_order, enabled) VALUES (?1, ?2, ?3, 1, 1)", params![code, content, comment])
                .map_err(|e| format!("Seed phrase {code}: {e}"))?;
        }
    }
    conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('seeded_defaults', '1')", [])
        .map_err(|e| format!("seeded_defaults: {e}"))?;
    Ok(())
}

fn load_cache_from_conn(conn: &Connection, initial_tick: u64) -> Result<(HotCache, SqliteBatchMutations), String> {
    let cleared_before_epoch = read_meta_u64(conn, "cleared_before_epoch")?.unwrap_or(0);
    let reset_floor = read_meta_u64(conn, "reset_floor")?.unwrap_or(0);
    let mut cache = HotCache {
        cleared_before_epoch,
        reset_floor,
        hlc_ts: read_meta_u64(conn, "hlc_ts")?.unwrap_or(0),
        causal_gen: read_meta_u64(conn, "causal_gen")?.unwrap_or(0),
        ..HotCache::default()
    };
    cache.hlc_observe(cleared_before_epoch, reset_floor);

    for (rc, ctx, surf, pos, locked, neg, w, last_tick, ts, wg) in query_rows(
        conn,
        "SELECT raw_code, context_prev, surface, pos_hits, locked_hits, neg_hits, weight, last_tick, updated_at, write_gen FROM code_habits",
        |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, i64>(3)?.max(0) as u32,
                r.get::<_, i64>(4)?.max(0) as u32,
                r.get::<_, i64>(5)?.max(0) as u32,
                r.get::<_, f64>(6)?,
                r.get::<_, i64>(7)?.max(0) as u64,
                r.get::<_, i64>(8)?.max(0) as u64,
                r.get::<_, i64>(9)?.max(0) as u64,
            ))
        },
    )? {
        cache.hlc_observe(ts, wg);
        let weight = if w.is_finite() { w } else { 0.0 };
        cache.put_habit_slot(&rc, &ctx, &surf, HabitSlot { pos_hits: pos, locked_hits: locked, neg_hits: neg, weight, last_tick, updated_at: ts, write_gen: wg });
    }

    for (scheme_str, l_str, r_str, hits, w, last_tick, ts, wg) in query_rows(
        conn,
        "SELECT scheme, left_char, right_char, hits, weight, last_tick, updated_at, write_gen FROM user_bigrams",
        |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, i64>(3)?.max(0) as u32,
                r.get::<_, f64>(4)?,
                r.get::<_, i64>(5)?.max(0) as u64,
                r.get::<_, i64>(6)?.max(0) as u64,
                r.get::<_, i64>(7)?.max(0) as u64,
            ))
        },
    )? {
        cache.hlc_observe(ts, wg);
        let scheme = InputScheme::parse(&scheme_str).unwrap_or(InputScheme::Tiger);
        let (mut lc, mut rc) = (l_str.chars(), r_str.chars());
        if let (Some(c1), None, Some(c2), None) = (lc.next(), lc.next(), rc.next(), rc.next()) {
            let weight = if w.is_finite() { w.max(0.0) } else { 0.0 };
            cache.bigrams.insert((scheme, c1, c2), BigramSlot { hits, weight, last_tick, updated_at: ts, write_gen: wg });
        }
    }

    cache.phrases = query_rows(
        conn,
        "SELECT id, code, content, comment, sort_order, enabled FROM custom_phrases ORDER BY sort_order ASC, id ASC",
        |r| Ok(CustomPhraseEntry { id: r.get(0)?, code: r.get(1)?, content: r.get(2)?, comment: r.get(3)?, sort_order: r.get(4)?, enabled: r.get::<_, i64>(5)? != 0 }),
    )?;
    cache.rebuild_inline_phrases();

    for e in query_rows(
        conn,
        "SELECT ch, pinyin, full_code, short_code, root_split, lookup_count, updated_at FROM lookup_notebook",
        |r| Ok(LookupNotebookEntry { ch: r.get(0)?, pinyin: r.get(1)?, full_code: r.get(2)?, short_code: r.get(3)?, root_split: r.get(4)?, lookup_count: r.get::<_, i64>(5)?.max(0) as u32, updated_at: r.get::<_, i64>(6)?.max(0) as u64 }),
    )? {
        cache.notebook.insert(e.ch.clone(), e);
    }

    for (rc, rej, pref, count, w, last_tick, ts, wg) in query_rows(
        conn,
        "SELECT raw_code, rejected_surface, preferred_surface, count, weight, last_tick, updated_at, write_gen FROM negative_feedback",
        |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, i64>(3)?.max(0) as u32,
                r.get::<_, f64>(4)?,
                r.get::<_, i64>(5)?.max(0) as u64,
                r.get::<_, i64>(6)?.max(0) as u64,
                r.get::<_, i64>(7)?.max(0) as u64,
            ))
        },
    )? {
        cache.hlc_observe(ts, wg);
        if !rc.is_empty() && !rej.is_empty() && !pref.is_empty() && rej != pref {
            let weight = if w.is_finite() { w.max(0.0) } else { 0.0 };
            cache.negative_feedback.entry(rc).or_default().insert((rej, pref), NegFeedbackSlot { count, weight, last_tick, updated_at: ts, write_gen: wg });
        }
    }

    for (rc, surf, w, confirmations, last_tick, ts, wg) in query_rows(
        conn,
        "SELECT raw_code, surface, weight, confirmations, last_tick, updated_at, write_gen FROM personal_entities",
        |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, f64>(2)?,
                r.get::<_, i64>(3)?.max(0) as u32,
                r.get::<_, i64>(4)?.max(0) as u64,
                r.get::<_, i64>(5)?.max(0) as u64,
                r.get::<_, i64>(6)?.max(0) as u64,
            ))
        },
    )? {
        cache.hlc_observe(ts, wg);
        if !rc.is_empty() && !surf.is_empty() && confirmations > 0 && w.is_finite() && w > 0.0 {
            cache.put_personal_entity(&rc, &surf, PersonalEntitySlot { weight: w, confirmations, last_tick, updated_at: ts, write_gen: wg });
        }
    }

    for (rc, surf, hits, pj, rtag, last_tick, ts, wg) in query_rows(
        conn,
        "SELECT raw_code, surface, hits, pending_jump, regime_tag, last_tick, updated_at, write_gen FROM draft_phrases",
        |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, i64>(2)?.max(0) as u32,
                r.get::<_, f64>(3)?,
                r.get::<_, i64>(4)?.clamp(0, 255) as u8,
                r.get::<_, i64>(5)?.max(0) as u64,
                r.get::<_, i64>(6)?.max(0) as u64,
                r.get::<_, i64>(7)?.max(0) as u64,
            ))
        },
    )? {
        cache.hlc_observe(ts, wg);
        if !rc.is_empty() && !surf.is_empty() && hits > 0 {
            let pending_jump = if pj.is_finite() && pj > 0.0 { pj } else { 0.0 };
            cache.draft_phrases.entry(rc).or_default().insert(
                surf,
                DraftPhraseSlot { hits, pending_jump, regime_tag: rtag, last_tick, updated_at: ts, write_gen: wg },
            );
        }
    }

    for (scheme_str, cleared_epoch, rfloor) in query_rows(
        conn,
        "SELECT scheme, cleared_before_epoch, reset_floor FROM sync_scheme_floors",
        |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?.max(0) as u64, r.get::<_, i64>(2)?.max(0) as u64)),
    )? {
        cache.hlc_observe(cleared_epoch, rfloor);
        if let Some(scheme) = InputScheme::parse(&scheme_str) {
            cache.scheme_floors.insert(scheme, UserSyncSchemeFloor { scheme, cleared_before_epoch: cleared_epoch, reset_floor: rfloor });
        }
    }

    for (query, scheme_str, forgotten_at, rfloor) in query_rows(
        conn,
        "SELECT query, scheme, forgotten_at_secs, reset_floor FROM sync_forget_tombstones",
        |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, i64>(2)?.max(0) as u64, r.get::<_, i64>(3)?.max(0) as u64)),
    )? {
        cache.hlc_observe(forgotten_at, rfloor);
        if !query.is_empty() {
            let scheme = scheme_opt_from_db(&scheme_str);
            cache.forget_tombstones.insert(
                (query.clone(), scheme),
                UserSyncForgetTombstone { query, scheme, forgotten_at_secs: forgotten_at, reset_floor: rfloor },
            );
        }
    }

    let mut overrides: HashMap<String, HashMap<String, CandidateOverrideSlot>> = HashMap::new();
    for (sc, surf, op_kind, pin_slot, ts, wg) in query_rows(
        conn,
        "SELECT scheme_code, surface, op_kind, pin_slot, updated_at, write_gen FROM candidate_overrides",
        |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, i64>(2)?.clamp(0, 255) as u8,
                r.get::<_, i64>(3)?.clamp(0, 255) as u8,
                r.get::<_, i64>(4)?.max(0) as u64,
                r.get::<_, i64>(5)?.max(0) as u64,
            ))
        },
    )? {
        cache.hlc_observe(ts, wg);
        let canon = traditional_to_simplified(surf.trim());
        if !sc.is_empty() && !canon.is_empty() && op_kind <= 2 {
            let incoming = CandidateOverrideSlot { op_kind, pin_slot, updated_at: ts, write_gen: wg };
            let existing = overrides.get(&sc).and_then(|m| m.get(&canon)).copied();
            if let Some(winner) = crdt_join_candidate_override(existing, incoming) {
                overrides.entry(sc).or_default().insert(canon, winner);
            }
        }
    }
    cache.candidate_overrides = overrides;
    let mut trim_mutations = SqliteBatchMutations::default();
    cache.enforce_all_habit_fanout(initial_tick, crate::DEFAULT_HABIT_HALF_LIFE_TICKS, Some(&mut trim_mutations));
    cache.rebuild_reject_tail_index();
    cache.rebuild_rescue_indexes();
    Ok((cache, trim_mutations))
}
