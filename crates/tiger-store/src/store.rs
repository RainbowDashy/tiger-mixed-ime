use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{params, Connection, OptionalExtension};
use tiger_types::{
    CustomPhraseEntry, LookupNotebookEntry, UpsertPhraseRequest, UserStoreSummary,
    UserSyncImportReport, UserSyncSnapshot,
};

use crate::companion::{expand_macros_now, is_cjk_char};
use crate::{
    compute_bigram_bonus, compute_entry_delta, compute_legacy_habit_weight, forget_bigram_target,
    plan_commit_ops, BigramMutation, BigramSlot, CommitSpanRecord, CommitUndoOps, CompanionAssets,
    EntityMutation, ForgetBigramTarget, HabitMutation, HabitSlot, HotCache, NegFeedbackMutation,
    NegFeedbackRowWrite, NegFeedbackSlot, PersonalEntityEntry, PersonalEntitySlot, RevertEntityOp,
    RevertNegFeedbackOp, SqliteBatchMutations, DEFAULT_HABIT_HALF_LIFE_TICKS,
};

const WRITER_QUEUE_CAPACITY: usize = 1024;
const WRITER_MAX_BATCH: usize = 256;

enum WriteCmd {
    SetCommitTick {
        tick: u64,
    },
    BatchMutations(SqliteBatchMutations),
    UpsertNegFeedback(NegFeedbackRowWrite),
    UpsertNotebook(Vec<LookupNotebookEntry>),
    UpsertPhrase {
        req: UpsertPhraseRequest,
        code: String,
        comment: String,
        reply: SyncSender<Result<CustomPhraseEntry, String>>,
    },
    DeletePhrase {
        id: i64,
        reply: SyncSender<Result<(), String>>,
    },
    ForgetHabit {
        query: String,
        reply: SyncSender<Result<(), String>>,
    },
    ClearHabits {
        cleared_at: u64,
        clear_phrases: bool,
        clear_notebook: bool,
        reply: SyncSender<Result<(), String>>,
    },
    SyncSnapshotPersist {
        cleared_before_epoch: u64,
        mutations: SqliteBatchMutations,
        reply: SyncSender<Result<(), String>>,
    },
    Flush {
        ack: SyncSender<Result<(), String>>,
    },
    Shutdown,
}

pub(crate) struct UserStoreInner {
    db_path: String,
    wal_enabled: bool,
    writer_tx: SyncSender<WriteCmd>,
    writer_handle: Mutex<Option<JoinHandle<()>>>,
    write_order: Mutex<()>,
    cache: RwLock<HotCache>,
    revision: AtomicU64,
    commit_tick: AtomicU64,
}

pub fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn table_has_column(conn: &Connection, table: &str, column: &str) -> Result<bool, String> {
    let sql = format!("PRAGMA table_info({table})");
    let mut stmt = conn
        .prepare(&sql)
        .map_err(|e| format!("Failed preparing PRAGMA table_info({table}): {e}"))?;
    let rows = stmt
        .query_map([], |row| row.get::<_, String>(1))
        .map_err(|e| format!("Failed querying PRAGMA table_info({table}): {e}"))?;
    for row in rows {
        let name = row.map_err(|e| format!("Row error in PRAGMA table_info({table}): {e}"))?;
        if name == column {
            return Ok(true);
        }
    }
    Ok(false)
}

fn migrate_schema(conn: &mut Connection, initial_tick: u64) -> Result<u32, String> {
    let existing_version = conn
        .query_row(
            "SELECT value FROM store_meta WHERE key = 'schema_version'",
            [],
            |row| row.get::<_, String>(0),
        )
        .optional()
        .map_err(|e| format!("Failed reading store_meta.schema_version: {e}"))?
        .and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or(0);
    if existing_version >= 2 {
        return Ok(existing_version);
    }

    let tx = conn
        .transaction()
        .map_err(|e| format!("Failed starting schema migration transaction: {e}"))?;

    // 1. Migrate `code_habits`
    let habits_had_weight = table_has_column(&tx, "code_habits", "weight")?;
    if !habits_had_weight {
        tx.execute_batch("ALTER TABLE code_habits ADD COLUMN weight REAL NOT NULL DEFAULT 0.0;")
            .map_err(|e| format!("Failed migrating code_habits.weight: {e}"))?;
    }
    if !table_has_column(&tx, "code_habits", "last_tick")? {
        tx.execute_batch(
            "ALTER TABLE code_habits ADD COLUMN last_tick INTEGER NOT NULL DEFAULT 0;",
        )
        .map_err(|e| format!("Failed migrating code_habits.last_tick: {e}"))?;
    }
    if !habits_had_weight {
        let legacy_rows: Vec<(String, String, String, u32, u32, u32)> = {
            let mut stmt = tx
                .prepare(
                    "SELECT raw_code, context_prev, surface, pos_hits, locked_hits, neg_hits
                     FROM code_habits",
                )
                .map_err(|e| format!("Failed reading legacy code_habits for migration: {e}"))?;
            let mapped = stmt
                .query_map([], |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, i64>(3)?.max(0) as u32,
                        row.get::<_, i64>(4)?.max(0) as u32,
                        row.get::<_, i64>(5)?.max(0) as u32,
                    ))
                })
                .map_err(|e| format!("Failed mapping legacy code_habits: {e}"))?;
            let mut out = Vec::new();
            for r in mapped {
                out.push(r.map_err(|e| format!("Legacy code_habits row error: {e}"))?);
            }
            out
        };
        for (rc, ctx, surf, p, l, n) in legacy_rows {
            let w = compute_legacy_habit_weight(&ctx, p, l, n);
            tx.execute(
                "UPDATE code_habits SET weight = ?1, last_tick = ?2
                 WHERE raw_code = ?3 AND context_prev = ?4 AND surface = ?5",
                params![w, initial_tick as i64, rc, ctx, surf],
            )
            .map_err(|e| format!("Failed backfilling code_habits.weight: {e}"))?;
        }
    }

    // 2. Migrate `user_bigrams`
    let bigrams_had_weight = table_has_column(&tx, "user_bigrams", "weight")?;
    if !bigrams_had_weight {
        tx.execute_batch("ALTER TABLE user_bigrams ADD COLUMN weight REAL NOT NULL DEFAULT 0.0;")
            .map_err(|e| format!("Failed migrating user_bigrams.weight: {e}"))?;
    }
    if !table_has_column(&tx, "user_bigrams", "last_tick")? {
        tx.execute_batch(
            "ALTER TABLE user_bigrams ADD COLUMN last_tick INTEGER NOT NULL DEFAULT 0;",
        )
        .map_err(|e| format!("Failed migrating user_bigrams.last_tick: {e}"))?;
    }
    if !bigrams_had_weight {
        let legacy_bgs: Vec<(String, String, u32)> = {
            let mut stmt = tx
                .prepare("SELECT left_char, right_char, hits FROM user_bigrams")
                .map_err(|e| format!("Failed reading legacy user_bigrams: {e}"))?;
            let mapped = stmt
                .query_map([], |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, i64>(2)?.max(0) as u32,
                    ))
                })
                .map_err(|e| format!("Failed mapping legacy user_bigrams: {e}"))?;
            let mut out = Vec::new();
            for r in mapped {
                out.push(r.map_err(|e| format!("Legacy user_bigrams row error: {e}"))?);
            }
            out
        };
        for (l, r, hits) in legacy_bgs {
            let w = compute_bigram_bonus(hits);
            tx.execute(
                "UPDATE user_bigrams SET weight = ?1, last_tick = ?2
                 WHERE left_char = ?3 AND right_char = ?4",
                params![w, initial_tick as i64, l, r],
            )
            .map_err(|e| format!("Failed backfilling user_bigrams.weight: {e}"))?;
        }
    }

    // 3. Migrate `negative_feedback`
    let nf_had_weight = table_has_column(&tx, "negative_feedback", "weight")?;
    if !nf_had_weight {
        tx.execute_batch(
            "ALTER TABLE negative_feedback ADD COLUMN weight REAL NOT NULL DEFAULT 0.0;",
        )
        .map_err(|e| format!("Failed migrating negative_feedback.weight: {e}"))?;
    }
    if !table_has_column(&tx, "negative_feedback", "last_tick")? {
        tx.execute_batch(
            "ALTER TABLE negative_feedback ADD COLUMN last_tick INTEGER NOT NULL DEFAULT 0;",
        )
        .map_err(|e| format!("Failed migrating negative_feedback.last_tick: {e}"))?;
    }
    if !nf_had_weight {
        tx.execute(
            "UPDATE negative_feedback SET weight = MAX(0.0, CAST(count AS REAL)), last_tick = ?1",
            params![initial_tick as i64],
        )
        .map_err(|e| format!("Failed backfilling negative_feedback.weight: {e}"))?;
    }

    tx.execute(
        "INSERT INTO store_meta (key, value) VALUES ('schema_version', '2')
         ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        [],
    )
    .map_err(|e| format!("Failed recording store_meta.schema_version: {e}"))?;

    tx.commit()
        .map_err(|e| format!("Failed committing schema migration transaction: {e}"))?;

    Ok(2)
}

fn upsert_neg_feedback_tx(
    tx: &rusqlite::Transaction<'_>,
    row: &NegFeedbackRowWrite,
) -> Result<(), rusqlite::Error> {
    tx.execute(
        "INSERT INTO negative_feedback (raw_code, rejected_surface, preferred_surface, count, weight, last_tick, updated_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
         ON CONFLICT(raw_code, rejected_surface, preferred_surface) DO UPDATE SET
             count = excluded.count,
             weight = excluded.weight,
             last_tick = excluded.last_tick,
             updated_at = excluded.updated_at",
        params![
            &row.raw_code,
            &row.rejected_surface,
            &row.preferred_surface,
            row.count as i64,
            row.weight,
            row.last_tick as i64,
            row.updated_at as i64,
        ],
    )?;
    Ok(())
}

fn apply_batch_mutations_tx(
    tx: &rusqlite::Transaction<'_>,
    m: &SqliteBatchMutations,
) -> Result<(), rusqlite::Error> {
    for h in &m.habits {
        match h {
            HabitMutation::Upsert(row) => {
                tx.execute(
                    "INSERT INTO code_habits (raw_code, context_prev, surface, pos_hits, locked_hits, neg_hits, weight, last_tick, updated_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
                     ON CONFLICT(raw_code, context_prev, surface) DO UPDATE SET
                         pos_hits = excluded.pos_hits,
                         locked_hits = excluded.locked_hits,
                         neg_hits = excluded.neg_hits,
                         weight = excluded.weight,
                         last_tick = excluded.last_tick,
                         updated_at = excluded.updated_at",
                    params![
                        &row.raw_code,
                        &row.context_prev,
                        &row.surface,
                        row.pos_hits as i64,
                        row.locked_hits as i64,
                        row.neg_hits as i64,
                        row.weight,
                        row.last_tick as i64,
                        row.updated_at as i64,
                    ],
                )?;
            }
            HabitMutation::Delete {
                raw_code,
                context_prev,
                surface,
            } => {
                tx.execute(
                    "DELETE FROM code_habits WHERE raw_code = ?1 AND context_prev = ?2 AND surface = ?3",
                    params![raw_code, context_prev, surface],
                )?;
            }
        }
    }

    let mut l_buf = String::with_capacity(4);
    let mut r_buf = String::with_capacity(4);
    for b in &m.bigrams {
        match b {
            BigramMutation::Upsert(row) => {
                l_buf.clear();
                r_buf.clear();
                l_buf.push(row.left_char);
                r_buf.push(row.right_char);
                tx.execute(
                    "INSERT INTO user_bigrams (left_char, right_char, hits, weight, last_tick, updated_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6)
                     ON CONFLICT(left_char, right_char) DO UPDATE SET
                         hits = excluded.hits,
                         weight = excluded.weight,
                         last_tick = excluded.last_tick,
                         updated_at = excluded.updated_at",
                    params![
                        &l_buf,
                        &r_buf,
                        row.hits as i64,
                        row.weight,
                        row.last_tick as i64,
                        row.updated_at as i64,
                    ],
                )?;
            }
            BigramMutation::Delete {
                left_char,
                right_char,
            } => {
                l_buf.clear();
                r_buf.clear();
                l_buf.push(*left_char);
                r_buf.push(*right_char);
                tx.execute(
                    "DELETE FROM user_bigrams WHERE left_char = ?1 AND right_char = ?2",
                    params![&l_buf, &r_buf],
                )?;
            }
        }
    }

    for ent in &m.entities {
        match ent {
            EntityMutation::Upsert(row) => {
                tx.execute(
                    "INSERT INTO personal_entities (raw_code, surface, weight, confirmations, last_tick, updated_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6)
                     ON CONFLICT(raw_code, surface) DO UPDATE SET
                         weight = excluded.weight,
                         confirmations = excluded.confirmations,
                         last_tick = excluded.last_tick,
                         updated_at = excluded.updated_at",
                    params![
                        &row.raw_code,
                        &row.surface,
                        row.weight,
                        row.confirmations as i64,
                        row.last_tick as i64,
                        row.updated_at as i64,
                    ],
                )?;
            }
            EntityMutation::Delete { raw_code, surface } => {
                tx.execute(
                    "DELETE FROM personal_entities WHERE raw_code = ?1 AND surface = ?2",
                    params![raw_code, surface],
                )?;
            }
        }
    }

    for nf in &m.neg_feedback {
        match nf {
            NegFeedbackMutation::Upsert(row) => {
                upsert_neg_feedback_tx(tx, row)?;
            }
            NegFeedbackMutation::Delete {
                raw_code,
                rejected_surface,
                preferred_surface,
            } => {
                tx.execute(
                    "DELETE FROM negative_feedback
                     WHERE raw_code = ?1 AND rejected_surface = ?2 AND preferred_surface = ?3",
                    params![raw_code, rejected_surface, preferred_surface],
                )?;
            }
        }
    }

    Ok(())
}

fn execute_upsert_phrase_db(
    conn: &Connection,
    req: UpsertPhraseRequest,
    code: String,
    comment: String,
) -> Result<CustomPhraseEntry, String> {
    let content = req.content;
    let sort_order = req.sort_order;
    let enabled = req.enabled;
    let enabled_int: i64 = if enabled { 1 } else { 0 };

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

    Ok(CustomPhraseEntry {
        id: final_id,
        code,
        content,
        comment,
        sort_order,
        enabled,
    })
}

fn writer_loop(mut conn: Connection, rx: Receiver<WriteCmd>, initial_tick: u64) {
    let mut persisted_tick = initial_tick;
    let mut pending_async_err: Option<String> = None;

    while let Ok(first_cmd) = rx.recv() {
        if matches!(first_cmd, WriteCmd::Shutdown) {
            break;
        }
        let mut batch = Vec::with_capacity(16);
        batch.push(first_cmd);
        let mut shutdown_after = false;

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

        let mut pending_flush_acks: Vec<SyncSender<Result<(), String>>> = Vec::new();
        let mut target_tick = persisted_tick;

        // Fast batched transaction for async mutations + Flush barriers; synchronous request/reply
        // commands flush preceding async work first and reply immediately after commit.
        let mut idx = 0usize;
        while idx < batch.len() {
            // Collect contiguous async commands + Flush acks into one SQLite transaction.
            let start = idx;
            while idx < batch.len() {
                match &batch[idx] {
                    WriteCmd::SetCommitTick { .. }
                    | WriteCmd::BatchMutations(_)
                    | WriteCmd::UpsertNegFeedback(_)
                    | WriteCmd::UpsertNotebook(_)
                    | WriteCmd::Flush { .. } => {
                        idx += 1;
                    }
                    _ => break,
                }
            }

            if idx > start {
                let has_db_work = batch[start..idx]
                    .iter()
                    .any(|cmd| !matches!(cmd, WriteCmd::Flush { .. }));

                if has_db_work {
                    match conn.transaction() {
                        Ok(tx) => {
                            let apply_res: Result<(), rusqlite::Error> = (|| {
                                for cmd in &mut batch[start..idx] {
                                    match cmd {
                                        WriteCmd::SetCommitTick { tick } => {
                                            if *tick > target_tick {
                                                target_tick = *tick;
                                            }
                                        }
                                        WriteCmd::BatchMutations(m) => {
                                            apply_batch_mutations_tx(&tx, m)?;
                                        }
                                        WriteCmd::UpsertNegFeedback(row) => {
                                            upsert_neg_feedback_tx(&tx, row)?;
                                        }
                                        WriteCmd::UpsertNotebook(entries) => {
                                            for entry in entries {
                                                tx.execute(
                                                    "INSERT INTO lookup_notebook (ch, pinyin, full_code, short_code, root_split, lookup_count, updated_at)
                                                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
                                                     ON CONFLICT(ch) DO UPDATE SET
                                                         pinyin = excluded.pinyin,
                                                         full_code = excluded.full_code,
                                                         short_code = excluded.short_code,
                                                         root_split = excluded.root_split,
                                                         lookup_count = excluded.lookup_count,
                                                         updated_at = excluded.updated_at",
                                                    params![
                                                        &entry.ch,
                                                        &entry.pinyin,
                                                        &entry.full_code,
                                                        &entry.short_code,
                                                        &entry.root_split,
                                                        entry.lookup_count as i64,
                                                        entry.updated_at as i64,
                                                    ],
                                                )?;
                                            }
                                        }
                                        WriteCmd::Flush { .. } => {}
                                        _ => {}
                                    }
                                }

                                if target_tick > persisted_tick {
                                    tx.execute(
                                        "INSERT INTO store_meta (key, value) VALUES ('commit_tick', ?1)
                                         ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                                        params![target_tick.to_string()],
                                    )?;
                                }
                                Ok(())
                            })();

                            match apply_res {
                                Ok(()) => match tx.commit() {
                                    Ok(()) => {
                                        persisted_tick = target_tick;
                                    }
                                    Err(e) => {
                                        let msg = format!("tiger-store writer commit failed: {e}");
                                        eprintln!("{msg}");
                                        pending_async_err = Some(msg);
                                        target_tick = persisted_tick;
                                    }
                                },
                                Err(e) => {
                                    let msg = format!(
                                        "tiger-store writer batch failed (rolling back): {e}"
                                    );
                                    eprintln!("{msg}");
                                    let _ = tx.rollback();
                                    pending_async_err = Some(msg);
                                    target_tick = persisted_tick;
                                }
                            }
                        }
                        Err(e) => {
                            let msg =
                                format!("tiger-store writer failed starting transaction: {e}");
                            eprintln!("{msg}");
                            pending_async_err = Some(msg);
                            target_tick = persisted_tick;
                        }
                    }
                }

                // Drain Flush acks only AFTER transaction commit/rollback completes, surfacing errors.
                for cmd in batch.drain(start..idx) {
                    if let WriteCmd::Flush { ack } = cmd {
                        pending_flush_acks.push(ack);
                    }
                }
                if !pending_flush_acks.is_empty() {
                    let flush_res = match pending_async_err.take() {
                        Some(msg) => Err(msg),
                        None => Ok(()),
                    };
                    for ack in pending_flush_acks.drain(..) {
                        let _ = ack.send(flush_res.clone());
                    }
                }
                idx = start;
                continue;
            }

            // Handle synchronous request-reply command at `batch[idx]`.
            let sync_cmd = batch.remove(idx);
            match sync_cmd {
                WriteCmd::UpsertPhrase {
                    req,
                    code,
                    comment,
                    reply,
                } => {
                    let res = execute_upsert_phrase_db(&conn, req, code, comment);
                    let _ = reply.send(res);
                }
                WriteCmd::DeletePhrase { id, reply } => {
                    let res = conn
                        .execute("DELETE FROM custom_phrases WHERE id = ?1", params![id])
                        .map(|_| ())
                        .map_err(|e| format!("Failed deleting custom phrase #{id}: {e}"));
                    let _ = reply.send(res);
                }
                WriteCmd::ForgetHabit { query, reply } => {
                    let res = (|| -> Result<(), String> {
                        let tx = conn
                            .transaction()
                            .map_err(|e| format!("Failed starting forget_habit transaction: {e}"))?;
                        tx.execute(
                            "DELETE FROM code_habits WHERE raw_code = ?1 OR surface = ?1",
                            params![&query],
                        )
                        .map_err(|e| format!("Failed deleting from code_habits: {e}"))?;
                        tx.execute(
                            "DELETE FROM negative_feedback
                             WHERE raw_code = ?1 OR rejected_surface = ?1 OR preferred_surface = ?1",
                            params![&query],
                        )
                        .map_err(|e| format!("Failed deleting from negative_feedback: {e}"))?;
                        tx.execute(
                            "DELETE FROM personal_entities WHERE raw_code = ?1 OR surface = ?1",
                            params![&query],
                        )
                        .map_err(|e| format!("Failed deleting from personal_entities: {e}"))?;
                        match forget_bigram_target(&query) {
                            ForgetBigramTarget::None => {}
                            ForgetBigramTarget::SingleCjk(c) => {
                                let ch_str = c.to_string();
                                tx.execute(
                                    "DELETE FROM user_bigrams WHERE left_char = ?1 OR right_char = ?1",
                                    params![&ch_str],
                                )
                                .map_err(|e| format!("Failed deleting from user_bigrams: {e}"))?;
                            }
                            ForgetBigramTarget::Pairs(pairs) => {
                                let mut l_buf = String::with_capacity(4);
                                let mut r_buf = String::with_capacity(4);
                                for (l, r) in pairs {
                                    l_buf.clear();
                                    r_buf.clear();
                                    l_buf.push(l);
                                    r_buf.push(r);
                                    tx.execute(
                                        "DELETE FROM user_bigrams WHERE left_char = ?1 AND right_char = ?2",
                                        params![&l_buf, &r_buf],
                                    )
                                    .map_err(|e| {
                                        format!("Failed deleting from user_bigrams: {e}")
                                    })?;
                                }
                            }
                        }
                        tx.commit()
                            .map_err(|e| format!("Failed committing forget_habit: {e}"))
                    })();
                    let _ = reply.send(res);
                }
                WriteCmd::ClearHabits {
                    cleared_at,
                    clear_phrases,
                    clear_notebook,
                    reply,
                } => {
                    let res = (|| -> Result<(), String> {
                        let tx = conn
                            .transaction()
                            .map_err(|e| format!("Failed starting clear_habits transaction: {e}"))?;
                        tx.execute_batch(
                            "DELETE FROM code_habits;
                             DELETE FROM user_bigrams;
                             DELETE FROM negative_feedback;
                             DELETE FROM personal_entities;",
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
                            .map_err(|e| format!("Failed committing clear_habits: {e}"))
                    })();
                    let _ = reply.send(res);
                }
                WriteCmd::SyncSnapshotPersist {
                    cleared_before_epoch,
                    mutations,
                    reply,
                } => {
                    let res = (|| -> Result<(), String> {
                        let tx = conn
                            .transaction()
                            .map_err(|e| format!("Failed starting import_sync_snapshot transaction: {e}"))?;
                        tx.execute(
                            "INSERT INTO store_meta (key, value) VALUES ('cleared_before_epoch', ?1)
                             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                            params![cleared_before_epoch.to_string()],
                        )
                        .map_err(|e| format!("Failed updating cleared_before_epoch tombstone: {e}"))?;
                        if cleared_before_epoch > 0 {
                            let cutoff = cleared_before_epoch as i64;
                            tx.execute("DELETE FROM code_habits WHERE updated_at < ?1", params![cutoff])
                                .map_err(|e| format!("Failed purging stale code_habits: {e}"))?;
                            tx.execute("DELETE FROM user_bigrams WHERE updated_at < ?1", params![cutoff])
                                .map_err(|e| format!("Failed purging stale user_bigrams: {e}"))?;
                            tx.execute(
                                "DELETE FROM negative_feedback WHERE updated_at < ?1",
                                params![cutoff],
                            )
                            .map_err(|e| format!("Failed purging stale negative_feedback: {e}"))?;
                            tx.execute(
                                "DELETE FROM personal_entities WHERE updated_at < ?1",
                                params![cutoff],
                            )
                            .map_err(|e| format!("Failed purging stale personal_entities: {e}"))?;
                        }
                        apply_batch_mutations_tx(&tx, &mutations)
                            .map_err(|e| format!("Failed persisting sync snapshot mutations: {e}"))?;
                        tx.commit()
                            .map_err(|e| format!("Failed committing import_sync_snapshot: {e}"))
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
        mut conn: Connection,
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
                weight REAL NOT NULL DEFAULT 0.0,
                last_tick INTEGER NOT NULL DEFAULT 0,
                updated_at INTEGER NOT NULL,
                PRIMARY KEY (raw_code, context_prev, surface)
            );
            CREATE TABLE IF NOT EXISTS user_bigrams (
                left_char TEXT NOT NULL,
                right_char TEXT NOT NULL,
                hits INTEGER NOT NULL DEFAULT 0,
                weight REAL NOT NULL DEFAULT 0.0,
                last_tick INTEGER NOT NULL DEFAULT 0,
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
            CREATE TABLE IF NOT EXISTS negative_feedback (
                raw_code TEXT NOT NULL,
                rejected_surface TEXT NOT NULL,
                preferred_surface TEXT NOT NULL,
                count INTEGER NOT NULL DEFAULT 0,
                weight REAL NOT NULL DEFAULT 0.0,
                last_tick INTEGER NOT NULL DEFAULT 0,
                updated_at INTEGER NOT NULL,
                PRIMARY KEY (raw_code, rejected_surface, preferred_surface)
            );
            CREATE TABLE IF NOT EXISTS personal_entities (
                raw_code TEXT NOT NULL,
                surface TEXT NOT NULL,
                weight REAL NOT NULL,
                confirmations INTEGER NOT NULL,
                last_tick INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                PRIMARY KEY (raw_code, surface)
            );",
        )
        .map_err(|e| format!("Failed initializing UserStore schema: {e}"))?;

        let initial_tick = conn
            .query_row(
                "SELECT value FROM store_meta WHERE key = 'commit_tick'",
                [],
                |row| row.get::<_, String>(0),
            )
            .optional()
            .map_err(|e| format!("Failed reading store_meta.commit_tick: {e}"))?
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0)
            .min(i64::MAX as u64);

        let schema_version = migrate_schema(&mut conn, initial_tick)?;

        if seed_starter_phrases {
            Self::maybe_seed_starter_phrases(&conn)?;
        }

        let cache = Self::load_cache_from_db(&conn, schema_version)?;
        let (writer_tx, writer_rx) = mpsc::sync_channel(WRITER_QUEUE_CAPACITY);
        let writer_handle = thread::Builder::new()
            .name("tiger-store-writer".to_string())
            .spawn(move || writer_loop(conn, writer_rx, initial_tick))
            .map_err(|e| format!("Failed spawning UserStore SQLite writer thread: {e}"))?;

        Ok(Self {
            db_path,
            wal_enabled,
            writer_tx,
            writer_handle: Mutex::new(Some(writer_handle)),
            write_order: Mutex::new(()),
            cache: RwLock::new(cache),
            revision: AtomicU64::new(1),
            commit_tick: AtomicU64::new(initial_tick),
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
        let _write_guard = self.write_order.lock().unwrap_or_else(|p| p.into_inner());
        let max_tick = i64::MAX as u64;
        let prev = self
            .commit_tick
            .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                Some(cur.saturating_add(delta).min(max_tick))
            })
            .unwrap_or(max_tick);
        let next = prev.saturating_add(delta).min(max_tick);
        let _ = self.writer_tx.send(WriteCmd::SetCommitTick { tick: next });
        next
    }

    fn flush_locked(&self) -> Result<(), String> {
        let (ack_tx, ack_rx) = mpsc::sync_channel(1);
        self.writer_tx
            .send(WriteCmd::Flush { ack: ack_tx })
            .map_err(|_| "UserStore writer thread stopped".to_string())?;
        ack_rx
            .recv()
            .map_err(|_| "UserStore writer thread disconnected".to_string())?
    }

    pub(crate) fn flush_checked(&self) -> Result<(), String> {
        let _write_guard = self.write_order.lock().unwrap_or_else(|p| p.into_inner());
        self.flush_locked()
    }

    pub(crate) fn flush(&self) {
        if let Err(e) = self.flush_checked() {
            eprintln!("tiger-store flush error: {e}");
        }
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

    fn load_cache_from_db(conn: &Connection, schema_version: u32) -> Result<HotCache, String> {
        let mut cache = HotCache::default();

        {
            let mut stmt = conn
                .prepare(
                    "SELECT raw_code, context_prev, surface, pos_hits, locked_hits, neg_hits, weight, last_tick, updated_at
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
                        row.get::<_, f64>(6)?,
                        row.get::<_, i64>(7)?.max(0) as u64,
                        row.get::<_, i64>(8)?.max(0) as u64,
                    ))
                })
                .map_err(|e| format!("Failed reading code_habits: {e}"))?;

            for row in rows {
                let (raw_code, context_prev, surface, pos, locked, neg, weight, last_tick, ts) =
                    row.map_err(|e| format!("Row error in code_habits: {e}"))?;
                let effective_w =
                    if schema_version < 2 && weight == 0.0 && (pos > 0 || locked > 0 || neg > 0) {
                        compute_legacy_habit_weight(&context_prev, pos, locked, neg)
                    } else if weight.is_finite() {
                        weight
                    } else {
                        0.0
                    };
                cache.put_habit_slot(
                    &raw_code,
                    &context_prev,
                    &surface,
                    HabitSlot {
                        pos_hits: pos,
                        locked_hits: locked,
                        neg_hits: neg,
                        weight: effective_w,
                        last_tick,
                        updated_at: ts,
                    },
                );
            }
        }

        {
            let mut stmt = conn
                .prepare(
                    "SELECT left_char, right_char, hits, weight, last_tick, updated_at
                     FROM user_bigrams",
                )
                .map_err(|e| format!("Failed preparing user_bigrams query: {e}"))?;
            let rows = stmt
                .query_map([], |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, i64>(2)?.max(0) as u32,
                        row.get::<_, f64>(3)?,
                        row.get::<_, i64>(4)?.max(0) as u64,
                        row.get::<_, i64>(5)?.max(0) as u64,
                    ))
                })
                .map_err(|e| format!("Failed reading user_bigrams: {e}"))?;

            for row in rows {
                let (l_str, r_str, hits, weight, last_tick, ts) =
                    row.map_err(|e| format!("Row error in user_bigrams: {e}"))?;
                let mut lc = l_str.chars();
                let mut rc = r_str.chars();
                if let (Some(c1), None, Some(c2), None) =
                    (lc.next(), lc.next(), rc.next(), rc.next())
                {
                    let effective_w = if schema_version < 2 && weight == 0.0 && hits > 0 {
                        compute_bigram_bonus(hits)
                    } else if weight.is_finite() {
                        weight.max(0.0)
                    } else {
                        0.0
                    };
                    cache.bigrams.insert(
                        (c1, c2),
                        BigramSlot {
                            hits,
                            weight: effective_w,
                            last_tick,
                            updated_at: ts,
                        },
                    );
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
                .prepare(
                    "SELECT raw_code, rejected_surface, preferred_surface, count, weight, last_tick, updated_at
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
                        row.get::<_, f64>(4)?,
                        row.get::<_, i64>(5)?.max(0) as u64,
                        row.get::<_, i64>(6)?.max(0) as u64,
                    ))
                })
                .map_err(|e| format!("Failed reading negative_feedback: {e}"))?;

            for row in rows {
                let (raw_code, rejected, preferred, count, weight, last_tick, ts) =
                    row.map_err(|e| format!("Row error in negative_feedback: {e}"))?;
                if !raw_code.is_empty()
                    && !rejected.is_empty()
                    && !preferred.is_empty()
                    && rejected != preferred
                {
                    let effective_w = if schema_version < 2 && weight == 0.0 && count > 0 {
                        count as f64
                    } else if weight.is_finite() {
                        weight.max(0.0)
                    } else {
                        0.0
                    };
                    cache
                        .negative_feedback
                        .entry(raw_code)
                        .or_default()
                        .insert(
                            (rejected, preferred),
                            NegFeedbackSlot {
                                count,
                                weight: effective_w,
                                last_tick,
                                updated_at: ts,
                            },
                        );
                }
            }
        }

        {
            let mut stmt = conn
                .prepare(
                    "SELECT raw_code, surface, weight, confirmations, last_tick, updated_at
                     FROM personal_entities",
                )
                .map_err(|e| format!("Failed preparing personal_entities query: {e}"))?;
            let rows = stmt
                .query_map([], |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, f64>(2)?,
                        row.get::<_, i64>(3)?.max(0) as u32,
                        row.get::<_, i64>(4)?.max(0) as u64,
                        row.get::<_, i64>(5)?.max(0) as u64,
                    ))
                })
                .map_err(|e| format!("Failed reading personal_entities: {e}"))?;

            for row in rows {
                let (raw_code, surface, weight, confirmations, last_tick, ts) =
                    row.map_err(|e| format!("Row error in personal_entities: {e}"))?;
                if !raw_code.is_empty() && !surface.is_empty() && confirmations > 0 && weight.is_finite() && weight > 0.0 {
                    cache.put_personal_entity(
                        &raw_code,
                        &surface,
                        PersonalEntitySlot {
                            weight,
                            confirmations,
                            last_tick,
                            updated_at: ts,
                        },
                    );
                }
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
        let _write_guard = self.write_order.lock().unwrap_or_else(|p| p.into_inner());
        let ts = now_unix_secs();
        let tick = self.commit_tick();
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        let (undo_ops, mutations) = cache.apply_commit_plan(plan, tick, ts, half_life_ticks);
        self.revision.fetch_add(1, Ordering::AcqRel);
        let _ = self.writer_tx.send(WriteCmd::BatchMutations(mutations));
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
        let _write_guard = self.write_order.lock().unwrap_or_else(|p| p.into_inner());
        let tick = self.commit_tick();
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        let mutations = cache.apply_revert_commit(ops, tick, half_life_ticks);
        if !mutations.is_empty() {
            self.revision.fetch_add(1, Ordering::AcqRel);
            let _ = self.writer_tx.send(WriteCmd::BatchMutations(mutations));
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
        let _write_guard = self.write_order.lock().unwrap_or_else(|p| p.into_inner());
        let ts = now_unix_secs();
        let tick = self.commit_tick();
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        let mutations = cache.apply_negative_feedback(spans, tick, ts, half_life_ticks);
        if !mutations.is_empty() {
            self.revision.fetch_add(1, Ordering::AcqRel);
            let _ = self.writer_tx.send(WriteCmd::BatchMutations(mutations));
        }
    }

    pub(crate) fn record_paired_correction_with_half_life_ticks(
        &self,
        raw_code: &str,
        rejected_surface: &str,
        preferred_surface: &str,
        half_life_ticks: u64,
    ) -> Option<RevertNegFeedbackOp> {
        let _write_guard = self.write_order.lock().unwrap_or_else(|p| p.into_inner());
        let ts = now_unix_secs();
        let tick = self.commit_tick();
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        let (undo_op, row) = cache.apply_paired_correction(
            raw_code,
            rejected_surface,
            preferred_surface,
            tick,
            ts,
            half_life_ticks,
        )?;
        self.revision.fetch_add(1, Ordering::AcqRel);
        let _ = self.writer_tx.send(WriteCmd::UpsertNegFeedback(row));
        Some(undo_op)
    }

    pub(crate) fn record_personal_entity_with_half_life_ticks(
        &self,
        raw_code: &str,
        surface: &str,
        margin_jump_nats: Option<f64>,
        half_life_ticks: u64,
    ) -> Option<RevertEntityOp> {
        let _write_guard = self.write_order.lock().unwrap_or_else(|p| p.into_inner());
        let ts = now_unix_secs();
        let tick = self.commit_tick();
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        let (undo_op, row) = cache.apply_personal_entity(
            raw_code,
            surface,
            margin_jump_nats,
            tick,
            ts,
            half_life_ticks,
        )?;
        self.revision.fetch_add(1, Ordering::AcqRel);
        let _ = self.writer_tx.send(WriteCmd::BatchMutations(SqliteBatchMutations {
            habits: Vec::new(),
            bigrams: Vec::new(),
            entities: vec![EntityMutation::Upsert(row)],
            neg_feedback: Vec::new(),
        }));
        Some(undo_op)
    }

    pub(crate) fn record_reverse_lookup(&self, text: &str, assets: &CompanionAssets) {
        let cjk_chars: Vec<char> = text.chars().filter(|&c| is_cjk_char(c)).collect();
        if cjk_chars.is_empty() {
            return;
        }
        let _write_guard = self.write_order.lock().unwrap_or_else(|p| p.into_inner());
        let ts = now_unix_secs();
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        let mut updated_entries = Vec::with_capacity(cjk_chars.len());
        for ch in cjk_chars {
            let ch_str = ch.to_string();
            let root = assets.root_info(ch);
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
            if let Some(info) = root {
                if !info.tone_pinyin.is_empty() {
                    entry.pinyin = info.tone_pinyin.clone();
                }
                if !info.full_code.is_empty() {
                    entry.full_code = info.full_code.clone();
                }
                if !info.short_code.is_empty() {
                    entry.short_code = info.short_code.clone();
                }
                if !info.annotated_split.is_empty() {
                    entry.root_split = info.annotated_split.clone();
                }
            }
            entry.lookup_count = entry.lookup_count.saturating_add(1);
            entry.updated_at = ts;
            updated_entries.push(entry.clone());
        }
        let _ = self.writer_tx.send(WriteCmd::UpsertNotebook(updated_entries));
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

        let _write_guard = self.write_order.lock().unwrap_or_else(|p| p.into_inner());
        self.flush_locked()?;
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.writer_tx
            .send(WriteCmd::UpsertPhrase {
                req,
                code,
                comment,
                reply: reply_tx,
            })
            .map_err(|_| "UserStore writer thread stopped".to_string())?;
        let entry = reply_rx
            .recv()
            .map_err(|_| "UserStore writer thread disconnected".to_string())??;

        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        if let Some(slot) = cache.phrases.iter_mut().find(|p| p.id == entry.id) {
            *slot = entry.clone();
        } else {
            cache.phrases.push(entry.clone());
        }
        cache.rebuild_inline_phrases();
        self.revision.fetch_add(1, Ordering::AcqRel);
        Ok(entry)
    }

    pub(crate) fn delete_phrase(&self, id: i64) -> Result<(), String> {
        let _write_guard = self.write_order.lock().unwrap_or_else(|p| p.into_inner());
        self.flush_locked()?;
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.writer_tx
            .send(WriteCmd::DeletePhrase {
                id,
                reply: reply_tx,
            })
            .map_err(|_| "UserStore writer thread stopped".to_string())?;
        reply_rx
            .recv()
            .map_err(|_| "UserStore writer thread disconnected".to_string())??;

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
        let _write_guard = self.write_order.lock().unwrap_or_else(|p| p.into_inner());
        self.flush_locked()?;
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.writer_tx
            .send(WriteCmd::ForgetHabit {
                query: q.to_string(),
                reply: reply_tx,
            })
            .map_err(|_| "UserStore writer thread stopped".to_string())?;
        reply_rx
            .recv()
            .map_err(|_| "UserStore writer thread disconnected".to_string())??;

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
        let _write_guard = self.write_order.lock().unwrap_or_else(|p| p.into_inner());
        self.flush_locked()?;
        let cleared_at = {
            let cache = self.cache.read().unwrap_or_else(|p| p.into_inner());
            now_unix_secs()
                .saturating_add(1)
                .max(cache.cleared_before_epoch)
        };

        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.writer_tx
            .send(WriteCmd::ClearHabits {
                cleared_at,
                clear_phrases,
                clear_notebook,
                reply: reply_tx,
            })
            .map_err(|_| "UserStore writer thread stopped".to_string())?;
        reply_rx
            .recv()
            .map_err(|_| "UserStore writer thread disconnected".to_string())??;

        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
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

        let _write_guard = self.write_order.lock().unwrap_or_else(|p| p.into_inner());
        self.flush_locked()?;
        let tick = self.commit_tick();
        let plan = {
            let cache = self.cache.read().unwrap_or_else(|p| p.into_inner());
            cache.plan_import_sync_snapshot(snapshot, tick, half_life_ticks)
        };

        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.writer_tx
            .send(WriteCmd::SyncSnapshotPersist {
                cleared_before_epoch: plan.effective_cleared,
                mutations: plan.mutations.clone(),
                reply: reply_tx,
            })
            .map_err(|_| "UserStore writer thread stopped".to_string())?;
        reply_rx
            .recv()
            .map_err(|_| "UserStore writer thread disconnected".to_string())??;

        let report = {
            let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
            cache.apply_import_sync_plan(plan)
        };
        self.revision.fetch_add(1, Ordering::AcqRel);
        Ok(report)
    }

    pub(crate) fn summary_with_half_life_ticks(&self, half_life_ticks: u64) -> UserStoreSummary {
        let tick = self.commit_tick();
        let cache = self.cache.read().unwrap_or_else(|p| p.into_inner());
        cache.summary(&self.db_path, self.wal_enabled, tick, half_life_ticks)
    }
}

impl Drop for UserStoreInner {
    fn drop(&mut self) {
        self.flush();
        let _ = self.writer_tx.send(WriteCmd::Shutdown);
        if let Ok(mut guard) = self.writer_handle.lock() {
            if let Some(handle) = guard.take() {
                let _ = handle.join();
            }
        }
    }
}

/// Legacy wall-clock helper retained for compatibility.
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
