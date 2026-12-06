//! Production multi-session LRU pool, bounded live-context entity ingestion,
//! and preemptible two-phase asynchronous Stage-2 neural reranking (`AsyncEngineHost`).

use std::collections::HashMap;
#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::{Condvar, Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};
#[cfg(not(target_arch = "wasm32"))]
use std::thread::{self, JoinHandle};

use tiger_types::{DecodeConfig, KeyAction, SessionSnapshot};
#[cfg(not(target_arch = "wasm32"))]
use tiger_types::{EngineStats, RuntimeStatus};

use crate::lm::is_cjk_char;
#[cfg(not(target_arch = "wasm32"))]
use crate::neural::NeuralCancelToken;
use crate::session::Session;
#[cfg(not(target_arch = "wasm32"))]
use crate::{load_persisted_config, save_persisted_config};
use crate::Engine;

/// Maximum number of concurrently active input sessions retained in `SessionPool` / `AsyncEngineHost`.
pub const MAX_ACTIVE_SESSIONS: usize = 32;

/// Maximum number of ephemeral live-context entities retained in `SessionPool` / `AsyncEngineHost`.
pub const MAX_LIVE_ENTITIES: usize = 256;

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn lock_unpoison<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn read_unpoison<T>(rw: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    match rw.read() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn write_unpoison<T>(rw: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    match rw.write() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Bounded LRU buffer of ephemeral live-context entity boosts shared by `SessionPool` and `AsyncEngineHost`.
struct LiveContextBuffer {
    tick: u64,
    entities: HashMap<String, f64>,
    entity_ticks: HashMap<String, u64>,
    snapshot: Option<Arc<HashMap<String, f64>>>,
}

impl LiveContextBuffer {
    fn new() -> Self {
        Self {
            tick: 0,
            entities: HashMap::new(),
            entity_ticks: HashMap::new(),
            snapshot: None,
        }
    }

    fn bump_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    fn ingest_text(&mut self, text: &str) -> usize {
        let chars: Vec<char> = text.chars().collect();
        let mut idx = 0usize;
        let mut ingested = 0usize;

        while idx < chars.len() {
            if is_cjk_char(chars[idx]) {
                let start = idx;
                while idx < chars.len() && is_cjk_char(chars[idx]) {
                    idx += 1;
                }
                let run_len = idx - start;
                if (2..=6).contains(&run_len) {
                    let entity: String = chars[start..idx].iter().collect();
                    self.upsert(entity, 1.15);
                    ingested += 1;
                } else if run_len > 6 {
                    // For longer CJK runs, capture sliding 2..=4 char windows (capped per run).
                    let mut run_added = 0usize;
                    'outer: for wlen in [4usize, 3, 2] {
                        for pos in start..=(idx - wlen) {
                            let entity: String = chars[pos..pos + wlen].iter().collect();
                            self.upsert(entity, 0.95);
                            ingested += 1;
                            run_added += 1;
                            if run_added >= 16 {
                                break 'outer;
                            }
                        }
                    }
                }
            } else if is_ascii_ident_char(chars[idx]) {
                let start = idx;
                while idx < chars.len() && is_ascii_ident_char(chars[idx]) {
                    idx += 1;
                }
                let run_len = idx - start;
                if (3..=24).contains(&run_len)
                    && chars[start..idx].iter().any(|c| c.is_ascii_alphabetic())
                {
                    let entity: String = chars[start..idx].iter().collect();
                    self.upsert(entity, 1.25);
                    ingested += 1;
                }
            } else {
                idx += 1;
            }
        }

        if ingested > 0 {
            self.snapshot = Some(Arc::new(self.entities.clone()));
        }
        ingested
    }

    fn upsert(&mut self, entity: String, base_bonus: f64) {
        let now = self.bump_tick();
        if let Some(existing) = self.entities.get_mut(&entity) {
            *existing = (*existing + 0.15).min(2.2);
            self.entity_ticks.insert(entity, now);
            return;
        }

        if self.entities.len() >= MAX_LIVE_ENTITIES {
            if let Some(oldest_key) = self
                .entity_ticks
                .iter()
                .min_by_key(|(_, &t)| t)
                .map(|(k, _)| k.clone())
            {
                self.entities.remove(&oldest_key);
                self.entity_ticks.remove(&oldest_key);
            }
        }

        self.entities.insert(entity.clone(), base_bonus);
        self.entity_ticks.insert(entity, now);
    }

    fn clear(&mut self) {
        self.entities.clear();
        self.entity_ticks.clear();
        self.snapshot = None;
    }

    fn len(&self) -> usize {
        self.entities.len()
    }

    fn is_empty(&self) -> bool {
        self.entities.is_empty()
    }

    fn entities(&self) -> &HashMap<String, f64> {
        &self.entities
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn snapshot_arc(&self) -> Option<Arc<HashMap<String, f64>>> {
        self.snapshot.as_ref().map(Arc::clone)
    }
}

struct SessionSlot {
    session: Session,
    last_used_tick: u64,
}

/// Bounded LRU pool managing multiple host-window `Session`s and ephemeral live-context entities.
pub struct SessionPool {
    next_session_id: u64,
    tick: u64,
    sessions: HashMap<u64, SessionSlot>,
    live_context: LiveContextBuffer,
}

impl Default for SessionPool {
    fn default() -> Self {
        Self::new()
    }
}

impl SessionPool {
    pub fn new() -> Self {
        Self {
            next_session_id: 1,
            tick: 0,
            sessions: HashMap::new(),
            live_context: LiveContextBuffer::new(),
        }
    }

    fn bump_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    /// Create a new `Session`, evicting the least-recently-used session if
    /// `MAX_ACTIVE_SESSIONS` has been reached.
    pub fn create_session(&mut self, config: DecodeConfig) -> u64 {
        if self.sessions.len() >= MAX_ACTIVE_SESSIONS {
            if let Some((&lru_id, _)) = self
                .sessions
                .iter()
                .min_by_key(|(_, slot)| slot.last_used_tick)
            {
                self.sessions.remove(&lru_id);
            }
        }

        let id = self.next_session_id;
        self.next_session_id = self.next_session_id.wrapping_add(1).max(1);
        let now = self.bump_tick();
        self.sessions.insert(
            id,
            SessionSlot {
                session: Session::new(config),
                last_used_tick: now,
            },
        );
        id
    }

    /// Destroy a session by ID. Returns `true` if the session existed.
    pub fn destroy_session(&mut self, session_id: u64) -> bool {
        self.sessions.remove(&session_id).is_some()
    }

    /// Number of currently active sessions in the pool.
    pub fn active_session_count(&self) -> usize {
        self.sessions.len()
    }

    /// Borrow a session immutably by ID.
    pub fn get_session(&self, session_id: u64) -> Option<&Session> {
        self.sessions.get(&session_id).map(|slot| &slot.session)
    }

    /// Borrow a session mutably by ID (updates LRU recency).
    pub fn get_session_mut(&mut self, session_id: u64) -> Option<&mut Session> {
        let now = self.bump_tick();
        self.sessions.get_mut(&session_id).map(|slot| {
            slot.last_used_tick = now;
            &mut slot.session
        })
    }

    /// Synchronize surrounding left context for a session without altering its uncommitted preedit.
    pub fn sync_context(&mut self, session_id: u64, surrounding_left: &str) -> bool {
        let now = self.bump_tick();
        if let Some(slot) = self.sessions.get_mut(&session_id) {
            slot.last_used_tick = now;
            slot.session.sync_context(surrounding_left);
            true
        } else {
            false
        }
    }

    /// Dispatch a keystroke action to the target session with optional secure-input passthrough
    /// and ephemeral live-context entity boosting.
    pub fn process_key(
        &mut self,
        engine: &Engine,
        session_id: u64,
        action: KeyAction,
        secure_input: bool,
    ) -> Option<SessionSnapshot> {
        let now = self.bump_tick();
        let slot = self.sessions.get_mut(&session_id)?;
        slot.last_used_tick = now;
        let live_ref = if secure_input || self.live_context.is_empty() {
            None
        } else {
            Some(self.live_context.entities())
        };
        Some(
            slot.session
                .process_key_with_live_context(engine, action, secure_input, live_ref),
        )
    }

    /// Extract 2..=6-char CJK runs and 3..=24-char ASCII identifier/English tokens from `text`
    /// into the bounded ephemeral live-context boost map (max `MAX_LIVE_ENTITIES` = 256 entries).
    /// Returns the number of entity sightings ingested from `text`.
    pub fn ingest_live_context_text(&mut self, text: &str) -> usize {
        self.live_context.ingest_text(text)
    }

    /// Clear all ephemeral live-context entities.
    pub fn clear_live_context(&mut self) {
        self.live_context.clear();
    }

    /// Current number of ephemeral live-context entities stored in the pool.
    pub fn live_entity_count(&self) -> usize {
        self.live_context.len()
    }

    /// Borrow current ephemeral live-context entities if non-empty.
    pub fn live_entities(&self) -> Option<&HashMap<String, f64>> {
        if self.live_context.is_empty() {
            None
        } else {
            Some(self.live_context.entities())
        }
    }
}

/// Callback invoked on the background worker thread after a Stage-2 neural refinement snapshot
/// has been published to `refined_ready` for `(session_id, revision)` (with zero locks held).
#[cfg(not(target_arch = "wasm32"))]
pub type RefinedCallback = Arc<dyn Fn(u64, u64) + Send + Sync + 'static>;

#[cfg(not(target_arch = "wasm32"))]
mod async_host {
    use super::*;

    struct SessionEntry {
        session: Mutex<Session>,
        gen_seq: Arc<AtomicU64>,
        last_polled_gen: AtomicU64,
        last_used_tick: AtomicU64,
    }

struct SessionDirectory {
    next_session_id: u64,
    tick: u64,
    entries: HashMap<u64, Arc<SessionEntry>>,
}

impl SessionDirectory {
    fn new() -> Self {
        Self {
            next_session_id: 1,
            tick: 0,
            entries: HashMap::new(),
        }
    }

    fn bump_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    fn create(&mut self, config: DecodeConfig) -> (u64, Option<(u64, Arc<SessionEntry>)>) {
        let mut evicted = None;
        if self.entries.len() >= MAX_ACTIVE_SESSIONS {
            if let Some(lru_id) = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_used_tick.load(Ordering::Relaxed))
                .map(|(&id, _)| id)
            {
                if let Some(entry) = self.entries.remove(&lru_id) {
                    evicted = Some((lru_id, entry));
                }
            }
        }

        let id = self.next_session_id;
        self.next_session_id = self.next_session_id.wrapping_add(1).max(1);
        let now = self.bump_tick();
        self.entries.insert(
            id,
            Arc::new(SessionEntry {
                session: Mutex::new(Session::new(config)),
                gen_seq: Arc::new(AtomicU64::new(0)),
                last_polled_gen: AtomicU64::new(0),
                last_used_tick: AtomicU64::new(now),
            }),
        );
        (id, evicted)
    }

    fn remove(&mut self, session_id: u64) -> Option<Arc<SessionEntry>> {
        self.entries.remove(&session_id)
    }

    fn len(&self) -> usize {
        self.entries.len()
    }

    fn get_and_touch(&mut self, session_id: u64) -> Option<Arc<SessionEntry>> {
        let now = self.bump_tick();
        let entry = self.entries.get(&session_id)?;
        entry.last_used_tick.store(now, Ordering::Relaxed);
        Some(Arc::clone(entry))
    }

    fn get(&self, session_id: u64) -> Option<Arc<SessionEntry>> {
        self.entries.get(&session_id).map(Arc::clone)
    }

    fn contains_same_entry(&self, session_id: u64, target: &Arc<SessionEntry>) -> bool {
        self.entries
            .get(&session_id)
            .is_some_and(|existing| Arc::ptr_eq(existing, target))
    }

    fn all_gen_seqs(&self) -> Vec<Arc<AtomicU64>> {
        self.entries
            .values()
            .map(|entry| Arc::clone(&entry.gen_seq))
            .collect()
    }

    fn all_entries(&self) -> Vec<(u64, Arc<SessionEntry>)> {
        self.entries
            .iter()
            .map(|(&id, entry)| (id, Arc::clone(entry)))
            .collect()
    }
}

struct WorkerQueue {
    shutdown: bool,
    /// Latest-wins pending `(session_id -> expected_gen)` map (bounded by `MAX_ACTIVE_SESSIONS`).
    pending: HashMap<u64, u64>,
}

struct AsyncWorkerShared {
    engine: RwLock<Arc<Engine>>,
    default_config: RwLock<DecodeConfig>,
    data_dir: Option<PathBuf>,
    user_dir: Option<PathBuf>,
    sessions: Mutex<SessionDirectory>,
    live_context: Mutex<LiveContextBuffer>,
    /// Completed background Stage-2 snapshots keyed by `session_id`, tagged with `expected_gen`.
    refined_ready: Mutex<HashMap<u64, (u64, SessionSnapshot)>>,
    /// Optional push notification callback `(session_id, revision)` invoked outside all locks.
    on_refined: RwLock<Option<RefinedCallback>>,
    queue: (Mutex<WorkerQueue>, Condvar),
}

/// Deep-module multi-session host with per-session lock-free `NeuralCancelToken` preemption and
/// a single bounded background worker thread for two-phase asynchronous Stage-2 neural reranking.
///
/// Lock hierarchy invariant: all metadata locks (`engine`, `default_config`, `sessions`,
/// `live_context`, `refined_ready`, `on_refined`, `queue`) are leaf locks and are NEVER nested
/// with each other or held while decoding inside `entry.session`, making deadlocks structurally
/// impossible and ensuring cross-session isolation.
pub struct AsyncEngineHost {
    shared: Arc<AsyncWorkerShared>,
    worker: Option<JoinHandle<()>>,
}

impl AsyncEngineHost {
    /// Create a new `AsyncEngineHost` sharing `engine` and spawn its single background worker thread.
    pub fn new(engine: Arc<Engine>) -> Self {
        Self::new_with_metadata(engine, DecodeConfig::default(), None, None)
    }

    /// Load `Engine` from `data_dir` with writable per-user data/config/models in `user_dir`,
    /// restoring persisted `<user_dir>/config.json` (if present) as the global default config.
    pub fn from_dirs(data_dir: PathBuf, user_dir: Option<PathBuf>) -> Result<Self, String> {
        let engine = Engine::load_from_dir_with_user_dir(&data_dir, user_dir.as_deref())?;
        let default_config = user_dir
            .as_deref()
            .map(load_persisted_config)
            .unwrap_or_default();
        Ok(Self::new_with_metadata(
            Arc::new(engine),
            default_config,
            Some(data_dir),
            user_dir,
        ))
    }

    fn new_with_metadata(
        engine: Arc<Engine>,
        default_config: DecodeConfig,
        data_dir: Option<PathBuf>,
        user_dir: Option<PathBuf>,
    ) -> Self {
        if !default_config.enabled_packs.is_empty() {
            engine.set_enabled_packs(&default_config.enabled_packs);
        }
        let shared = Arc::new(AsyncWorkerShared {
            engine: RwLock::new(engine),
            default_config: RwLock::new(default_config),
            data_dir,
            user_dir,
            sessions: Mutex::new(SessionDirectory::new()),
            live_context: Mutex::new(LiveContextBuffer::new()),
            refined_ready: Mutex::new(HashMap::new()),
            on_refined: RwLock::new(None),
            queue: (
                Mutex::new(WorkerQueue {
                    shutdown: false,
                    pending: HashMap::new(),
                }),
                Condvar::new(),
            ),
        });

        let worker_shared = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("tiger-neural-worker".to_string())
            .spawn(move || worker_loop(worker_shared))
            .ok();

        Self { shared, worker }
    }

    /// Clone a handle to the currently active shared `Engine` (leaf read lock, hot-reload safe).
    pub fn engine(&self) -> Arc<Engine> {
        Arc::clone(&read_unpoison(&self.shared.engine))
    }

    /// Read the persisted global default `DecodeConfig`.
    pub fn default_config(&self) -> DecodeConfig {
        read_unpoison(&self.shared.default_config).clone()
    }

    /// Update and persist the global default `DecodeConfig` (to `<user_dir>/config.json` when
    /// configured) and immediately broadcast it to all currently active sessions.
    pub fn update_default_config(&self, config: DecodeConfig) -> Result<DecodeConfig, String> {
        if let Some(udir) = self.shared.user_dir.as_deref() {
            save_persisted_config(udir, &config)?;
        }
        *write_unpoison(&self.shared.default_config) = config.clone();

        let engine = self.engine();
        engine.set_enabled_packs(&config.enabled_packs);
        let entries = lock_unpoison(&self.shared.sessions).all_entries();
        for (session_id, entry) in entries {
            let my_gen = entry.gen_seq.fetch_add(1, Ordering::AcqRel) + 1;
            entry.last_polled_gen.store(my_gen, Ordering::Release);
            self.clear_stale_async_state(session_id, my_gen);
            let mut session = lock_unpoison(&entry.session);
            let _ = session.set_config(&engine, config.clone());
        }
        Ok(config)
    }

    /// Hot-reload dictionaries, 5-gram/neural models (including `<user_dir>/models/`), user store,
    /// and `<user_dir>/config.json` without dropping active sessions or blocking typing during I/O.
    pub fn reload_engine(&self) -> Result<EngineStats, String> {
        self.engine().flush_user_store();
        let Some(data_dir) = self.shared.data_dir.as_deref() else {
            return Err("Cannot reload an in-memory Engine without a configured data_dir".to_string());
        };
        let user_dir = self.shared.user_dir.as_deref();
        let new_engine = Arc::new(Engine::load_from_dir_with_user_dir(data_dir, user_dir)?);
        let new_config = user_dir
            .filter(|udir| udir.join("config.json").is_file())
            .map(load_persisted_config);
        let active_packs = new_config
            .as_ref()
            .map(|c| c.enabled_packs.clone())
            .unwrap_or_else(|| self.default_config().enabled_packs);
        if !active_packs.is_empty() {
            new_engine.set_enabled_packs(&active_packs);
        }
        let new_stats = new_engine.stats();

        *write_unpoison(&self.shared.engine) = Arc::clone(&new_engine);
        if let Some(cfg) = &new_config {
            *write_unpoison(&self.shared.default_config) = cfg.clone();
        }

        let entries = lock_unpoison(&self.shared.sessions).all_entries();
        for (session_id, entry) in entries {
            let my_gen = entry.gen_seq.fetch_add(1, Ordering::AcqRel) + 1;
            entry.last_polled_gen.store(my_gen, Ordering::Release);
            self.clear_stale_async_state(session_id, my_gen);
            let mut session = lock_unpoison(&entry.session);
            if let Some(cfg) = &new_config {
                let _ = session.set_config(&new_engine, cfg.clone());
            } else {
                session.invalidate_decode_cache();
            }
        }
        Ok(new_stats)
    }

    /// Return structured cross-platform runtime status for Settings UIs (Windows/Linux/macOS/Android).
    pub fn runtime_status(&self) -> RuntimeStatus {
        let engine = self.engine();
        let data_dir = self
            .shared
            .data_dir
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned());
        let user_dir = self
            .shared
            .user_dir
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned());
        let models_dir = self
            .shared
            .user_dir
            .as_ref()
            .map(|p| p.join("models").to_string_lossy().into_owned())
            .or_else(|| data_dir.clone());
        RuntimeStatus {
            stats: engine.stats(),
            default_config: self.default_config(),
            active_sessions: self.active_session_count(),
            live_entities: self.live_entity_count(),
            data_dir,
            user_dir,
            models_dir,
        }
    }

    /// Create a new LRU-managed session using the current global `default_config()`.
    pub fn create_session_default(&self) -> u64 {
        self.create_session(self.default_config())
    }

    /// Create a new LRU-managed session, preempting any evicted session.
    pub fn create_session(&self, config: DecodeConfig) -> u64 {
        let (id, evicted) = lock_unpoison(&self.shared.sessions).create(config);
        if let Some((evicted_id, evicted_entry)) = evicted {
            evicted_entry.gen_seq.fetch_add(1, Ordering::AcqRel);
            self.purge_session_async_state(evicted_id);
        }
        id
    }

    /// Destroy a session by ID, preempting any in-flight neural work on that session.
    pub fn destroy_session(&self, session_id: u64) -> bool {
        let removed = lock_unpoison(&self.shared.sessions).remove(session_id);
        if let Some(entry) = removed {
            entry.gen_seq.fetch_add(1, Ordering::AcqRel);
            self.purge_session_async_state(session_id);
            true
        } else {
            false
        }
    }

    /// Number of currently active sessions in this host.
    pub fn active_session_count(&self) -> usize {
        lock_unpoison(&self.shared.sessions).len()
    }

    /// Check whether `session_id` currently exists.
    pub fn has_session(&self, session_id: u64) -> bool {
        lock_unpoison(&self.shared.sessions)
            .get(session_id)
            .is_some()
    }

    /// Synchronize surrounding left context for a session without altering its uncommitted preedit.
    pub fn sync_context(&self, session_id: u64, surrounding_left: &str) -> bool {
        let Some(entry) = lock_unpoison(&self.shared.sessions).get_and_touch(session_id) else {
            return false;
        };
        let my_gen = entry.gen_seq.fetch_add(1, Ordering::AcqRel) + 1;
        entry.last_polled_gen.store(my_gen, Ordering::Release);
        self.clear_stale_async_state(session_id, my_gen);
        let mut session = lock_unpoison(&entry.session);
        session.sync_context(surrounding_left);
        true
    }

    /// Extract ephemeral live-context entities from `text` into the bounded shared boost map.
    pub fn ingest_live_context_text(&self, text: &str) -> usize {
        lock_unpoison(&self.shared.live_context).ingest_text(text)
    }

    /// Clear all ephemeral live-context entities.
    pub fn clear_live_context(&self) {
        lock_unpoison(&self.shared.live_context).clear();
    }

    /// Current number of ephemeral live-context entities stored in this host.
    pub fn live_entity_count(&self) -> usize {
        lock_unpoison(&self.shared.live_context).len()
    }

    /// Read the active `DecodeConfig` for `session_id`.
    pub fn get_config(&self, session_id: u64) -> Option<DecodeConfig> {
        let entry = lock_unpoison(&self.shared.sessions).get(session_id)?;
        let session = lock_unpoison(&entry.session);
        Some(session.config().clone())
    }

    /// Update `DecodeConfig` for `session_id` (preempting any stale refinement) and return a snapshot.
    pub fn set_config(&self, session_id: u64, config: DecodeConfig) -> Option<SessionSnapshot> {
        let entry = lock_unpoison(&self.shared.sessions).get_and_touch(session_id)?;
        let my_gen = entry.gen_seq.fetch_add(1, Ordering::AcqRel) + 1;
        entry.last_polled_gen.store(my_gen, Ordering::Release);
        self.clear_stale_async_state(session_id, my_gen);
        let engine = self.engine();
        let mut session = lock_unpoison(&entry.session);
        Some(session.set_config(&engine, config))
    }

    /// Reset a session's preedit buffer (and optionally committed history), returning a snapshot.
    pub fn reset_session(&self, session_id: u64, clear_history: bool) -> Option<SessionSnapshot> {
        let entry = lock_unpoison(&self.shared.sessions).get_and_touch(session_id)?;
        let my_gen = entry.gen_seq.fetch_add(1, Ordering::AcqRel) + 1;
        entry.last_polled_gen.store(my_gen, Ordering::Release);
        self.clear_stale_async_state(session_id, my_gen);
        let engine = self.engine();
        let mut session = lock_unpoison(&entry.session);
        Some(session.reset(clear_history, &engine))
    }

    /// Take a read-only snapshot of `session_id`.
    pub fn snapshot(&self, session_id: u64) -> Option<SessionSnapshot> {
        let entry = lock_unpoison(&self.shared.sessions).get(session_id)?;
        let engine = self.engine();
        let session = lock_unpoison(&entry.session);
        Some(session.snapshot(&engine))
    }

    /// Process a keystroke synchronously with full Stage-1 + Stage-2 decoding and cross-keystroke
    /// `NeuralCancelToken` preemption (instantly cancelling any in-flight decode on `session_id`).
    pub fn process_key(
        &self,
        session_id: u64,
        action: KeyAction,
        secure_input: bool,
    ) -> Option<SessionSnapshot> {
        let entry = lock_unpoison(&self.shared.sessions).get_and_touch(session_id)?;
        let engine = self.engine();
        if secure_input {
            let mut session = lock_unpoison(&entry.session);
            return Some(session.process_key_with_options(
                &engine,
                action,
                true,
                None,
                None,
                false,
            ));
        }

        let prev_gen = entry.gen_seq.fetch_add(1, Ordering::AcqRel);
        let my_gen = prev_gen + 1;
        let client_saw_stage1_only = entry.last_polled_gen.load(Ordering::Acquire) < prev_gen;
        self.clear_stale_async_state(session_id, my_gen);
        let live_arc = lock_unpoison(&self.shared.live_context).snapshot_arc();
        let cancel_token = Some(NeuralCancelToken::new(&entry.gen_seq, my_gen));
        let mut session = lock_unpoison(&entry.session);
        let snap = session.process_key_with_displayed_stage1_options(
            &engine,
            action,
            false,
            live_arc.as_deref(),
            cancel_token,
            false,
            client_saw_stage1_only,
        );
        entry.last_polled_gen.store(my_gen, Ordering::Release);
        Some(snap)
    }

    /// Two-phase fast keystroke dispatch:
    /// - Atomically preempts any in-flight background or foreground neural decode on `session_id`.
    /// - On non-committing preedit edits when a neural model is mounted, skips Stage-2 in `0 ns`,
    ///   returns Stage-1 candidates immediately (`neural_pending == true`), and schedules a
    ///   latest-wins background Stage-2 refinement job for `(session_id, my_gen)`.
    /// - On commit actions (`Space`, candidate selection, punctuation commit), always runs full
    ///   Stage-2 synchronously so committed text preserves full neural accuracy (`neural_pending == false`),
    ///   with WYSIWYG surface pinning on `SelectCandidate` when `last_polled_gen < prev_gen`.
    pub fn process_key_fast(
        &self,
        session_id: u64,
        action: KeyAction,
        secure_input: bool,
    ) -> Option<SessionSnapshot> {
        let entry = lock_unpoison(&self.shared.sessions).get_and_touch(session_id)?;
        let engine = self.engine();
        if secure_input {
            let mut session = lock_unpoison(&entry.session);
            return Some(session.process_key_with_options(
                &engine,
                action,
                true,
                None,
                None,
                false,
            ));
        }

        let prev_gen = entry.gen_seq.fetch_add(1, Ordering::AcqRel);
        let my_gen = prev_gen + 1;
        let client_saw_stage1_only = entry.last_polled_gen.load(Ordering::Acquire) < prev_gen;
        self.clear_stale_async_state(session_id, my_gen);
        let live_arc = lock_unpoison(&self.shared.live_context).snapshot_arc();
        let cancel_token = Some(NeuralCancelToken::new(&entry.gen_seq, my_gen));
        let snapshot = {
            let mut session = lock_unpoison(&entry.session);
            session.process_key_with_displayed_stage1_options(
                &engine,
                action,
                false,
                live_arc.as_deref(),
                cancel_token,
                true,
                client_saw_stage1_only,
            )
        };

        if snapshot.neural_pending {
            if entry.gen_seq.load(Ordering::Acquire) == my_gen {
                let (lock, cvar) = &self.shared.queue;
                let mut q = lock_unpoison(lock);
                if !q.shutdown
                    && entry.gen_seq.load(Ordering::Acquire) == my_gen
                    && q.pending.get(&session_id).copied().unwrap_or(0) < my_gen
                {
                    q.pending.insert(session_id, my_gen);
                    cvar.notify_one();
                }
            }
        } else {
            entry.last_polled_gen.store(my_gen, Ordering::Release);
        }

        Some(snapshot)
    }

    /// Register or clear an optional push notification callback invoked on the background worker
    /// thread (with zero locks held) whenever a Stage-2 neural refinement finishes for
    /// `(session_id, revision)`.
    pub fn set_refined_callback(&self, callback: Option<RefinedCallback>) {
        *write_unpoison(&self.shared.on_refined) = callback;
    }

    /// Non-blocking (`< 1 µs`) poll for a completed background Stage-2 refinement on `session_id`.
    ///
    /// Returns `Some(snapshot)` (consuming the ready entry) when the background worker has finished
    /// Stage-2 for the current session generation and `snapshot.revision >= after_revision`
    /// (`after_revision == 0` accepts any ready snapshot for the current generation).
    pub fn poll_refined(&self, session_id: u64, after_revision: u64) -> Option<SessionSnapshot> {
        let entry = lock_unpoison(&self.shared.sessions).get(session_id)?;
        let cur_gen = entry.gen_seq.load(Ordering::Acquire);
        let out = {
            let mut ready = lock_unpoison(&self.shared.refined_ready);
            let (snap_gen, snap_rev) = match ready.get(&session_id) {
                Some((g, s)) => (*g, s.revision),
                None => return None,
            };
            if snap_gen != cur_gen {
                ready.remove(&session_id);
                return None;
            }
            if after_revision == 0 || snap_rev >= after_revision {
                ready.remove(&session_id)
            } else {
                None
            }
        };
        if let Some((snap_gen, snap)) = out {
            entry.last_polled_gen.store(snap_gen, Ordering::Release);
            Some(snap)
        } else {
            None
        }
    }

    fn purge_session_async_state(&self, session_id: u64) {
        lock_unpoison(&self.shared.refined_ready).remove(&session_id);
        lock_unpoison(&self.shared.queue.0)
            .pending
            .remove(&session_id);
    }

    fn clear_stale_async_state(&self, session_id: u64, min_gen: u64) {
        {
            let mut ready = lock_unpoison(&self.shared.refined_ready);
            if ready
                .get(&session_id)
                .is_some_and(|(g, _)| *g < min_gen)
            {
                ready.remove(&session_id);
            }
        }
        {
            let mut q = lock_unpoison(&self.shared.queue.0);
            if q.pending.get(&session_id).is_some_and(|&g| g < min_gen) {
                q.pending.remove(&session_id);
            }
        }
    }
}

impl Drop for AsyncEngineHost {
    fn drop(&mut self) {
        // Clear any external push callback first so teardown never invokes foreign FFI/JNI hooks.
        *write_unpoison(&self.shared.on_refined) = None;

        // Preempt every active session so any in-flight Stage-2 neural pass aborts promptly.
        let gen_seqs = lock_unpoison(&self.shared.sessions).all_gen_seqs();
        for g in gen_seqs {
            g.fetch_add(1, Ordering::AcqRel);
        }

        {
            let (lock, cvar) = &self.shared.queue;
            let mut q = lock_unpoison(lock);
            q.shutdown = true;
            q.pending.clear();
            cvar.notify_all();
        }

        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

fn worker_loop(shared: Arc<AsyncWorkerShared>) {
    loop {
        let (session_id, expected_gen) = {
            let (lock, cvar) = &shared.queue;
            let mut q = lock_unpoison(lock);
            while !q.shutdown && q.pending.is_empty() {
                q = match cvar.wait(q) {
                    Ok(guard) => guard,
                    Err(poisoned) => poisoned.into_inner(),
                };
            }
            if q.shutdown {
                return;
            }
            let Some((&sid, &gen_val)) = q.pending.iter().next() else {
                continue;
            };
            q.pending.remove(&sid);
            (sid, gen_val)
        };

        let Some(entry) = lock_unpoison(&shared.sessions).get(session_id) else {
            continue;
        };

        if entry.gen_seq.load(Ordering::Acquire) != expected_gen {
            continue;
        }

        let engine = Arc::clone(&read_unpoison(&shared.engine));
        let live_arc = lock_unpoison(&shared.live_context).snapshot_arc();
        let cancel_token = NeuralCancelToken::new(&entry.gen_seq, expected_gen);
        let refined = {
            let mut session = lock_unpoison(&entry.session);
            if cancel_token.is_cancelled() {
                None
            } else {
                session.refine_pending_neural(
                    &engine,
                    live_arc.as_deref(),
                    Some(cancel_token),
                )
            }
        };

        if let Some(snapshot) = refined {
            if entry.gen_seq.load(Ordering::Acquire) != expected_gen {
                continue;
            }
            let still_alive =
                lock_unpoison(&shared.sessions).contains_same_entry(session_id, &entry);
            if !still_alive {
                continue;
            }
            let rev = snapshot.revision;
            let mut published = false;
            {
                let mut ready = lock_unpoison(&shared.refined_ready);
                if entry.gen_seq.load(Ordering::Acquire) == expected_gen {
                    ready.insert(session_id, (expected_gen, snapshot));
                    published = true;
                }
            }
            if published {
                let cb = read_unpoison(&shared.on_refined).clone();
                if let Some(notify) = cb {
                    notify(session_id, rev);
                }
            }
        }
    }
}
}

#[cfg(not(target_arch = "wasm32"))]
pub use async_host::AsyncEngineHost;

#[inline]
fn is_ascii_ident_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    use crate::neural::test_helpers::{build_synthetic_tgrnn01, SyntheticConfig};
    use crate::neural::TinyTransformerLm;

    const ASYNC_TEST_YAML: &str = "\
...\n\
人\t2289348\tjr\n\
仅\t92355\tjr\n\
写\t109315\twf\n\
个\t1485568\tjg\n\
";

    const ASYNC_TEST_EN: &str = "rust\trust\t-7.6\t1\n";

    const ASYNC_TEST_LM: &str = "\
U\t人\t-4.7\n\
U\t仅\t-6.0\n\
U\t写\t-7.3\n\
U\t个\t-5.1\n\
B\t写人\t-2.0\n\
B\t写仅\t-2.4\n\
";

    fn neural_flip_engine() -> Arc<Engine> {
        let mut engine = Engine::from_parts(ASYNC_TEST_YAML, ASYNC_TEST_EN, ASYNC_TEST_LM)
            .expect("test engine");
        let nn_cfg = SyntheticConfig {
            alpha_3g: 1.0,
            eos_w_3g: 0.0,
            gate_tau_3g: 20.0,
            ..SyntheticConfig::default()
        };
        // Vocab: 0..6 specials, 6='写', 7='人', 8='仅'. Strongly prefer '仅' over '人'.
        let bytes =
            build_synthetic_tgrnn01(&nn_cfg, &['写', '人', '仅'], &[(6, 0.0), (7, 0.0), (8, 8.0)], true);
        engine.set_neural(TinyTransformerLm::from_bytes(bytes).expect("synthetic nn"));
        Arc::new(engine)
    }

    fn wait_for_refined(
        host: &AsyncEngineHost,
        session_id: u64,
        after_revision: u64,
    ) -> SessionSnapshot {
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            if let Some(snap) = host.poll_refined(session_id, after_revision) {
                return snap;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for poll_refined(session={session_id}, after_rev={after_revision})"
            );
            thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn test_async_engine_host_burst_preemption_and_poll_refined() {
        let host = AsyncEngineHost::new(neural_flip_engine());
        let mut cfg = DecodeConfig::default();
        cfg.enable_user_learning = false;
        let sid = host.create_session(cfg);

        // Rapid burst of fast preedit edits (`wfjr`): every step returns Stage-1 immediately
        // with `neural_pending == true`, preempting stale intermediate background jobs.
        let mut prev_rev = 0u64;
        let mut last_fast = None;
        for ch in ['w', 'f', 'j', 'r'] {
            let snap = host
                .process_key_fast(sid, KeyAction::Char { ch }, false)
                .expect("session must exist");
            assert!(snap.revision > prev_rev);
            assert!(snap.neural_pending);
            assert!(snap.committed.is_none());
            prev_rev = snap.revision;
            last_fast = Some(snap);
        }
        let fast = last_fast.unwrap();
        assert_eq!(fast.raw_display, "wfjr");
        assert_eq!(fast.candidates[0].text, "写人");

        // Poll delivers the exact Stage-2-reranked snapshot for the latest revision (`写仅`).
        let refined = wait_for_refined(&host, sid, fast.revision);
        assert_eq!(refined.revision, fast.revision);
        assert!(!refined.neural_pending);
        assert!(refined.committed.is_none());
        assert_eq!(refined.raw_display, "wfjr");
        assert_eq!(refined.candidates[0].text, "写仅");

        // Consumed once: immediate subsequent poll returns None.
        assert!(host.poll_refined(sid, 0).is_none());

        // Second burst after reset verifies `after_revision == 0` returns latest refined snapshot.
        let _ = host.reset_session(sid, true).unwrap();
        let _ = host
            .process_key_fast(sid, KeyAction::Char { ch: 'j' }, false)
            .unwrap();
        let fast_jr = host
            .process_key_fast(sid, KeyAction::Char { ch: 'r' }, false)
            .unwrap();
        assert!(fast_jr.neural_pending);
        assert_eq!(fast_jr.candidates[0].text, "人");

        let refined_jr = wait_for_refined(&host, sid, 0);
        assert_eq!(refined_jr.revision, fast_jr.revision);
        assert!(!refined_jr.neural_pending);
        assert_eq!(refined_jr.candidates[0].text, "仅");
    }

    #[test]
    fn test_async_engine_host_space_commit_immediately_after_fast_preedit() {
        let host = AsyncEngineHost::new(neural_flip_engine());
        let mut cfg = DecodeConfig::default();
        cfg.enable_user_learning = false;
        let sid = host.create_session(cfg);

        // Rapid fast typing (`jr`) -> Stage-1 shows "人" (`neural_pending == true`).
        let _ = host
            .process_key_fast(sid, KeyAction::Char { ch: 'j' }, false)
            .unwrap();
        let fast = host
            .process_key_fast(sid, KeyAction::Char { ch: 'r' }, false)
            .unwrap();
        assert!(fast.neural_pending);
        assert_eq!(fast.candidates[0].text, "人");

        // Immediately press Space BEFORE waiting for background refinement:
        // must commit Stage-2-reranked top-1 ("仅") with `neural_pending == false`!
        let committed = host
            .process_key_fast(sid, KeyAction::Space, false)
            .unwrap();
        assert!(!committed.neural_pending);
        assert_eq!(committed.committed.as_deref(), Some("仅"));
        assert_eq!(committed.committed_history, "仅");

        // Pre-commit background job must have been preempted and never leak into `poll_refined`.
        thread::sleep(Duration::from_millis(15));
        assert!(host.poll_refined(sid, 0).is_none());
    }

    #[test]
    fn test_async_engine_host_clean_drop_with_pending_work() {
        let engine = neural_flip_engine();
        let start = Instant::now();
        for _ in 0..5 {
            let host = AsyncEngineHost::new(Arc::clone(&engine));
            let mut cfg = DecodeConfig::default();
            cfg.enable_user_learning = false;
            for _ in 0..4 {
                let sid = host.create_session(cfg.clone());
                for ch in ['w', 'f', 'j', 'r'] {
                    let _ = host.process_key_fast(sid, KeyAction::Char { ch }, false);
                }
            }
            drop(host);
        }
        assert!(
            start.elapsed() < Duration::from_secs(3),
            "dropping AsyncEngineHost must join worker thread promptly without deadlock"
        );
    }

    #[test]
    fn test_async_engine_host_config_persistence_broadcast_and_reload() {
        let pid = std::process::id();
        let tmp_root = std::env::temp_dir().join(format!("tiger-host-reload-test-{pid}"));
        let tmp_data = tmp_root.join("data");
        let tmp_user = tmp_root.join("user");
        let _ = std::fs::remove_dir_all(&tmp_root);
        std::fs::create_dir_all(&tmp_data).expect("create tmp_data");
        std::fs::write(tmp_data.join("tigress.dict.yaml"), "...\n我\t2302420\tt\ttu\n")
            .expect("write dict");
        std::fs::write(tmp_data.join("en_lexicon.tsv"), "rust\tRust\t-7.6\t1\n").expect("write en");
        std::fs::write(tmp_data.join("zh_lm.tsv"), "U\t我\t-4.7\n").expect("write lm");

        {
            let host =
                AsyncEngineHost::from_dirs(tmp_data.clone(), Some(tmp_user.clone())).expect("load");
            let sid = host.create_session_default();
            assert!(!host.get_config(sid).unwrap().enable_1jian_stem2);

            let mut updated = host.default_config();
            updated.enable_1jian_stem2 = true;
            updated.page_size = 5;
            host.update_default_config(updated).expect("persist config");

            // Active session received the broadcast immediately
            let sess_cfg = host.get_config(sid).unwrap();
            assert!(sess_cfg.enable_1jian_stem2);
            assert_eq!(sess_cfg.page_size, 5);
            assert!(tmp_user.join("config.json").is_file());

            // Hot reload succeeds and preserves config
            let stats = host.reload_engine().expect("reload engine");
            assert!(stats.tiger_char_count >= 1);
            assert!(host.get_config(sid).unwrap().enable_1jian_stem2);
        }

        // Fresh host restores persisted config.json automatically
        let host2 =
            AsyncEngineHost::from_dirs(tmp_data, Some(tmp_user)).expect("reload fresh host");
        assert!(host2.default_config().enable_1jian_stem2);
        assert_eq!(host2.default_config().page_size, 5);
        let sid2 = host2.create_session_default();
        assert_eq!(host2.get_config(sid2).unwrap().page_size, 5);

        let _ = std::fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn test_async_engine_host_refined_push_callback() {
        let host = Arc::new(AsyncEngineHost::new(neural_flip_engine()));
        let (tx, rx) = std::sync::mpsc::channel::<(u64, u64, String)>();
        let host_for_cb = Arc::clone(&host);
        host.set_refined_callback(Some(Arc::new(move |sid, rev| {
            // Polling directly inside the callback must not deadlock (`on_refined` & `refined_ready` are unlocked).
            if let Some(snap) = host_for_cb.poll_refined(sid, rev) {
                let _ = tx.send((sid, rev, snap.candidates[0].text.clone()));
            }
        })));

        let mut cfg = DecodeConfig::default();
        cfg.enable_user_learning = false;
        let sid = host.create_session(cfg);

        let mut last_rev = 0;
        for ch in ['w', 'f', 'j', 'r'] {
            let snap = host
                .process_key_fast(sid, KeyAction::Char { ch }, false)
                .expect("fast key");
            last_rev = snap.revision;
        }

        let deadline = Instant::now() + Duration::from_secs(3);
        let (cb_sid, cb_rev, top1) = loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            let (s, r, text) = rx
                .recv_timeout(remaining)
                .expect("push callback should fire for final revision when Stage-2 finishes");
            if r >= last_rev {
                break (s, r, text);
            }
        };
        assert_eq!(cb_sid, sid);
        assert_eq!(cb_rev, last_rev);
        assert_eq!(top1, "写仅");
    }

    #[test]
    fn test_async_engine_host_select_candidate_wysiwyg_pinning_and_zero_spurious_habit() {
        let host = AsyncEngineHost::new(neural_flip_engine());
        let mut cfg = DecodeConfig::default();
        cfg.enable_user_learning = true;
        let sid = host.create_session(cfg);

        // 1. Rapid fast preedit `wfjr`: Stage-1 shows [#1: "写人", #2: "写仅"], while Stage-2 flips
        // to [#1: "写仅", #2: "写人"]. Without calling `poll_refined` (`last_polled_gen < prev_gen`),
        // clicking `SelectCandidate { index: 2 }` MUST commit "写仅" (WYSIWYG!) AND write ZERO
        // spurious override habits because Stage-2 already ranked "写仅" at #1!
        for ch in ['w', 'f', 'j', 'r'] {
            let _ = host
                .process_key_fast(sid, KeyAction::Char { ch }, false)
                .unwrap();
        }
        let committed_s1_2 = host
            .process_key_fast(sid, KeyAction::SelectCandidate { index: 2 }, false)
            .unwrap();
        assert!(!committed_s1_2.neural_pending);
        assert_eq!(
            committed_s1_2.committed.as_deref(),
            Some("写仅"),
            "WYSIWYG pinning must commit Stage-1 #2 ('写仅') when poll_refined was not called"
        );
        assert_eq!(
            host.engine().user_store_summary().habit_count,
            0,
            "clicking Stage-1 #2 when Stage-2 already ranked it #1 must write zero spurious override habits"
        );

        // 2. Even if the background worker already completed into `refined_ready`, as long as the
        // client has NOT called `poll_refined`, `last_polled_gen < prev_gen` still pins Stage-1!
        let _ = host.reset_session(sid, true).unwrap();
        for ch in ['w', 'f', 'j', 'r'] {
            let _ = host
                .process_key_fast(sid, KeyAction::Char { ch }, false)
                .unwrap();
        }
        thread::sleep(Duration::from_millis(25));
        let committed_unpolled = host
            .process_key_fast(sid, KeyAction::SelectCandidate { index: 2 }, false)
            .unwrap();
        assert_eq!(committed_unpolled.committed.as_deref(), Some("写仅"));
        assert_eq!(host.engine().user_store_summary().habit_count, 0);

        // 3. Conversely, clicking Stage-1 #1 ("写人") without `poll_refined` commits "写人" (WYSIWYG!)
        // AND records a contextual override because Stage-2 had "写仅" at #1!
        let _ = host.reset_session(sid, true).unwrap();
        for ch in ['w', 'f', 'j', 'r'] {
            let _ = host
                .process_key_fast(sid, KeyAction::Char { ch }, false)
                .unwrap();
        }
        let committed_s1_1 = host
            .process_key_fast(sid, KeyAction::SelectCandidate { index: 1 }, false)
            .unwrap();
        assert_eq!(
            committed_s1_1.committed.as_deref(),
            Some("写人"),
            "WYSIWYG pinning must commit Stage-1 #1 ('写人') instead of Stage-2 #1 ('写仅')"
        );
        assert!(
            host.engine().user_store_summary().habit_count > 0,
            "explicitly picking Stage-1 #1 against Stage-2 #1 in context must record contextual habit"
        );

        // 4. When the client DOES call `poll_refined` (receiving [#1: "写仅", #2: "写人"]),
        // `last_polled_gen` advances to `cur_gen` so `SelectCandidate { index: 2 }` selects "写人"!
        host.engine().clear_user_habits(false, false).unwrap();
        let _ = host.reset_session(sid, true).unwrap();
        let mut last_rev = 0u64;
        for ch in ['w', 'f', 'j', 'r'] {
            last_rev = host
                .process_key_fast(sid, KeyAction::Char { ch }, false)
                .unwrap()
                .revision;
        }
        let refined = wait_for_refined(&host, sid, last_rev);
        assert_eq!(refined.candidates[0].text, "写仅");
        assert_eq!(refined.candidates[1].text, "写人");

        let committed_after_poll = host
            .process_key_fast(sid, KeyAction::SelectCandidate { index: 2 }, false)
            .unwrap();
        assert_eq!(committed_after_poll.committed.as_deref(), Some("写人"));
    }

    #[test]
    fn test_p1_4_paging_preserves_stage2_wysiwyg_digit_routing_and_engine_rev() {
        // 1. PageNext / PagePrev in `process_key_fast` must slice cached Stage-2 candidates
        //    with `neural_pending == false` instead of reverting to Stage-1!
        let host = AsyncEngineHost::new(neural_flip_engine());
        let mut cfg = DecodeConfig::default();
        cfg.enable_user_learning = false;
        cfg.page_size = 1;
        let sid = host.create_session(cfg);

        let mut last_rev = 0u64;
        for ch in ['w', 'f', 'j', 'r'] {
            last_rev = host
                .process_key_fast(sid, KeyAction::Char { ch }, false)
                .unwrap()
                .revision;
        }
        let refined = wait_for_refined(&host, sid, last_rev);
        assert_eq!(refined.candidates[0].text, "写仅");
        assert_eq!(refined.page_index, 0);

        let p1 = host
            .process_key_fast(sid, KeyAction::PageNext, false)
            .unwrap();
        assert!(!p1.neural_pending, "PageNext must preserve cached Stage-2 without deferring");
        assert_eq!(p1.page_index, 1);
        assert_eq!(p1.candidates[0].text, "写人");

        let p0 = host
            .process_key_fast(sid, KeyAction::PagePrev, false)
            .unwrap();
        assert!(!p0.neural_pending, "PagePrev must preserve cached Stage-2 without deferring");
        assert_eq!(p0.page_index, 0);
        assert_eq!(p0.candidates[0].text, "写仅");

        // 2. WYSIWYG digit routing: when Stage-1 displays ZH top-1 (`竹诉` on `rust`) and
        //    background Stage-2 flips top-1 to EngAuto (`rust` — NOT allowed in TGRNN01, so test
        //    directly on Session with Stage-1 ZH vs Stage-2 EngAuto/count shift):
        //    Verify pressing `'2'` while `client_saw_stage1_only == true` still selects Stage-1 #2!
        let host2 = AsyncEngineHost::new(neural_flip_engine());
        let mut cfg2 = DecodeConfig::default();
        cfg2.enable_user_learning = false;
        cfg2.page_size = 5;
        let sid2 = host2.create_session(cfg2);
        for ch in ['w', 'f', 'j', 'r'] {
            let _ = host2
                .process_key_fast(sid2, KeyAction::Char { ch }, false)
                .unwrap();
        }
        // Let background worker finish updating Stage-2 WITHOUT calling `poll_refined`!
        thread::sleep(Duration::from_millis(25));
        // Pressing digit `'2'` must route to WYSIWYG Stage-1 #2 ("写仅"), not append `TailIdent('2')`!
        let digit2 = host2
            .process_key_fast(sid2, KeyAction::Char { ch: '2' }, false)
            .unwrap();
        assert_eq!(
            digit2.committed.as_deref(),
            Some("写仅"),
            "digit '2' under client_saw_stage1_only must select Stage-1 #2"
        );
        assert!(digit2.raw_display.is_empty());

        // 3. `engine_revision` bumps on `set_neural` and invalidates warm Session decode cache!
        let mut engine = Engine::from_parts(ASYNC_TEST_YAML, ASYNC_TEST_EN, ASYNC_TEST_LM).unwrap();
        let rev0 = engine.engine_revision();
        let mut sess = Session::new(DecodeConfig {
            enable_user_learning: false,
            ..DecodeConfig::default()
        });
        for ch in ['w', 'f', 'j', 'r'] {
            sess.handle_key(&engine, KeyAction::Char { ch });
        }
        assert_eq!(sess.snapshot(&engine).candidates[0].text, "写人");

        let nn_cfg = SyntheticConfig {
            alpha_3g: 1.0,
            eos_w_3g: 0.0,
            gate_tau_3g: 20.0,
            ..SyntheticConfig::default()
        };
        let bytes =
            build_synthetic_tgrnn01(&nn_cfg, &['写', '人', '仅'], &[(6, 0.0), (7, 0.0), (8, 8.0)], true);
        engine.set_neural(TinyTransformerLm::from_bytes(bytes).expect("synthetic nn"));
        assert!(engine.engine_revision() > rev0);
        // Same warm session (without clearing cache manually) immediately sees Stage-2 ("写仅")!
        let after_mount = sess.handle_key(&engine, KeyAction::PagePrev);
        assert_eq!(
            after_mount.candidates[0].text, "写仅",
            "engine_revision bump must invalidate warm IncrementalDecodeCache immediately"
        );
    }

    #[test]
    fn test_r2_page_next_stage2_cache_hit_over_8_keys_and_reload_preserves_in_memory_config() {
        // 1. Over `> 8` keys (e.g. 12 keys: `wfwfwfwfwfjr` with freeze_horizon_keys=8 so `frozen_prefix`
        //    advances during Stage-2 refinement), `PageNext` / `PagePrev` MUST still hit cached Stage-2!
        let host = AsyncEngineHost::new(neural_flip_engine());
        let mut cfg = DecodeConfig::default();
        cfg.enable_user_learning = false;
        cfg.page_size = 1;
        cfg.freeze_horizon_keys = 8;
        cfg.freeze_min_score_gap = 0.0;
        let sid = host.create_session(cfg);

        let mut last_rev = 0u64;
        for ch in "wfwfwfwfwfjr".chars() {
            let s = host
                .process_key_fast(sid, KeyAction::Char { ch }, false)
                .unwrap();
            last_rev = s.revision;
        }
        let refined = wait_for_refined(&host, sid, last_rev);
        assert!(!refined.neural_pending);
        assert_eq!(refined.candidates[0].text, "写写写写写仅");
        assert!(
            refined.preedit_segments.iter().any(|seg| seg.frozen),
            "expected frozen prefix to advance over 12 keys (horizon=8)"
        );

        let p1 = host
            .process_key_fast(sid, KeyAction::PageNext, false)
            .unwrap();
        assert!(
            !p1.neural_pending,
            "PageNext over > 8 keys with advanced frozen_prefix must hit cached Stage-2"
        );
        assert_eq!(p1.page_index, 1);
        assert_eq!(p1.candidates[0].text, "写写写写写人");

        let p0 = host
            .process_key_fast(sid, KeyAction::PagePrev, false)
            .unwrap();
        assert!(!p0.neural_pending);
        assert_eq!(p0.page_index, 0);
        assert_eq!(p0.candidates[0].text, "写写写写写仅");

        // 2. `reload_engine` preserves in-memory `default_config` when `<user_dir>/config.json`
        //    does not exist on disk yet!
        let root = std::env::temp_dir().join(format!(
            "tiger_r2_reload_cfg_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let data_dir = root.join("data");
        let user_dir = root.join("user");
        std::fs::create_dir_all(&data_dir).unwrap();
        std::fs::create_dir_all(&user_dir).unwrap();
        std::fs::write(data_dir.join("tigress.dict.yaml"), ASYNC_TEST_YAML).unwrap();
        std::fs::write(data_dir.join("en_lexicon.tsv"), ASYNC_TEST_EN).unwrap();
        std::fs::write(data_dir.join("zh_lm.tsv"), ASYNC_TEST_LM).unwrap();

        let host_reload = AsyncEngineHost::from_dirs(data_dir, Some(user_dir.clone())).unwrap();
        let mut custom_cfg = DecodeConfig::default();
        custom_cfg.enable_1jian_stem2 = true;
        custom_cfg.page_size = 7;
        host_reload.update_default_config(custom_cfg).unwrap();
        std::fs::remove_file(user_dir.join("config.json")).unwrap();
        assert!(!user_dir.join("config.json").exists());
        host_reload.reload_engine().expect("reload_engine");
        let after_cfg = host_reload.default_config();
        assert!(after_cfg.enable_1jian_stem2);
        assert_eq!(after_cfg.page_size, 7);

        let _ = std::fs::remove_dir_all(&root);
    }
}
