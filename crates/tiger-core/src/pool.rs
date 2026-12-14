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
use crate::Engine;
#[cfg(not(target_arch = "wasm32"))]
use crate::{load_persisted_config, save_persisted_config};

pub const MAX_ACTIVE_SESSIONS: usize = 32;
pub const MAX_LIVE_ENTITIES: usize = 256;

#[cfg(not(target_arch = "wasm32"))]
fn lock_unpoison<T>(m: &Mutex<T>) -> MutexGuard<'_, T> { m.lock().unwrap_or_else(|p| p.into_inner()) }
#[cfg(not(target_arch = "wasm32"))]
fn read_unpoison<T>(rw: &RwLock<T>) -> RwLockReadGuard<'_, T> { rw.read().unwrap_or_else(|p| p.into_inner()) }
#[cfg(not(target_arch = "wasm32"))]
fn write_unpoison<T>(rw: &RwLock<T>) -> RwLockWriteGuard<'_, T> { rw.write().unwrap_or_else(|p| p.into_inner()) }

struct LruSessionMap<V> {
    next_id: u64,
    tick: u64,
    entries: HashMap<u64, (V, u64)>,
}

impl<V> LruSessionMap<V> {
    fn new() -> Self { Self { next_id: 1, tick: 0, entries: HashMap::new() } }

    fn insert(&mut self, value: V) -> (u64, Option<(u64, V)>) {
        let evicted = (self.entries.len() >= MAX_ACTIVE_SESSIONS).then(|| {
            let lru_id = *self.entries.iter().min_by_key(|(_, (_, t))| *t)?.0;
            self.entries.remove(&lru_id).map(|(v, _)| (lru_id, v))
        }).flatten();
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        self.tick = self.tick.wrapping_add(1);
        self.entries.insert(id, (value, self.tick));
        (id, evicted)
    }

    fn remove(&mut self, id: u64) -> Option<V> { self.entries.remove(&id).map(|(v, _)| v) }
    fn len(&self) -> usize { self.entries.len() }
    fn get(&self, id: u64) -> Option<&V> { self.entries.get(&id).map(|(v, _)| v) }

    fn touch_mut(&mut self, id: u64) -> Option<&mut V> {
        self.tick = self.tick.wrapping_add(1);
        let now = self.tick;
        self.entries.get_mut(&id).map(|(v, t)| { *t = now; v })
    }
}

#[derive(Default)]
struct LiveContextBuffer {
    tick: u64,
    entities: HashMap<String, f64>,
    entity_ticks: HashMap<String, u64>,
    snapshot: Option<Arc<HashMap<String, f64>>>,
}

impl LiveContextBuffer {
    fn ingest_text(&mut self, text: &str) -> usize {
        let chars: Vec<char> = text.chars().collect();
        let (mut idx, mut ingested) = (0usize, 0usize);
        while idx < chars.len() {
            if is_cjk_char(chars[idx]) {
                let start = idx;
                while idx < chars.len() && is_cjk_char(chars[idx]) { idx += 1; }
                let run_len = idx - start;
                if (2..=6).contains(&run_len) {
                    self.upsert(chars[start..idx].iter().collect(), 1.15);
                    ingested += 1;
                } else if run_len > 6 {
                    let mut run_added = 0usize;
                    'outer: for wlen in [4usize, 3, 2] {
                        for pos in start..=(idx - wlen) {
                            self.upsert(chars[pos..pos + wlen].iter().collect(), 0.95);
                            ingested += 1;
                            run_added += 1;
                            if run_added >= 16 { break 'outer; }
                        }
                    }
                }
            } else if chars[idx].is_ascii_alphanumeric() || chars[idx] == '_' {
                let start = idx;
                while idx < chars.len() && (chars[idx].is_ascii_alphanumeric() || chars[idx] == '_') { idx += 1; }
                if (3..=24).contains(&(idx - start)) && chars[start..idx].iter().any(|c| c.is_ascii_alphabetic()) {
                    self.upsert(chars[start..idx].iter().collect(), 1.25);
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
        self.tick = self.tick.wrapping_add(1);
        let now = self.tick;
        if let Some(existing) = self.entities.get_mut(&entity) {
            *existing = (*existing + 0.15).min(2.2);
            self.entity_ticks.insert(entity, now);
            return;
        }
        if self.entities.len() >= MAX_LIVE_ENTITIES {
            if let Some(oldest) = self.entity_ticks.iter().min_by_key(|(_, &t)| t).map(|(k, _)| k.clone()) {
                self.entities.remove(&oldest);
                self.entity_ticks.remove(&oldest);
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

    #[cfg(not(target_arch = "wasm32"))]
    fn snapshot_arc(&self) -> Option<Arc<HashMap<String, f64>>> { self.snapshot.as_ref().map(Arc::clone) }
}

pub struct SessionPool {
    sessions: LruSessionMap<Session>,
    live_context: LiveContextBuffer,
}

impl Default for SessionPool { fn default() -> Self { Self::new() } }

impl SessionPool {
    pub fn new() -> Self { Self { sessions: LruSessionMap::new(), live_context: LiveContextBuffer::default() } }
    pub fn create_session(&mut self, config: DecodeConfig) -> u64 { self.sessions.insert(Session::new(config)).0 }
    pub fn destroy_session(&mut self, session_id: u64) -> bool { self.sessions.remove(session_id).is_some() }
    pub fn active_session_count(&self) -> usize { self.sessions.len() }
    pub fn get_session(&self, session_id: u64) -> Option<&Session> { self.sessions.get(session_id) }
    pub fn get_session_mut(&mut self, session_id: u64) -> Option<&mut Session> { self.sessions.touch_mut(session_id) }
    pub fn ingest_live_context_text(&mut self, text: &str) -> usize { self.live_context.ingest_text(text) }
    pub fn clear_live_context(&mut self) { self.live_context.clear(); }
    pub fn live_entity_count(&self) -> usize { self.live_context.entities.len() }
    pub fn live_entities(&self) -> Option<&HashMap<String, f64>> {
        (!self.live_context.entities.is_empty()).then_some(&self.live_context.entities)
    }

    pub fn sync_context(&mut self, session_id: u64, surrounding_left: &str) -> bool {
        if let Some(sess) = self.sessions.touch_mut(session_id) {
            sess.sync_context(surrounding_left);
            true
        } else {
            false
        }
    }

    pub fn process_key(
        &mut self,
        engine: &Engine,
        session_id: u64,
        action: KeyAction,
        secure_input: bool,
    ) -> Option<SessionSnapshot> {
        let sess = self.sessions.touch_mut(session_id)?;
        let live_ref = (!secure_input && !self.live_context.entities.is_empty()).then_some(&self.live_context.entities);
        Some(sess.process_key_with_live_context(engine, action, secure_input, live_ref))
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub type RefinedCallback = Arc<dyn Fn(u64, u64) + Send + Sync + 'static>;

#[cfg(not(target_arch = "wasm32"))]
mod async_host {
    use super::*;

    struct SessionEntry {
        session: Mutex<Session>,
        gen_seq: Arc<AtomicU64>,
        last_polled_gen: AtomicU64,
    }

    type SessionMap = LruSessionMap<Arc<SessionEntry>>;

    struct WorkerQueue {
        shutdown: bool,
        pending: HashMap<u64, u64>,
    }

    type EngineRevTriple = (u64, u64, u64);
    type RefinedReadyEntry = (u64, EngineRevTriple, SessionSnapshot);

    struct AsyncWorkerShared {
        engine: RwLock<Arc<Engine>>,
        default_config: RwLock<DecodeConfig>,
        data_dir: Option<PathBuf>,
        user_dir: Option<PathBuf>,
        sessions: Mutex<SessionMap>,
        live_context: Mutex<LiveContextBuffer>,
        refined_ready: Mutex<HashMap<u64, RefinedReadyEntry>>,
        on_refined: RwLock<Option<RefinedCallback>>,
        queue: (Mutex<WorkerQueue>, Condvar),
    }

    /// Multi-session host with lock-free `NeuralCancelToken` preemption and one latest-wins worker.
    /// Invariant #5: all metadata locks are leaf-only and never nested or held across `entry.session`.
    pub struct AsyncEngineHost {
        shared: Arc<AsyncWorkerShared>,
        worker: Option<JoinHandle<()>>,
    }

    impl AsyncEngineHost {
        pub fn new(engine: Arc<Engine>) -> Self {
            Self::new_with_metadata(engine, DecodeConfig::default(), None, None)
        }

        pub fn from_engine_and_dirs(engine: Arc<Engine>, data_dir: PathBuf, user_dir: PathBuf) -> Self {
            let default_config = load_persisted_config(&user_dir);
            engine.set_enabled_packs(&default_config.enabled_packs);
            Self::new_with_metadata(engine, default_config, Some(data_dir), Some(user_dir))
        }

        pub fn from_dirs(data_dir: PathBuf, user_dir: Option<PathBuf>) -> Result<Self, String> {
            let engine = Arc::new(Engine::load_from_dir_with_user_dir(&data_dir, user_dir.as_deref())?);
            Ok(match user_dir {
                Some(udir) => Self::from_engine_and_dirs(engine, data_dir, udir),
                None => Self::new_with_metadata(engine, DecodeConfig::default(), Some(data_dir), None),
            })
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
                sessions: Mutex::new(SessionMap::new()),
                live_context: Mutex::new(LiveContextBuffer::default()),
                refined_ready: Mutex::new(HashMap::new()),
                on_refined: RwLock::new(None),
                queue: (Mutex::new(WorkerQueue { shutdown: false, pending: HashMap::new() }), Condvar::new()),
            });
            let worker_shared = Arc::clone(&shared);
            let worker = thread::Builder::new()
                .name("tiger-neural-worker".to_string())
                .spawn(move || worker_loop(worker_shared))
                .ok();
            Self { shared, worker }
        }

        pub fn engine(&self) -> Arc<Engine> { Arc::clone(&read_unpoison(&self.shared.engine)) }
        pub fn default_config(&self) -> DecodeConfig { read_unpoison(&self.shared.default_config).clone() }
        pub fn active_session_count(&self) -> usize { lock_unpoison(&self.shared.sessions).len() }
        pub fn has_session(&self, session_id: u64) -> bool { self.get_entry(session_id).is_some() }
        pub fn ingest_live_context_text(&self, text: &str) -> usize { lock_unpoison(&self.shared.live_context).ingest_text(text) }
        pub fn clear_live_context(&self) { lock_unpoison(&self.shared.live_context).clear(); }
        pub fn live_entity_count(&self) -> usize { lock_unpoison(&self.shared.live_context).entities.len() }
        pub fn set_refined_callback(&self, callback: Option<RefinedCallback>) { *write_unpoison(&self.shared.on_refined) = callback; }
        pub fn create_session_default(&self) -> u64 { self.create_session(self.default_config()) }

        fn all_entries(&self) -> Vec<(u64, Arc<SessionEntry>)> {
            lock_unpoison(&self.shared.sessions).entries.iter().map(|(&id, (e, _))| (id, Arc::clone(e))).collect()
        }
        fn touch_entry(&self, session_id: u64) -> Option<Arc<SessionEntry>> {
            lock_unpoison(&self.shared.sessions).touch_mut(session_id).map(|e| Arc::clone(e))
        }
        fn get_entry(&self, session_id: u64) -> Option<Arc<SessionEntry>> {
            lock_unpoison(&self.shared.sessions).get(session_id).cloned()
        }

        fn preempt_and_mark_polled(&self, session_id: u64, entry: &SessionEntry) {
            let my_gen = entry.gen_seq.fetch_add(1, Ordering::AcqRel) + 1;
            entry.last_polled_gen.store(my_gen, Ordering::Release);
            self.clear_stale_async_state(session_id, my_gen);
        }

        pub fn update_default_config(&self, config: DecodeConfig) -> Result<DecodeConfig, String> {
            if let Some(udir) = self.shared.user_dir.as_deref() {
                save_persisted_config(udir, &config)?;
            }
            *write_unpoison(&self.shared.default_config) = config.clone();
            let engine = self.engine();
            engine.set_enabled_packs(&config.enabled_packs);
            for (session_id, entry) in self.all_entries() {
                self.preempt_and_mark_polled(session_id, &entry);
                let _ = lock_unpoison(&entry.session).set_config(&engine, config.clone());
            }
            Ok(config)
        }

        pub fn reload_engine(&self) -> Result<EngineStats, String> {
            self.engine().flush_user_store();
            let data_dir = self.shared.data_dir.as_deref()
                .ok_or_else(|| "Cannot reload an in-memory Engine without a configured data_dir".to_string())?;
            let user_dir = self.shared.user_dir.as_deref();
            let new_engine = Arc::new(Engine::load_from_dir_with_user_dir(data_dir, user_dir)?);
            let new_config = user_dir.filter(|udir| udir.join("config.json").is_file()).map(load_persisted_config);
            let active_packs = new_config.as_ref().map_or_else(|| self.default_config().enabled_packs, |c| c.enabled_packs.clone());
            if !active_packs.is_empty() {
                new_engine.set_enabled_packs(&active_packs);
            }
            let new_stats = new_engine.stats();

            *write_unpoison(&self.shared.engine) = Arc::clone(&new_engine);
            if let Some(cfg) = &new_config {
                *write_unpoison(&self.shared.default_config) = cfg.clone();
            }
            for (session_id, entry) in self.all_entries() {
                self.preempt_and_mark_polled(session_id, &entry);
                let mut session = lock_unpoison(&entry.session);
                if let Some(cfg) = &new_config {
                    let _ = session.set_config(&new_engine, cfg.clone());
                } else {
                    session.invalidate_decode_cache();
                }
            }
            Ok(new_stats)
        }

        pub fn runtime_status(&self) -> RuntimeStatus {
            let data_dir = self.shared.data_dir.as_ref().map(|p| p.to_string_lossy().into_owned());
            let user_dir = self.shared.user_dir.as_ref().map(|p| p.to_string_lossy().into_owned());
            let models_dir = self.shared.user_dir.as_ref().map(|p| p.join("models").to_string_lossy().into_owned()).or_else(|| data_dir.clone());
            RuntimeStatus {
                stats: self.engine().stats(),
                default_config: self.default_config(),
                active_sessions: self.active_session_count(),
                live_entities: self.live_entity_count(),
                data_dir, user_dir, models_dir,
            }
        }

        pub fn create_session(&self, config: DecodeConfig) -> u64 {
            let entry = Arc::new(SessionEntry {
                session: Mutex::new(Session::new(config)),
                gen_seq: Arc::new(AtomicU64::new(0)),
                last_polled_gen: AtomicU64::new(0),
            });
            let (id, evicted) = lock_unpoison(&self.shared.sessions).insert(entry);
            if let Some((evicted_id, evicted_entry)) = evicted {
                evicted_entry.gen_seq.fetch_add(1, Ordering::AcqRel);
                self.purge_session_async_state(evicted_id);
            }
            id
        }

        pub fn destroy_session(&self, session_id: u64) -> bool {
            if let Some(entry) = lock_unpoison(&self.shared.sessions).remove(session_id) {
                entry.gen_seq.fetch_add(1, Ordering::AcqRel);
                self.purge_session_async_state(session_id);
                true
            } else {
                false
            }
        }

        pub fn sync_context(&self, session_id: u64, surrounding_left: &str) -> bool {
            let Some(entry) = self.touch_entry(session_id) else { return false };
            self.preempt_and_mark_polled(session_id, &entry);
            lock_unpoison(&entry.session).sync_context(surrounding_left);
            true
        }

        pub fn note_passthrough_char(&self, session_id: u64, ch: char) -> bool {
            let Some(entry) = self.touch_entry(session_id) else { return false };
            self.preempt_and_mark_polled(session_id, &entry);
            lock_unpoison(&entry.session).note_passthrough_char(ch);
            true
        }

        pub fn note_host_prev_char(&self, session_id: u64, prev: char) -> bool {
            if !(prev.is_ascii_alphanumeric() || matches!(prev, '_' | '/' | ':' | '.')) {
                return self.has_session(session_id);
            }
            let Some(entry) = self.touch_entry(session_id) else { return false };
            self.preempt_and_mark_polled(session_id, &entry);
            lock_unpoison(&entry.session).note_host_prev_char(prev);
            true
        }

        pub fn get_config(&self, session_id: u64) -> Option<DecodeConfig> {
            let entry = self.get_entry(session_id)?;
            let cfg = lock_unpoison(&entry.session).config().clone();
            Some(cfg)
        }

        pub fn set_config(&self, session_id: u64, config: DecodeConfig) -> Option<SessionSnapshot> {
            let entry = self.touch_entry(session_id)?;
            self.preempt_and_mark_polled(session_id, &entry);
            let engine = self.engine();
            let snap = lock_unpoison(&entry.session).set_config(&engine, config);
            Some(snap)
        }

        pub fn reset_session(&self, session_id: u64, clear_history: bool) -> Option<SessionSnapshot> {
            let entry = self.touch_entry(session_id)?;
            self.preempt_and_mark_polled(session_id, &entry);
            let engine = self.engine();
            let snap = lock_unpoison(&entry.session).reset(clear_history, &engine);
            Some(snap)
        }

        pub fn snapshot(&self, session_id: u64) -> Option<SessionSnapshot> {
            let entry = self.get_entry(session_id)?;
            let engine = self.engine();
            let snap = lock_unpoison(&entry.session).snapshot(&engine);
            Some(snap)
        }

        pub fn process_key(&self, session_id: u64, action: KeyAction, secure_input: bool) -> Option<SessionSnapshot> {
            self.dispatch_key(session_id, action, secure_input, false)
        }

        pub fn process_key_fast(&self, session_id: u64, action: KeyAction, secure_input: bool) -> Option<SessionSnapshot> {
            self.dispatch_key(session_id, action, secure_input, true)
        }

        fn dispatch_key(
            &self,
            session_id: u64,
            action: KeyAction,
            secure_input: bool,
            defer_neural: bool,
        ) -> Option<SessionSnapshot> {
            let entry = self.touch_entry(session_id)?;
            let engine = self.engine();
            if secure_input {
                let prev_gen = entry.gen_seq.fetch_add(1, Ordering::SeqCst);
                let my_gen = prev_gen + 1;
                if entry.last_polled_gen.load(Ordering::Acquire) >= prev_gen {
                    entry.last_polled_gen.store(my_gen, Ordering::Release);
                }
                self.clear_stale_async_state(session_id, my_gen);
                let snap = lock_unpoison(&entry.session).process_key_with_options(&engine, action, true, None, None, false);
                return Some(snap);
            }

            let prev_gen = entry.gen_seq.fetch_add(1, Ordering::AcqRel);
            let my_gen = prev_gen + 1;
            let client_saw_stage1_only = entry.last_polled_gen.load(Ordering::Acquire) < prev_gen;
            self.clear_stale_async_state(session_id, my_gen);
            let live_arc = lock_unpoison(&self.shared.live_context).snapshot_arc();
            let cancel_token = Some(NeuralCancelToken::new(&entry.gen_seq, my_gen));
            let snapshot = lock_unpoison(&entry.session).process_key_with_displayed_stage1_options(
                &engine, action, false, live_arc.as_deref(), cancel_token, defer_neural, client_saw_stage1_only,
            );

            if defer_neural && snapshot.neural_pending {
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

        pub fn poll_refined(&self, session_id: u64, after_revision: u64) -> Option<SessionSnapshot> {
            let entry = self.get_entry(session_id)?;
            let cur_gen = entry.gen_seq.load(Ordering::Acquire);
            let cur_engine = self.engine();
            let cur_revs = (
                cur_engine.store.revision(),
                cur_engine.packs.revision(),
                cur_engine.engine_revision(),
            );
            let out = {
                let mut ready = lock_unpoison(&self.shared.refined_ready);
                let &(snap_gen, snap_revs, ref snap) = ready.get(&session_id)?;
                if snap_gen != cur_gen || snap_revs != cur_revs {
                    ready.remove(&session_id);
                    return None;
                }
                (after_revision == 0 || snap.revision >= after_revision).then(|| ready.remove(&session_id)).flatten()
            };
            out.map(|(snap_gen, _, snap)| {
                entry.last_polled_gen.store(snap_gen, Ordering::Release);
                snap
            })
        }

        fn purge_session_async_state(&self, session_id: u64) {
            lock_unpoison(&self.shared.refined_ready).remove(&session_id);
            lock_unpoison(&self.shared.queue.0).pending.remove(&session_id);
        }

        fn clear_stale_async_state(&self, session_id: u64, min_gen: u64) {
            {
                let mut ready = lock_unpoison(&self.shared.refined_ready);
                if ready.get(&session_id).is_some_and(|(g, _, _)| *g < min_gen) {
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
            *write_unpoison(&self.shared.on_refined) = None;
            let gen_seqs: Vec<Arc<AtomicU64>> = lock_unpoison(&self.shared.sessions)
                .entries
                .values()
                .map(|(e, _)| Arc::clone(&e.gen_seq))
                .collect();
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
        let mut decode_cache = crate::decoder::IncrementalDecodeCache::new();
        loop {
            let (session_id, expected_gen) = {
                let (lock, cvar) = &shared.queue;
                let mut q = lock_unpoison(lock);
                while !q.shutdown && q.pending.is_empty() {
                    q = cvar.wait(q).unwrap_or_else(|p| p.into_inner());
                }
                if q.shutdown {
                    return;
                }
                let Some((&sid, &gen_val)) = q.pending.iter().next() else { continue };
                q.pending.remove(&sid);
                (sid, gen_val)
            };

            let Some(entry) = lock_unpoison(&shared.sessions).get(session_id).cloned() else { continue };
            if entry.gen_seq.load(Ordering::Acquire) != expected_gen {
                continue;
            }

            let engine = Arc::clone(&read_unpoison(&shared.engine));
            let live_arc = lock_unpoison(&shared.live_context).snapshot_arc();
            let cancel_token = NeuralCancelToken::new(&entry.gen_seq, expected_gen);
            let pending = {
                let mut session = lock_unpoison(&entry.session);
                (!cancel_token.is_cancelled())
                    .then(|| session.capture_pending_neural_input(&engine))
                    .flatten()
            };
            let Some(pending) = pending else { continue };
            let Some(output) = pending.decode(&engine, live_arc.as_deref(), cancel_token, &mut decode_cache) else { continue };
            // Rejected outputs (including their large caches) are dropped after releasing the mutex.
            let mut output = Some(output);
            let current_engine = Arc::clone(&read_unpoison(&shared.engine));
            let snap_revs = (
                current_engine.store.revision(),
                current_engine.packs.revision(),
                current_engine.engine_revision(),
            );
            let refined = lock_unpoison(&entry.session).commit_refined_neural_output(&current_engine, &mut output, cancel_token);

            let Some(snapshot) = refined else { continue };
            if entry.gen_seq.load(Ordering::Acquire) != expected_gen {
                continue;
            }
            if !lock_unpoison(&shared.sessions).get(session_id).is_some_and(|ex| Arc::ptr_eq(ex, &entry)) {
                continue;
            }
            let check_engine = Arc::clone(&read_unpoison(&shared.engine));
            let post_revs = (
                check_engine.store.revision(),
                check_engine.packs.revision(),
                check_engine.engine_revision(),
            );
            if post_revs != snap_revs {
                continue;
            }
            let rev = snapshot.revision;
            let published = {
                let mut ready = lock_unpoison(&shared.refined_ready);
                (entry.gen_seq.load(Ordering::Acquire) == expected_gen)
                    .then(|| ready.insert(session_id, (expected_gen, snap_revs, snapshot)))
                    .is_some()
            };
            if published {
                if let Some(notify) = read_unpoison(&shared.on_refined).clone() {
                    notify(session_id, rev);
                }
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use async_host::AsyncEngineHost;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    use crate::neural::test_helpers::{build_synthetic_tgrnn01, SyntheticConfig};
    use crate::neural::TinyTransformerLm;

    const ASYNC_TEST_YAML: &str = "...\n人\t2289348\tjr\n仅\t92355\tjr\n写\t109315\twf\n个\t1485568\tjg\n";
    const ASYNC_TEST_EN: &str = "rust\trust\t-7.6\t1\n";
    const ASYNC_TEST_LM: &str = "U\t人\t-4.7\nU\t仅\t-6.0\nU\t写\t-7.3\nU\t个\t-5.1\nB\t写人\t-2.0\nB\t写仅\t-2.4\n";

    fn neural_flip_engine() -> Arc<Engine> {
        let mut engine = Engine::from_parts(ASYNC_TEST_YAML, ASYNC_TEST_EN, ASYNC_TEST_LM).unwrap();
        let nn_cfg = SyntheticConfig { alpha_3g: 1.0, eos_w_3g: 0.0, gate_tau_3g: 20.0, ..SyntheticConfig::default() };
        engine.set_neural(TinyTransformerLm::from_bytes(build_synthetic_tgrnn01(&nn_cfg, &['写', '人', '仅'], &[(6, 0.0), (7, 0.0), (8, 8.0)], true)).unwrap());
        Arc::new(engine)
    }

    fn fast_type(host: &AsyncEngineHost, sid: u64, seq: &str) -> SessionSnapshot {
        let mut last = None;
        for ch in seq.chars() {
            last = host.process_key_fast(sid, KeyAction::Char { ch }, false);
        }
        last.unwrap()
    }

    fn wait_for_refined(host: &AsyncEngineHost, sid: u64, after_rev: u64) -> SessionSnapshot {
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            if let Some(snap) = host.poll_refined(sid, after_rev) {
                return snap;
            }
            assert!(Instant::now() < deadline, "timed out waiting for poll_refined({sid}, {after_rev})");
            thread::sleep(Duration::from_millis(1));
        }
    }

    fn setup_temp_dirs(tag: &str) -> (PathBuf, PathBuf, PathBuf) {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("tiger-pool-{tag}-{}-{nanos}", std::process::id()));
        let (data, user) = (root.join("data"), root.join("user"));
        std::fs::create_dir_all(&data).unwrap();
        std::fs::create_dir_all(&user).unwrap();
        std::fs::write(data.join("tigress.dict.yaml"), ASYNC_TEST_YAML).unwrap();
        std::fs::write(data.join("en_lexicon.tsv"), ASYNC_TEST_EN).unwrap();
        std::fs::write(data.join("zh_lm.tsv"), ASYNC_TEST_LM).unwrap();
        (root, data, user)
    }

    #[test]
    fn test_async_engine_host_burst_preemption_and_poll_refined() {
        let host = AsyncEngineHost::new(neural_flip_engine());
        let sid = host.create_session(DecodeConfig { enable_user_learning: false, ..DecodeConfig::default() });

        let (mut prev_rev, mut last_fast) = (0u64, None);
        for ch in ['w', 'f', 'j', 'r'] {
            let snap = host.process_key_fast(sid, KeyAction::Char { ch }, false).unwrap();
            assert!(snap.revision > prev_rev && snap.neural_pending && snap.committed.is_none());
            prev_rev = snap.revision;
            last_fast = Some(snap);
        }
        let fast = last_fast.unwrap();
        assert_eq!((fast.raw_display.as_str(), fast.candidates[0].text.as_str()), ("wfjr", "写人"));

        let refined = wait_for_refined(&host, sid, fast.revision);
        assert!(refined.revision == fast.revision && !refined.neural_pending && refined.committed.is_none());
        assert_eq!((refined.raw_display.as_str(), refined.candidates[0].text.as_str()), ("wfjr", "写仅"));
        assert!(host.poll_refined(sid, 0).is_none());

        host.reset_session(sid, true).unwrap();
        let fast_jr = fast_type(&host, sid, "jr");
        assert!(fast_jr.neural_pending && fast_jr.candidates[0].text == "人");
        let refined_jr = wait_for_refined(&host, sid, 0);
        assert!(refined_jr.revision == fast_jr.revision && !refined_jr.neural_pending && refined_jr.candidates[0].text == "仅");
    }

    #[test]
    fn test_async_engine_host_space_commit_immediately_after_fast_preedit() {
        let host = AsyncEngineHost::new(neural_flip_engine());
        let sid = host.create_session(DecodeConfig { enable_user_learning: false, ..DecodeConfig::default() });
        let fast = fast_type(&host, sid, "jr");
        assert!(fast.neural_pending && fast.candidates[0].text == "人");

        let committed = host.process_key_fast(sid, KeyAction::Space, false).unwrap();
        assert!(!committed.neural_pending && committed.committed.as_deref() == Some("仅") && committed.committed_history == "仅");
        thread::sleep(Duration::from_millis(15));
        assert!(host.poll_refined(sid, 0).is_none());
    }

    #[test]
    fn test_async_engine_host_clean_drop_with_pending_work() {
        let engine = neural_flip_engine();
        let start = Instant::now();
        let cfg = DecodeConfig { enable_user_learning: false, ..DecodeConfig::default() };
        for _ in 0..5 {
            let host = AsyncEngineHost::new(Arc::clone(&engine));
            for _ in 0..4 {
                let sid = host.create_session(cfg.clone());
                fast_type(&host, sid, "wfjr");
            }
            drop(host);
        }
        assert!(start.elapsed() < Duration::from_secs(3));
    }

    #[test]
    fn test_async_engine_host_config_persistence_broadcast_and_reload() {
        let (root, tmp_data, tmp_user) = setup_temp_dirs("reload");
        {
            let host = AsyncEngineHost::from_dirs(tmp_data.clone(), Some(tmp_user.clone())).unwrap();
            let sid = host.create_session_default();
            assert!(!host.get_config(sid).unwrap().traditional_output);

            let updated = DecodeConfig { traditional_output: true, page_size: 5, ..host.default_config() };
            host.update_default_config(updated).unwrap();

            let sess_cfg = host.get_config(sid).unwrap();
            assert!(sess_cfg.traditional_output && sess_cfg.page_size == 5 && tmp_user.join("config.json").is_file());
            assert!(host.reload_engine().unwrap().tiger_char_count >= 1 && host.get_config(sid).unwrap().traditional_output);
        }
        let host2 = AsyncEngineHost::from_dirs(tmp_data, Some(tmp_user)).unwrap();
        assert!(host2.default_config().traditional_output && host2.default_config().page_size == 5);
        assert_eq!(host2.get_config(host2.create_session_default()).unwrap().page_size, 5);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_async_engine_host_refined_push_callback() {
        let host = Arc::new(AsyncEngineHost::new(neural_flip_engine()));
        let (tx, rx) = std::sync::mpsc::channel::<(u64, u64, String)>();
        let host_cb = Arc::clone(&host);
        host.set_refined_callback(Some(Arc::new(move |sid, rev| {
            if let Some(snap) = host_cb.poll_refined(sid, rev) {
                let _ = tx.send((sid, rev, snap.candidates[0].text.clone()));
            }
        })));

        let sid = host.create_session(DecodeConfig { enable_user_learning: false, ..DecodeConfig::default() });
        let last_rev = fast_type(&host, sid, "wfjr").revision;
        let deadline = Instant::now() + Duration::from_secs(3);
        let (cb_sid, cb_rev, top1) = loop {
            let (s, r, text) = rx.recv_timeout(deadline.saturating_duration_since(Instant::now())).unwrap();
            if r >= last_rev { break (s, r, text); }
        };
        assert_eq!((cb_sid, cb_rev, top1.as_str()), (sid, last_rev, "写仅"));
    }

    #[test]
    fn test_async_engine_host_select_candidate_wysiwyg_pinning_and_zero_spurious_habit() {
        let host = AsyncEngineHost::new(neural_flip_engine());
        let sid = host.create_session(DecodeConfig { enable_user_learning: true, ..DecodeConfig::default() });

        fast_type(&host, sid, "wfjr");
        let c_s1_2 = host.process_key_fast(sid, KeyAction::SelectCandidate { index: 2 }, false).unwrap();
        assert!(!c_s1_2.neural_pending && c_s1_2.committed.as_deref() == Some("写仅"));
        assert_eq!(host.engine().user_store_summary().habit_count, 0);

        host.reset_session(sid, true).unwrap();
        fast_type(&host, sid, "wfjr");
        thread::sleep(Duration::from_millis(25));
        assert_eq!(host.process_key_fast(sid, KeyAction::SelectCandidate { index: 2 }, false).unwrap().committed.as_deref(), Some("写仅"));
        assert_eq!(host.engine().user_store_summary().habit_count, 0);

        host.reset_session(sid, true).unwrap();
        fast_type(&host, sid, "wfjr");
        assert_eq!(host.process_key_fast(sid, KeyAction::SelectCandidate { index: 1 }, false).unwrap().committed.as_deref(), Some("写人"));
        assert!(host.engine().user_store_summary().habit_count > 0);

        host.engine().clear_user_habits(false, false).unwrap();
        host.reset_session(sid, true).unwrap();
        let refined = wait_for_refined(&host, sid, fast_type(&host, sid, "wfjr").revision);
        assert_eq!((refined.candidates[0].text.as_str(), refined.candidates[1].text.as_str()), ("写仅", "写人"));
        assert_eq!(host.process_key_fast(sid, KeyAction::SelectCandidate { index: 2 }, false).unwrap().committed.as_deref(), Some("写人"));
    }

    #[test]
    fn test_p1_4_paging_preserves_stage2_wysiwyg_digit_routing_and_engine_rev() {
        let host = AsyncEngineHost::new(neural_flip_engine());
        let sid = host.create_session(DecodeConfig { enable_user_learning: false, page_size: 1, ..DecodeConfig::default() });
        let refined = wait_for_refined(&host, sid, fast_type(&host, sid, "wfjr").revision);
        assert_eq!((refined.candidates[0].text.as_str(), refined.page_index), ("写仅", 0));

        let p1 = host.process_key_fast(sid, KeyAction::PageNext, false).unwrap();
        assert!(!p1.neural_pending && p1.page_index == 1 && p1.candidates[0].text == "写人");
        let p0 = host.process_key_fast(sid, KeyAction::PagePrev, false).unwrap();
        assert!(!p0.neural_pending && p0.page_index == 0 && p0.candidates[0].text == "写仅");

        let host2 = AsyncEngineHost::new(neural_flip_engine());
        let sid2 = host2.create_session(DecodeConfig { enable_user_learning: false, page_size: 5, ..DecodeConfig::default() });
        fast_type(&host2, sid2, "wfjr");
        thread::sleep(Duration::from_millis(25));
        let digit2 = host2.process_key_fast(sid2, KeyAction::Char { ch: '2' }, false).unwrap();
        assert!(digit2.committed.as_deref() == Some("写仅") && digit2.raw_display.is_empty());

        let mut engine = Engine::from_parts(ASYNC_TEST_YAML, ASYNC_TEST_EN, ASYNC_TEST_LM).unwrap();
        let rev0 = engine.engine_revision();
        let mut sess = Session::new(DecodeConfig { enable_user_learning: false, ..DecodeConfig::default() });
        for ch in ['w', 'f', 'j', 'r'] { sess.handle_key(&engine, KeyAction::Char { ch }); }
        assert_eq!(sess.snapshot(&engine).candidates[0].text, "写人");

        let nn_cfg = SyntheticConfig { alpha_3g: 1.0, eos_w_3g: 0.0, gate_tau_3g: 20.0, ..SyntheticConfig::default() };
        engine.set_neural(TinyTransformerLm::from_bytes(build_synthetic_tgrnn01(&nn_cfg, &['写', '人', '仅'], &[(6, 0.0), (7, 0.0), (8, 8.0)], true)).unwrap());
        assert!(engine.engine_revision() > rev0 && sess.handle_key(&engine, KeyAction::PagePrev).candidates[0].text == "写仅");
    }

    #[test]
    fn test_r2_page_next_stage2_cache_hit_over_8_keys_and_reload_preserves_in_memory_config() {
        let host = AsyncEngineHost::new(neural_flip_engine());
        let sid = host.create_session(DecodeConfig {
            enable_user_learning: false, page_size: 1, freeze_horizon_keys: 8, freeze_min_score_gap: 0.0, ..DecodeConfig::default()
        });
        let refined = wait_for_refined(&host, sid, fast_type(&host, sid, "wfwfwfwfwfjr").revision);
        assert!(!refined.neural_pending && refined.candidates[0].text == "写写写写写仅" && refined.preedit_segments.iter().any(|seg| seg.frozen));

        let p1 = host.process_key_fast(sid, KeyAction::PageNext, false).unwrap();
        assert!(!p1.neural_pending && p1.page_index == 1 && p1.candidates[0].text == "写写写写写人");
        let p0 = host.process_key_fast(sid, KeyAction::PagePrev, false).unwrap();
        assert!(!p0.neural_pending && p0.page_index == 0 && p0.candidates[0].text == "写写写写写仅");

        let (root, data_dir, user_dir) = setup_temp_dirs("r2_cfg");
        let host_reload = AsyncEngineHost::from_dirs(data_dir, Some(user_dir.clone())).unwrap();
        host_reload.update_default_config(DecodeConfig { traditional_output: true, page_size: 1, ..DecodeConfig::default() }).unwrap();
        let sid_page = host_reload.create_session_default();
        fast_type(&host_reload, sid_page, "jr");
        assert_eq!(host_reload.process_key_fast(sid_page, KeyAction::PageNext, false).unwrap().page_index, 1);
        std::fs::remove_file(user_dir.join("config.json")).unwrap();
        host_reload.reload_engine().unwrap();
        assert!(host_reload.default_config().traditional_output && host_reload.default_config().page_size == 1);
        assert_eq!(host_reload.snapshot(sid_page).unwrap().page_index, 1);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_from_engine_and_dirs_and_secure_input_preempts_and_purges_refined() {
        let (root, data_dir, user_dir) = setup_temp_dirs("engine_dirs");
        let pack_dir = data_dir.join("packs/dev");
        std::fs::create_dir_all(&pack_dir).unwrap();
        std::fs::write(pack_dir.join("manifest.json"), r#"{"id":"dev","name":"Dev","en_lexicon":"en.tsv"}"#).unwrap();
        std::fs::write(pack_dir.join("en.tsv"), "tokio\ttokio\t-5.0\t1\n").unwrap();
        save_persisted_config(&user_dir, &DecodeConfig { page_size: 6, enabled_packs: vec!["dev".into()], ..DecodeConfig::default() }).unwrap();

        let prebuilt = Arc::new(Engine::load_from_dir_with_user_dir(&data_dir, Some(&user_dir)).unwrap());
        let host = AsyncEngineHost::from_engine_and_dirs(prebuilt, data_dir.clone(), user_dir.clone());
        let st = host.runtime_status();
        assert_eq!((st.default_config.page_size, st.default_config.enabled_packs.as_slice()), (6, &["dev".to_string()][..]));
        assert_eq!((st.data_dir.is_some(), st.user_dir.is_some(), host.engine().enabled_packs().as_slice()), (true, true, &["dev".to_string()][..]));
        assert!(host.reload_engine().is_ok());
        let _ = std::fs::remove_dir_all(&root);

        let host_sec = AsyncEngineHost::new(neural_flip_engine());
        let sid = host_sec.create_session(DecodeConfig { enable_user_learning: true, ..DecodeConfig::default() });
        let fast = fast_type(&host_sec, sid, "wfjr");
        assert!(fast.neural_pending && fast.candidates[0].text == "写人");
        thread::sleep(Duration::from_millis(25));
        let sec = host_sec.process_key_fast(sid, KeyAction::Char { ch: 'p' }, true).unwrap();
        assert!(sec.candidates.is_empty() && host_sec.poll_refined(sid, 0).is_none());
        let sel = host_sec.process_key_fast(sid, KeyAction::SelectCandidate { index: 2 }, false).unwrap();
        assert_eq!((sel.committed.as_deref(), host_sec.engine().user_store_summary().habit_count), (Some("写仅"), 0));
    }
}
