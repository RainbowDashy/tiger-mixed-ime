use std::collections::HashMap;
#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::{Condvar, Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};
#[cfg(not(target_arch = "wasm32"))]
use std::thread::{self, JoinHandle};

use tiger_types::{DecodeConfig, KeyAction, SessionSnapshot};
#[cfg(not(target_arch = "wasm32"))]
use tiger_types::{CandidateOverrideEntry, EngineStats, InputScheme, RuntimeStatus};

#[cfg(not(target_arch = "wasm32"))]
use crate::decoder::{effective_store_scoring_revision, IncrementalDecodeCache};
use crate::lm::is_cjk_char;
#[cfg(not(target_arch = "wasm32"))]
use crate::neural::NeuralCancelToken;
#[cfg(not(target_arch = "wasm32"))]
use crate::session::RefinedNeuralOutput;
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
    version: u64,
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
            self.version = self.version.wrapping_add(1);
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
        if !self.entities.is_empty() || self.snapshot.is_some() {
            self.version = self.version.wrapping_add(1);
        }
        self.entities.clear();
        self.entity_ticks.clear();
        self.snapshot = None;
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn snapshot_arc(&self) -> Option<Arc<HashMap<String, f64>>> { self.snapshot.as_ref().map(Arc::clone) }

    #[cfg(not(target_arch = "wasm32"))]
    fn snapshot_with_version(&self) -> (Option<Arc<HashMap<String, f64>>>, u64) {
        (self.snapshot.as_ref().map(Arc::clone), self.version)
    }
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

    const MAX_FULL_CACHE_SLOTS: usize = 2;

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub struct AsyncHostStats {
        pub join_hits: u64,
        pub takeover_hits: u64,
        pub odd_key_exemptions: u64,
    }

    #[derive(Default)]
    struct AsyncHostStatsAtomic {
        join_hits: AtomicU64,
        takeover_hits: AtomicU64,
        odd_key_exemptions: AtomicU64,
    }

    impl AsyncHostStatsAtomic {
        fn snapshot(&self) -> AsyncHostStats {
            AsyncHostStats {
                join_hits: self.join_hits.load(Ordering::Relaxed),
                takeover_hits: self.takeover_hits.load(Ordering::Relaxed),
                odd_key_exemptions: self.odd_key_exemptions.load(Ordering::Relaxed),
            }
        }
    }

    struct FullCacheSlotEntry {
        session_id: u64,
        last_used: u64,
        cache: Box<IncrementalDecodeCache>,
    }

    /// Bounded 2-slot `session_id`-affinity LRU pool of authoritative full-decode caches
    /// (preserving `NeuralKvTrie` + `PrefixBeamState` across foreground/background handoffs while
    /// capping peak resident memory across up to `MAX_ACTIVE_SESSIONS` sessions).
    #[derive(Default)]
    struct FullCachePool {
        tick: u64,
        slots: Vec<FullCacheSlotEntry>,
    }

    impl FullCachePool {
        fn next_tick(&mut self) -> u64 {
            self.tick = self.tick.wrapping_add(1);
            self.tick
        }

        fn checkout(&mut self, session_id: u64) -> (Box<IncrementalDecodeCache>, bool) {
            if let Some(idx) = self.slots.iter().position(|s| s.session_id == session_id) {
                return (self.slots.swap_remove(idx).cache, true);
            }
            if self.slots.len() >= MAX_FULL_CACHE_SLOTS {
                if let Some((oldest_idx, _)) = self.slots.iter().enumerate().min_by_key(|(_, s)| s.last_used) {
                    let mut evicted = self.slots.swap_remove(oldest_idx).cache;
                    evicted.trim_idle(true);
                    return (evicted, false);
                }
            }
            (Box::new(IncrementalDecodeCache::new()), false)
        }

        fn checkin(&mut self, session_id: u64, cache: Box<IncrementalDecodeCache>) {
            let now = self.next_tick();
            if let Some(existing) = self.slots.iter_mut().find(|s| s.session_id == session_id) {
                existing.last_used = now;
                existing.cache = cache;
                return;
            }
            while self.slots.len() >= MAX_FULL_CACHE_SLOTS {
                if let Some((oldest_idx, _)) = self.slots.iter().enumerate().min_by_key(|(_, s)| s.last_used) {
                    let mut evicted = self.slots.swap_remove(oldest_idx).cache;
                    evicted.trim_idle(true);
                } else {
                    break;
                }
            }
            self.slots.push(FullCacheSlotEntry { session_id, last_used: now, cache });
        }

        fn remove(&mut self, session_id: u64) {
            if let Some(idx) = self.slots.iter().position(|s| s.session_id == session_id) {
                let mut evicted = self.slots.swap_remove(idx).cache;
                evicted.trim_idle(true);
            }
        }

        fn reset(&mut self, session_id: u64, drop_all: bool) {
            if let Some(idx) = self.slots.iter().position(|s| s.session_id == session_id) {
                if drop_all {
                    let mut evicted = self.slots.swap_remove(idx).cache;
                    evicted.trim_idle(true);
                } else {
                    self.slots[idx].cache.trim_idle(false);
                }
            }
        }

        fn clear_all(&mut self) {
            for mut slot in self.slots.drain(..) {
                slot.cache.trim_idle(true);
            }
        }

        #[cfg(test)]
        fn slot_count(&self) -> usize { self.slots.len() }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct InFlightMeta {
        target_key_gen: u64,
        engine_revs: (u64, u64, u64, u64, u64),
        live_ver: u64,
    }

    #[derive(Default)]
    struct FullDecodeSlot {
        checked_out: bool,
        in_flight: Option<InFlightMeta>,
        joined_output: Option<RefinedNeuralOutput>,
        join_waiters: usize,
    }

    struct SessionEntry {
        session: Mutex<Session>,
        key_gen: Arc<AtomicU64>,
        worker_cancel_gen: Arc<AtomicU64>,
        /// True iff the most recent mutation actually applied to `entry.session` produced an
        /// unacknowledged deferred Stage-1 preview (`neural_pending == true`). Read and written
        /// strictly while holding `entry.session`, so out-of-order reservation/context interleavings
        /// or override-only preemptions can never misclassify Stage-1 vs Stage-2 display state
        /// (R4-#5, R5-#3, R6-#3).
        stage1_unacked: AtomicBool,
        last_delivered_refined_gen: AtomicU64,
        destroyed: AtomicBool,
        full_slot: (Mutex<FullDecodeSlot>, Condvar),
    }

    type SessionMap = LruSessionMap<Arc<SessionEntry>>;

    struct WorkerQueue {
        shutdown: bool,
        pending: HashMap<u64, u64>,
    }

    type EngineRevQuad = ((u64, u64), u64, u64);
    type RefinedReadyEntry = (u64, EngineRevQuad, SessionSnapshot);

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
        full_cache_pool: Mutex<FullCachePool>,
        stats: AsyncHostStatsAtomic,
        #[cfg(test)]
        test_worker_delay_ms: AtomicU64,
        #[cfg(test)]
        test_post_commit_hook: RwLock<Option<Arc<dyn Fn() + Send + Sync>>>,
    }

    /// RAII guard for a checked-out `FullDecodeSlot` + `Box<IncrementalDecodeCache>`.
    /// Always releases in strict non-nested leaf-lock order: `full_cache_pool` first, then `full_slot`.
    struct FullCacheGuard<'a> {
        shared: &'a AsyncWorkerShared,
        entry: &'a SessionEntry,
        session_id: u64,
        cache: Option<Box<IncrementalDecodeCache>>,
        is_worker: bool,
        released: bool,
    }

    impl<'a> FullCacheGuard<'a> {
        /// Must be called only after the caller has set `entry.full_slot.checked_out = true`
        /// and released `entry.full_slot.0`.
        fn checkout(
            shared: &'a AsyncWorkerShared,
            entry: &'a SessionEntry,
            session_id: u64,
            is_worker: bool,
        ) -> (Self, bool) {
            let mut guard = Self {
                shared,
                entry,
                session_id,
                cache: None,
                is_worker,
                released: false,
            };
            let (cache, pool_hit) = lock_unpoison(&shared.full_cache_pool).checkout(session_id);
            guard.cache = Some(cache);
            (guard, pool_hit)
        }

        fn cache_mut(&mut self) -> &mut IncrementalDecodeCache {
            self.cache.as_deref_mut().expect("FullCacheGuard cache checked out")
        }

        fn checkin_cache(&mut self) {
            if let Some(mut cache) = self.cache.take() {
                if self.entry.destroyed.load(Ordering::Acquire) {
                    cache.trim_idle(true);
                } else {
                    lock_unpoison(&self.shared.full_cache_pool).checkin(self.session_id, cache);
                }
            }
        }

        /// Complete a worker decode: returns `full_cache` to `FullCachePool` first, then clears
        /// `in_flight`/`checked_out` under `full_slot`, handing `output` directly to any same-gen
        /// Join waiter (skipping `commit_refined_neural_output` and `on_refined`).
        fn finish_worker(
            mut self,
            expected_key_gen: u64,
            mut output: Option<RefinedNeuralOutput>,
        ) -> Option<RefinedNeuralOutput> {
            self.released = true;
            self.checkin_cache();
            let handed_to_joiner = {
                let (lock, cvar) = &self.entry.full_slot;
                let mut slot = lock_unpoison(lock);
                slot.in_flight = None;
                slot.checked_out = false;
                let handed = if slot.join_waiters > 0
                    && output.is_some()
                    && self.entry.key_gen.load(Ordering::Acquire) == expected_key_gen
                {
                    slot.joined_output = output.take();
                    true
                } else {
                    false
                };
                cvar.notify_all();
                handed
            };
            if handed_to_joiner { None } else { output }
        }
    }

    impl Drop for FullCacheGuard<'_> {
        fn drop(&mut self) {
            if self.released {
                return;
            }
            self.released = true;
            self.checkin_cache();
            let (lock, cvar) = &self.entry.full_slot;
            let mut slot = lock_unpoison(lock);
            if self.is_worker {
                slot.in_flight = None;
            }
            slot.checked_out = false;
            cvar.notify_all();
        }
    }

    /// Multi-session host with lock-free `NeuralCancelToken` preemption, 2-slot LRU full-cache
    /// sharing, same-generation Join, cross-generation takeover, odd-key exemption, and one
    /// latest-wins background worker.
    /// Invariant #5: all metadata locks are leaf-only and never nested or held across `entry.session`.
    pub struct AsyncEngineHost {
        shared: Arc<AsyncWorkerShared>,
        worker: Option<JoinHandle<()>>,
    }

    impl AsyncEngineHost {
        fn clamp_config_scheme(engine: &Engine, mut cfg: DecodeConfig) -> DecodeConfig {
            if !engine.has_scheme(cfg.input_scheme) {
                cfg.input_scheme = engine.available_schemes().first().copied().unwrap_or(InputScheme::Tiger);
            }
            cfg
        }

        pub fn new(engine: Arc<Engine>) -> Self {
            Self::new_with_metadata(engine, DecodeConfig::default(), None, None)
        }

        pub fn from_engine_and_dirs(engine: Arc<Engine>, data_dir: PathBuf, user_dir: PathBuf) -> Self {
            let default_config = Self::clamp_config_scheme(&engine, load_persisted_config(&user_dir));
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
            let default_config = Self::clamp_config_scheme(&engine, default_config);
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
                full_cache_pool: Mutex::new(FullCachePool::default()),
                stats: AsyncHostStatsAtomic::default(),
                #[cfg(test)]
                test_worker_delay_ms: AtomicU64::new(0),
                #[cfg(test)]
                test_post_commit_hook: RwLock::new(None),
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
        pub fn stats(&self) -> AsyncHostStats { self.shared.stats.snapshot() }

        #[cfg(test)]
        pub(crate) fn full_cache_pool_len(&self) -> usize {
            lock_unpoison(&self.shared.full_cache_pool).slot_count()
        }

        #[cfg(test)]
        pub(crate) fn set_test_worker_delay_ms(&self, ms: u64) {
            self.shared.test_worker_delay_ms.store(ms, Ordering::Release);
        }

        #[cfg(test)]
        pub(crate) fn set_test_post_commit_hook(&self, hook: Option<Arc<dyn Fn() + Send + Sync>>) {
            *write_unpoison(&self.shared.test_post_commit_hook) = hook;
        }

        #[cfg(test)]
        pub(crate) fn wait_until_in_flight(&self, session_id: u64, target_gen: Option<u64>, timeout: std::time::Duration) -> bool {
            let Some(entry) = self.get_entry(session_id) else { return false };
            let deadline = std::time::Instant::now() + timeout;
            loop {
                let matched = {
                    let slot = lock_unpoison(&entry.full_slot.0);
                    slot.in_flight.is_some_and(|m| target_gen.is_none_or(|g| m.target_key_gen == g))
                };
                if matched {
                    return true;
                }
                if std::time::Instant::now() >= deadline {
                    return false;
                }
                thread::yield_now();
            }
        }

        #[cfg(test)]
        pub(crate) fn session_has_private_decode_neural_scratch(&self, session_id: u64) -> bool {
            let Some(entry) = self.get_entry(session_id) else { return false };
            let has = lock_unpoison(&entry.session).has_private_decode_neural_scratch();
            has
        }

        #[cfg(test)]
        pub(crate) fn spawn_checked_out_hold_for_test(&self, session_id: u64, hold: std::time::Duration) -> thread::JoinHandle<()> {
            let entry = self.get_entry(session_id).expect("session exists");
            {
                let mut slot = lock_unpoison(&entry.full_slot.0);
                while slot.checked_out {
                    slot = entry.full_slot.1.wait(slot).unwrap_or_else(|p| p.into_inner());
                }
                slot.checked_out = true;
            }
            thread::spawn(move || {
                thread::sleep(hold);
                let mut slot = lock_unpoison(&entry.full_slot.0);
                slot.checked_out = false;
                entry.full_slot.1.notify_all();
            })
        }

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
            let my_gen = entry.key_gen.fetch_add(1, Ordering::AcqRel) + 1;
            entry.worker_cancel_gen.fetch_add(1, Ordering::AcqRel);
            self.clear_stale_async_state(session_id, my_gen);
        }

        /// Preempt any in-flight Stage-2 worker on `entry` without touching `stage1_unacked`
        /// (which tracks display acknowledgment in session-application order under `entry.session`).
        fn preempt_preserving_polled(&self, session_id: u64, entry: &SessionEntry) {
            let my_gen = entry.key_gen.fetch_add(1, Ordering::AcqRel) + 1;
            entry.worker_cancel_gen.fetch_add(1, Ordering::AcqRel);
            self.clear_stale_async_state(session_id, my_gen);
        }

        fn mark_session_destroyed(&self, session_id: u64, entry: &SessionEntry) {
            entry.destroyed.store(true, Ordering::Release);
            entry.key_gen.fetch_add(1, Ordering::AcqRel);
            entry.worker_cancel_gen.fetch_add(1, Ordering::AcqRel);
            self.purge_session_async_state(session_id);
            lock_unpoison(&self.shared.full_cache_pool).remove(session_id);
        }

        /// Wait for any cancelled in-flight worker on `entry` to release `full_slot`, then reset
        /// `session_id`'s pooled `IncrementalDecodeCache` without ever nesting locks.
        fn reset_pooled_full_cache(&self, session_id: u64, entry: &SessionEntry, drop_all: bool) {
            struct SlotReleaseGuard<'a>(&'a (Mutex<FullDecodeSlot>, Condvar));
            impl Drop for SlotReleaseGuard<'_> {
                fn drop(&mut self) {
                    let mut slot = lock_unpoison(&self.0.0);
                    slot.checked_out = false;
                    self.0.1.notify_all();
                }
            }
            {
                let (lock, cvar) = &entry.full_slot;
                let mut slot = lock_unpoison(lock);
                while slot.checked_out {
                    slot = cvar.wait(slot).unwrap_or_else(|p| p.into_inner());
                }
                slot.checked_out = true;
                slot.joined_output = None;
            }
            let _release = SlotReleaseGuard(&entry.full_slot);
            lock_unpoison(&self.shared.full_cache_pool).reset(session_id, drop_all);
        }

        fn apply_session_config(
            &self,
            session_id: u64,
            entry: &SessionEntry,
            engine: &Engine,
            config: DecodeConfig,
        ) -> SessionSnapshot {
            let use_pooled = engine.has_neural() && lock_unpoison(&entry.session).has_preedit();
            if !use_pooled {
                self.reset_pooled_full_cache(session_id, entry, false);
                let mut session = lock_unpoison(&entry.session);
                let snap = session.set_config_with_external_full_cache(engine, config, None);
                entry.stage1_unacked.store(false, Ordering::Release);
                return snap;
            }
            {
                let (lock, cvar) = &entry.full_slot;
                let mut slot = lock_unpoison(lock);
                while slot.checked_out {
                    slot = cvar.wait(slot).unwrap_or_else(|p| p.into_inner());
                }
                slot.checked_out = true;
                slot.joined_output = None;
            }
            let (mut guard, _) = FullCacheGuard::checkout(&self.shared, entry, session_id, false);
            let snap = {
                let mut session = lock_unpoison(&entry.session);
                let snap = session.set_config_with_external_full_cache(
                    engine,
                    config,
                    Some(guard.cache_mut()),
                );
                entry.stage1_unacked.store(false, Ordering::Release);
                snap
            };
            drop(guard);
            snap
        }

        fn apply_default_config_inner(&self, config: DecodeConfig, persist: bool) -> Result<DecodeConfig, String> {
            let engine = self.engine();
            if !engine.has_scheme(config.input_scheme) {
                return Err(format!(
                    "Input scheme '{}' is not available in the loaded engine",
                    config.input_scheme.as_str()
                ));
            }
            if persist {
                if let Some(udir) = self.shared.user_dir.as_deref() {
                    save_persisted_config(udir, &config)?;
                }
            }
            *write_unpoison(&self.shared.default_config) = config.clone();
            engine.set_enabled_packs(&config.enabled_packs);
            for (session_id, entry) in self.all_entries() {
                self.preempt_and_mark_polled(session_id, &entry);
                let _ = self.apply_session_config(session_id, &entry, &engine, config.clone());
            }
            Ok(config)
        }

        pub fn update_default_config(&self, config: DecodeConfig) -> Result<DecodeConfig, String> {
            self.apply_default_config_inner(config, true)
        }

        pub fn set_default_config_in_memory(&self, config: DecodeConfig) -> Result<DecodeConfig, String> {
            self.apply_default_config_inner(config, false)
        }

        pub fn reload_engine(&self) -> Result<EngineStats, String> {
            self.engine().flush_user_store();
            let data_dir = self.shared.data_dir.as_deref()
                .ok_or_else(|| "Cannot reload an in-memory Engine without a configured data_dir".to_string())?;
            let user_dir = self.shared.user_dir.as_deref();
            let new_engine = Arc::new(Engine::load_from_dir_with_user_dir(data_dir, user_dir)?);
            let persisted_cfg = user_dir
                .filter(|udir| udir.join("config.json").is_file())
                .map(|udir| Self::clamp_config_scheme(&new_engine, load_persisted_config(udir)));
            let clamped_existing = {
                let cur = self.default_config();
                (!new_engine.has_scheme(cur.input_scheme)).then(|| Self::clamp_config_scheme(&new_engine, cur))
            };
            let new_config = persisted_cfg.or(clamped_existing);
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
                self.reset_pooled_full_cache(session_id, &entry, true);
                if let Some(cfg) = &new_config {
                    let _ = self.apply_session_config(session_id, &entry, &new_engine, cfg.clone());
                } else {
                    let mut session = lock_unpoison(&entry.session);
                    session.invalidate_decode_cache();
                    entry.stage1_unacked.store(false, Ordering::Release);
                }
            }
            Ok(new_stats)
        }

        fn preempt_all_sessions(&self) {
            for (session_id, entry) in self.all_entries() {
                self.preempt_preserving_polled(session_id, &entry);
            }
        }

        pub fn pin_candidate_at(
            &self,
            scheme: InputScheme,
            code: &str,
            surface: &str,
            pin_slot: u8,
        ) -> Result<CandidateOverrideEntry, String> {
            let entry = self.engine().pin_candidate_at(scheme, code, surface, pin_slot)?;
            self.preempt_all_sessions();
            Ok(entry)
        }

        pub fn unpin_candidate(
            &self,
            scheme: InputScheme,
            code: &str,
            surface: &str,
        ) -> Result<bool, String> {
            let removed = self.engine().unpin_candidate(scheme, code, surface)?;
            if removed {
                self.preempt_all_sessions();
            }
            Ok(removed)
        }

        pub fn hide_candidate(
            &self,
            scheme: InputScheme,
            code: Option<&str>,
            surface: &str,
        ) -> Result<CandidateOverrideEntry, String> {
            let entry = self.engine().hide_candidate(scheme, code, surface)?;
            self.preempt_all_sessions();
            Ok(entry)
        }

        pub fn unhide_candidate(
            &self,
            scheme: InputScheme,
            code: Option<&str>,
            surface: &str,
        ) -> Result<bool, String> {
            let removed = self.engine().unhide_candidate(scheme, code, surface)?;
            if removed {
                self.preempt_all_sessions();
            }
            Ok(removed)
        }

        pub fn list_candidate_overrides(&self, scheme: Option<InputScheme>) -> Vec<CandidateOverrideEntry> {
            self.engine().list_candidate_overrides(scheme)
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
            let engine = self.engine();
            let config = Self::clamp_config_scheme(&engine, config);
            let entry = Arc::new(SessionEntry {
                session: Mutex::new(Session::new(config)),
                key_gen: Arc::new(AtomicU64::new(0)),
                worker_cancel_gen: Arc::new(AtomicU64::new(0)),
                stage1_unacked: AtomicBool::new(false),
                last_delivered_refined_gen: AtomicU64::new(0),
                destroyed: AtomicBool::new(false),
                full_slot: (Mutex::new(FullDecodeSlot::default()), Condvar::new()),
            });
            let (id, evicted) = lock_unpoison(&self.shared.sessions).insert(entry);
            if let Some((evicted_id, evicted_entry)) = evicted {
                self.mark_session_destroyed(evicted_id, &evicted_entry);
            }
            id
        }

        pub fn destroy_session(&self, session_id: u64) -> bool {
            if let Some(entry) = lock_unpoison(&self.shared.sessions).remove(session_id) {
                self.mark_session_destroyed(session_id, &entry);
                true
            } else {
                false
            }
        }

        pub fn sync_context(&self, session_id: u64, surrounding_left: &str) -> bool {
            let Some(entry) = self.touch_entry(session_id) else { return false };
            let changed = {
                let mut session = lock_unpoison(&entry.session);
                let changed = session.sync_context_inner(surrounding_left);
                if !session.has_preedit() {
                    entry.stage1_unacked.store(false, Ordering::Release);
                }
                changed
            };
            if changed {
                self.preempt_preserving_polled(session_id, &entry);
            }
            true
        }

        pub fn note_passthrough_char(&self, session_id: u64, ch: char) -> bool {
            let Some(entry) = self.touch_entry(session_id) else { return false };
            let changed = {
                let mut session = lock_unpoison(&entry.session);
                let changed = session.note_passthrough_char_inner(ch);
                if !session.has_preedit() {
                    entry.stage1_unacked.store(false, Ordering::Release);
                }
                changed
            };
            if changed {
                self.preempt_preserving_polled(session_id, &entry);
            }
            true
        }

        pub fn note_host_prev_char(&self, session_id: u64, prev: char) -> bool {
            if !(prev.is_ascii_alphanumeric() || matches!(prev, '_' | '/' | ':' | '.')) {
                return self.has_session(session_id);
            }
            let Some(entry) = self.touch_entry(session_id) else { return false };
            let changed = {
                let mut session = lock_unpoison(&entry.session);
                let changed = session.note_host_prev_char_inner(prev);
                if !session.has_preedit() {
                    entry.stage1_unacked.store(false, Ordering::Release);
                }
                changed
            };
            if changed {
                self.preempt_preserving_polled(session_id, &entry);
            }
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
            let config = Self::clamp_config_scheme(&engine, config);
            let snap = self.apply_session_config(session_id, &entry, &engine, config);
            Some(snap)
        }

        pub fn reset_session(&self, session_id: u64, clear_history: bool) -> Option<SessionSnapshot> {
            let entry = self.touch_entry(session_id)?;
            self.preempt_and_mark_polled(session_id, &entry);
            self.reset_pooled_full_cache(session_id, &entry, clear_history);
            let engine = self.engine();
            let mut session = lock_unpoison(&entry.session);
            let snap = session.reset(clear_history, &engine);
            entry.stage1_unacked.store(false, Ordering::Release);
            Some(snap)
        }

        pub fn snapshot(&self, session_id: u64) -> Option<SessionSnapshot> {
            let entry = self.get_entry(session_id)?;
            let engine = self.engine();
            let mut session = lock_unpoison(&entry.session);
            let (snap, acked_normal) = session.snapshot_and_ack_display(&engine);
            if acked_normal {
                entry.stage1_unacked.store(false, Ordering::Release);
            }
            Some(snap)
        }

        pub fn is_in_amend_mode(&self, session_id: u64) -> bool {
            let Some(entry) = self.get_entry(session_id) else {
                return false;
            };
            let in_amend = lock_unpoison(&entry.session).in_amend_mode();
            in_amend
        }

        #[cfg(test)]
        pub(super) fn debug_stage1_unacked(&self, session_id: u64) -> bool {
            let entry = self.get_entry(session_id).unwrap();
            let _session = lock_unpoison(&entry.session);
            entry.stage1_unacked.load(Ordering::Acquire)
        }

        #[cfg(test)]
        pub(super) fn debug_reserve_in_flight_gen(&self, session_id: u64) -> u64 {
            let entry = self.get_entry(session_id).unwrap();
            entry.key_gen.fetch_add(1, Ordering::AcqRel) + 1
        }

        #[cfg(test)]
        pub(super) fn debug_finish_reserved_fast_key(
            &self,
            session_id: u64,
            _reserved_gen: u64,
            action: KeyAction,
        ) -> SessionSnapshot {
            let entry = self.get_entry(session_id).unwrap();
            let engine = self.engine();
            let mut session = lock_unpoison(&entry.session);
            let saw_stage1 = entry.stage1_unacked.load(Ordering::Acquire);
            let snap = session.process_key_with_external_full_cache(
                &engine, action, false, None, None, true, saw_stage1, None,
            );
            entry.stage1_unacked.store(snap.neural_pending, Ordering::Release);
            snap
        }

        pub fn process_key(&self, session_id: u64, action: KeyAction, secure_input: bool) -> Option<SessionSnapshot> {
            self.dispatch_key(session_id, action, secure_input, false)
        }

        pub fn process_key_fast(&self, session_id: u64, action: KeyAction, secure_input: bool) -> Option<SessionSnapshot> {
            self.dispatch_key(session_id, action, secure_input, true)
        }

        fn enqueue_worker(&self, session_id: u64, entry: &SessionEntry, my_key_gen: u64) {
            if entry.key_gen.load(Ordering::Acquire) == my_key_gen {
                let (lock, cvar) = &self.shared.queue;
                let mut q = lock_unpoison(lock);
                if !q.shutdown
                    && entry.key_gen.load(Ordering::Acquire) == my_key_gen
                    && q.pending.get(&session_id).copied().unwrap_or(0) < my_key_gen
                {
                    q.pending.insert(session_id, my_key_gen);
                    cvar.notify_one();
                }
            }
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
                let my_gen = entry.key_gen.fetch_add(1, Ordering::SeqCst) + 1;
                entry.worker_cancel_gen.fetch_add(1, Ordering::SeqCst);
                self.clear_stale_async_state(session_id, my_gen);
                let mut session = lock_unpoison(&entry.session);
                let snap = session.process_key_with_options(&engine, action, true, None, None, false);
                return Some(snap);
            }

            // When no neural reranker is mounted (pure 3-gram or pure 5-gram), all keys execute
            // synchronously on `Session.decode_cache`; keep commits on the same cache so Space
            // hits the last keystroke's exact decode cache (~50 us) instead of a cold pooled slot.
            if !engine.has_neural() {
                let my_gen = entry.key_gen.fetch_add(1, Ordering::AcqRel) + 1;
                entry.worker_cancel_gen.fetch_add(1, Ordering::AcqRel);
                self.clear_stale_async_state(session_id, my_gen);
                let live_arc = lock_unpoison(&self.shared.live_context).snapshot_arc();
                let mut session = lock_unpoison(&entry.session);
                let saw_stage1 = entry.stage1_unacked.load(Ordering::Acquire);
                let snap = session.process_key_with_external_full_cache(
                    &engine,
                    action,
                    false,
                    live_arc.as_deref(),
                    None,
                    false,
                    saw_stage1,
                    None,
                );
                entry.stage1_unacked.store(false, Ordering::Release);
                return Some(snap);
            }

            // 1. Sample WYSIWYG state & perform O(1) read-only probe (< 0.5 us) before touching full_slot.
            let cur_key_gen = entry.key_gen.load(Ordering::Acquire);
            let (needs_unchanged, was_in_amend, probe_rev, eng_revs) = {
                let session = lock_unpoison(&entry.session);
                let client_saw_stage1_only = entry.stage1_unacked.load(Ordering::Acquire);
                (
                    session.action_needs_unchanged_full_decode(&action, client_saw_stage1_only),
                    session.in_amend_mode(),
                    session.revision(),
                    session.engine_revisions(&engine),
                )
            };

            // 2. Path A: Commit / paging actions operating on the unchanged current preedit buffer.
            if needs_unchanged {
                let (live_arc, cur_live_ver) = lock_unpoison(&self.shared.live_context).snapshot_with_version();
                let (my_key_gen, joined_output, was_in_flight_takeover) = {
                    let (lock, cvar) = &entry.full_slot;
                    let mut slot = lock_unpoison(lock);
                    let can_join = entry.key_gen.load(Ordering::Acquire) == cur_key_gen
                        && slot.in_flight.is_some_and(|meta| {
                            meta.target_key_gen == cur_key_gen
                                && meta.engine_revs == eng_revs
                                && meta.live_ver == cur_live_ver
                        });
                    if can_join {
                        // A1: Same-generation exact Join — do NOT bump worker_cancel_gen!
                        slot.join_waiters += 1;
                        while slot.in_flight.is_some() {
                            slot = cvar.wait(slot).unwrap_or_else(|p| p.into_inner());
                        }
                        slot.join_waiters -= 1;
                        let joined = slot.joined_output.take();
                        while slot.checked_out {
                            slot = cvar.wait(slot).unwrap_or_else(|p| p.into_inner());
                        }
                        slot.checked_out = true;
                        let my_gen = entry.key_gen.fetch_add(1, Ordering::AcqRel) + 1;
                        entry.worker_cancel_gen.fetch_add(1, Ordering::AcqRel);
                        (my_gen, joined, false)
                    } else {
                        // A2: Cross-generation hot-cache takeover or idle worker.
                        let was_in_flight = slot.in_flight.is_some() || slot.checked_out;
                        let my_gen = entry.key_gen.fetch_add(1, Ordering::AcqRel) + 1;
                        entry.worker_cancel_gen.fetch_add(1, Ordering::AcqRel);
                        while slot.checked_out {
                            slot = cvar.wait(slot).unwrap_or_else(|p| p.into_inner());
                        }
                        slot.checked_out = true;
                        slot.joined_output = None;
                        (my_gen, None, was_in_flight)
                    }
                };

                let (mut guard, pool_hit) = FullCacheGuard::checkout(&self.shared, &entry, session_id, false);
                self.clear_stale_async_state(session_id, my_key_gen);

                let (snapshot, used_join, had_refined_before) = {
                    let mut session = lock_unpoison(&entry.session);
                    let saw_stage1_now = entry.stage1_unacked.load(Ordering::Acquire);
                    let had_refined = session.has_refined_exact_cache();
                    let injected = match joined_output {
                        Some(out) => session.inject_joined_exact_cache(out, probe_rev, &engine),
                        None => false,
                    };
                    let snap = session.process_key_with_external_full_cache(
                        &engine,
                        action,
                        false,
                        live_arc.as_deref(),
                        None,
                        false,
                        saw_stage1_now,
                        Some(guard.cache_mut()),
                    );
                    entry.stage1_unacked.store(false, Ordering::Release);
                    (snap, injected, had_refined)
                };
                if used_join {
                    self.shared.stats.join_hits.fetch_add(1, Ordering::Relaxed);
                } else if was_in_flight_takeover || (pool_hit && !had_refined_before) {
                    self.shared.stats.takeover_hits.fetch_add(1, Ordering::Relaxed);
                }
                drop(guard);
                return Some(snapshot);
            }

            // 3. Path B: Typing / editing actions.
            let is_printable_char = matches!(
                action,
                KeyAction::Char { ch } if !matches!(ch, '\u{001b}' | '\u{0008}' | '⌫' | ' ' | '\n')
            );
            if defer_neural && is_printable_char {
                let my_key_gen = entry.key_gen.fetch_add(1, Ordering::AcqRel) + 1;
                self.clear_stale_async_state(session_id, my_key_gen);
                let (live_arc, cur_live_ver) = lock_unpoison(&self.shared.live_context).snapshot_with_version();

                let (snapshot, is_single_incomplete_tail, disallow_odd_exempt, post_eng_revs) = {
                    let mut session = lock_unpoison(&entry.session);
                    let saw_stage1 = entry.stage1_unacked.load(Ordering::Acquire);
                    let snap = session.process_key_with_external_full_cache(
                        &engine,
                        action,
                        false,
                        live_arc.as_deref(),
                        None,
                        true,
                        saw_stage1,
                        None,
                    );
                    entry.stage1_unacked.store(snap.neural_pending, Ordering::Release);
                    let disallow = was_in_amend || session.in_amend_mode() || session.has_pending_aux2_resolve();
                    (
                        snap,
                        session.last_span_is_single_incomplete_tail(),
                        disallow,
                        session.engine_revisions(&engine),
                    )
                };

                // Odd-key IncompleteTail exemption (4 conditions + !amend_mode guard):
                // keep prior even-key KV warming alive during normal typing, never during amend transitions.
                let exempted = if !disallow_odd_exempt
                    && snapshot.neural_pending
                    && snapshot.committed.is_none()
                    && is_single_incomplete_tail
                {
                    let slot = lock_unpoison(&entry.full_slot.0);
                    slot.in_flight.is_some_and(|meta| {
                        meta.target_key_gen.saturating_add(1) == my_key_gen
                            && meta.engine_revs == post_eng_revs
                            && meta.live_ver == cur_live_ver
                    })
                } else {
                    false
                };

                if exempted {
                    self.shared.stats.odd_key_exemptions.fetch_add(1, Ordering::Relaxed);
                } else {
                    entry.worker_cancel_gen.fetch_add(1, Ordering::AcqRel);
                }

                if snapshot.neural_pending {
                    self.enqueue_worker(session_id, &entry, my_key_gen);
                }
                return Some(snapshot);
            }

            // Other editing actions (`Backspace`/`Escape`/`Enter`/idle `Space`/non-deferred `process_key`).
            let my_key_gen = entry.key_gen.fetch_add(1, Ordering::AcqRel) + 1;
            let my_cancel_gen = entry.worker_cancel_gen.fetch_add(1, Ordering::AcqRel) + 1;
            self.clear_stale_async_state(session_id, my_key_gen);
            let live_arc = lock_unpoison(&self.shared.live_context).snapshot_arc();

            if !defer_neural {
                {
                    let (lock, cvar) = &entry.full_slot;
                    let mut slot = lock_unpoison(lock);
                    while slot.checked_out {
                        slot = cvar.wait(slot).unwrap_or_else(|p| p.into_inner());
                    }
                    slot.checked_out = true;
                    slot.joined_output = None;
                }
                let (mut guard, _) = FullCacheGuard::checkout(&self.shared, &entry, session_id, false);
                let cancel_token = Some(NeuralCancelToken::new(&entry.worker_cancel_gen, my_cancel_gen));
                let snapshot = {
                    let mut session = lock_unpoison(&entry.session);
                    let saw_stage1 = entry.stage1_unacked.load(Ordering::Acquire);
                    let snap = session.process_key_with_external_full_cache(
                        &engine,
                        action,
                        false,
                        live_arc.as_deref(),
                        cancel_token,
                        false,
                        saw_stage1,
                        Some(guard.cache_mut()),
                    );
                    entry.stage1_unacked.store(false, Ordering::Release);
                    snap
                };
                drop(guard);
                return Some(snapshot);
            }

            let cancel_token = Some(NeuralCancelToken::new(&entry.worker_cancel_gen, my_cancel_gen));
            let snapshot = {
                let mut session = lock_unpoison(&entry.session);
                let saw_stage1 = entry.stage1_unacked.load(Ordering::Acquire);
                let snap = session.process_key_with_external_full_cache(
                    &engine,
                    action,
                    false,
                    live_arc.as_deref(),
                    cancel_token,
                    true,
                    saw_stage1,
                    None,
                );
                entry.stage1_unacked.store(snap.neural_pending, Ordering::Release);
                snap
            };
            if snapshot.neural_pending {
                self.enqueue_worker(session_id, &entry, my_key_gen);
            }
            Some(snapshot)
        }

        fn take_ready_refined(
            &self,
            entry: &Arc<SessionEntry>,
            session_id: u64,
            after_revision: u64,
        ) -> Option<(u64, SessionSnapshot)> {
            let cur_gen = entry.key_gen.load(Ordering::Acquire);
            let cur_engine = self.engine();
            let out = {
                let mut ready = lock_unpoison(&self.shared.refined_ready);
                let &(snap_gen, snap_revs, ref snap) = ready.get(&session_id)?;
                let cur_revs = (
                    effective_store_scoring_revision(&cur_engine.store, snap.config.enable_user_learning),
                    cur_engine.packs.revision(),
                    cur_engine.engine_revision(),
                );
                if snap_gen != cur_gen || snap_revs != cur_revs {
                    ready.remove(&session_id);
                    return None;
                }
                (after_revision == 0 || snap.revision >= after_revision)
                    .then(|| ready.remove(&session_id))
                    .flatten()
            };
            out.map(|(snap_gen, _, snap)| (snap_gen, snap))
        }

        /// Poll a ready Stage-2 refined snapshot and immediately acknowledge display (suitable for
        /// synchronous in-process UI hosts like Windows/Android).
        pub fn poll_refined(&self, session_id: u64, after_revision: u64) -> Option<SessionSnapshot> {
            let entry = self.get_entry(session_id)?;
            let (snap_gen, snap) = self.take_ready_refined(&entry, session_id, after_revision)?;
            let mut session = lock_unpoison(&entry.session);
            if entry.key_gen.load(Ordering::Acquire) != snap_gen || session.revision() != snap.revision {
                return None;
            }
            entry.last_delivered_refined_gen.store(snap_gen, Ordering::Release);
            session.acknowledge_refined_display(snap.revision);
            entry.stage1_unacked.store(false, Ordering::Release);
            Some(snap)
        }

        /// Poll a ready Stage-2 refined snapshot WITHOUT mutating session amend/Stage-1 display
        /// state until the remote client confirms rendering it via `ack_refined(session_id, rev)`
        /// (eliminates HTTP transport-vs-keystroke races where a delayed Layer-2 hold would reject
        /// continuation keys typed while the poll response is still in flight).
        pub fn poll_refined_unacked(&self, session_id: u64, after_revision: u64) -> Option<SessionSnapshot> {
            let entry = self.get_entry(session_id)?;
            let (snap_gen, snap) = self.take_ready_refined(&entry, session_id, after_revision)?;
            entry.last_delivered_refined_gen.store(snap_gen, Ordering::Release);
            Some(snap)
        }

        /// Acknowledge that a remote client has rendered the refined snapshot at `revision`,
        /// promoting any deferred Layer-2 hold and clearing `stage1_unacked` (leaf-lock only).
        pub fn ack_refined(&self, session_id: u64, revision: u64) -> bool {
            let Some(entry) = self.get_entry(session_id) else {
                return false;
            };
            let delivered_gen = entry.last_delivered_refined_gen.load(Ordering::Acquire);
            if delivered_gen == 0 || entry.key_gen.load(Ordering::Acquire) != delivered_gen {
                return false;
            }
            let mut session = lock_unpoison(&entry.session);
            if entry.key_gen.load(Ordering::Acquire) != delivered_gen || session.revision() != revision {
                return false;
            }
            session.acknowledge_refined_display(revision);
            entry.stage1_unacked.store(false, Ordering::Release);
            true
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
            let entries: Vec<Arc<SessionEntry>> = lock_unpoison(&self.shared.sessions)
                .entries
                .values()
                .map(|(e, _)| Arc::clone(e))
                .collect();
            for entry in entries {
                entry.destroyed.store(true, Ordering::Release);
                entry.key_gen.fetch_add(1, Ordering::AcqRel);
                entry.worker_cancel_gen.fetch_add(1, Ordering::AcqRel);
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
            lock_unpoison(&self.shared.full_cache_pool).clear_all();
        }
    }

    fn worker_loop(shared: Arc<AsyncWorkerShared>) {
        crate::neural::run_worker_thread_init();
        loop {
            let (session_id, expected_key_gen) = {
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
            let expected_cancel_gen = entry.worker_cancel_gen.load(Ordering::Acquire);
            if entry.destroyed.load(Ordering::Acquire) || entry.key_gen.load(Ordering::Acquire) != expected_key_gen {
                continue;
            }

            let engine = Arc::clone(&read_unpoison(&shared.engine));
            let (live_arc, live_ver) = lock_unpoison(&shared.live_context).snapshot_with_version();
            let pending = {
                let mut session = lock_unpoison(&entry.session);
                let still_fresh = !entry.destroyed.load(Ordering::Acquire)
                    && entry.key_gen.load(Ordering::Acquire) == expected_key_gen
                    && entry.worker_cancel_gen.load(Ordering::Acquire) == expected_cancel_gen;
                still_fresh.then(|| session.capture_pending_neural_input(&engine)).flatten()
            };
            let Some(pending) = pending else { continue };
            let eng_revs = pending.engine_revisions();
            // R-B5: Preserve the exact revision tuple captured BEFORE decoding throughout
            // publication and `poll_refined()`; never re-sample fresh revisions onto a stale snapshot.
            let captured_revs: EngineRevQuad = ((eng_revs.0, eng_revs.1), eng_revs.2, eng_revs.4);

            let claimed = {
                let (lock, cvar) = &entry.full_slot;
                let mut slot = lock_unpoison(lock);
                // Wait for any departing foreground RAII guard to finish returning `full_cache`
                // instead of dropping this already-dequeued job (fixes P0-1 lost wakeup / hang).
                while slot.checked_out
                    && !entry.destroyed.load(Ordering::Acquire)
                    && entry.key_gen.load(Ordering::Acquire) == expected_key_gen
                    && entry.worker_cancel_gen.load(Ordering::Acquire) == expected_cancel_gen
                {
                    slot = cvar.wait(slot).unwrap_or_else(|p| p.into_inner());
                }
                if slot.checked_out
                    || entry.destroyed.load(Ordering::Acquire)
                    || entry.key_gen.load(Ordering::Acquire) != expected_key_gen
                    || entry.worker_cancel_gen.load(Ordering::Acquire) != expected_cancel_gen
                {
                    false
                } else {
                    slot.checked_out = true;
                    slot.in_flight = Some(InFlightMeta {
                        target_key_gen: expected_key_gen,
                        engine_revs: eng_revs,
                        live_ver,
                    });
                    slot.joined_output = None;
                    true
                }
            };
            if !claimed {
                continue;
            }

            let (mut guard, _) = FullCacheGuard::checkout(&shared, &entry, session_id, true);
            let cancel_token = NeuralCancelToken::new(&entry.worker_cancel_gen, expected_cancel_gen);
            #[cfg(test)]
            {
                let delay_ms = shared.test_worker_delay_ms.load(Ordering::Acquire);
                if delay_ms > 0 {
                    let end = std::time::Instant::now() + std::time::Duration::from_millis(delay_ms);
                    while std::time::Instant::now() < end && !cancel_token.is_cancelled() {
                        thread::sleep(std::time::Duration::from_millis(1));
                    }
                }
            }
            let output = pending.decode(&engine, live_arc.as_deref(), cancel_token, guard.cache_mut());
            let Some(output) = guard.finish_worker(expected_key_gen, output) else {
                continue;
            };

            // If key_gen advanced (e.g. odd-key exemption allowed this even-key decode to finish
            // warming KV in FullCachePool), skip committing stale UI output.
            if entry.destroyed.load(Ordering::Acquire) || entry.key_gen.load(Ordering::Acquire) != expected_key_gen {
                continue;
            }

            let mut output = Some(output);
            let current_engine = Arc::clone(&read_unpoison(&shared.engine));
            let key_gen_token = NeuralCancelToken::new(&entry.key_gen, expected_key_gen);
            let refined = lock_unpoison(&entry.session).commit_refined_neural_output(
                &current_engine,
                &mut output,
                key_gen_token,
            );

            let Some(snapshot) = refined else { continue };
            #[cfg(test)]
            if let Some(hook) = read_unpoison(&shared.test_post_commit_hook).clone() {
                hook();
            }
            if entry.key_gen.load(Ordering::Acquire) != expected_key_gen {
                continue;
            }
            if !lock_unpoison(&shared.sessions).get(session_id).is_some_and(|ex| Arc::ptr_eq(ex, &entry)) {
                continue;
            }
            let check_engine = Arc::clone(&read_unpoison(&shared.engine));
            let live_revs = (
                effective_store_scoring_revision(&check_engine.store, snapshot.config.enable_user_learning),
                check_engine.packs.revision(),
                check_engine.engine_revision(),
            );
            if live_revs != captured_revs {
                continue;
            }
            let rev = snapshot.revision;
            let published = {
                let mut ready = lock_unpoison(&shared.refined_ready);
                (entry.key_gen.load(Ordering::Acquire) == expected_key_gen)
                    .then(|| ready.insert(session_id, (expected_key_gen, captured_revs, snapshot)))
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
pub use async_host::{AsyncEngineHost, AsyncHostStats};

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

        // Selecting page-0 #1 while Stage-2 is still pending must commit authoritative Stage-2
        // top-1 ("写仅") just like Space, with zero spurious habit recording.
        host.reset_session(sid, true).unwrap();
        fast_type(&host, sid, "wfjr");
        let c_s1_1 = host.process_key_fast(sid, KeyAction::SelectCandidate { index: 1 }, false).unwrap();
        assert!(!c_s1_1.neural_pending && c_s1_1.committed.as_deref() == Some("写仅"));
        assert_eq!(host.engine().user_store_summary().habit_count, 0);

        // Deterministic A1 Join on SelectCandidate(1) and digit '1' while worker is in-flight:
        // joins same-gen Stage-2, suppresses duplicate on_refined callback, and records zero habits.
        let host_join = Arc::new(AsyncEngineHost::new(neural_flip_engine()));
        host_join.set_test_worker_delay_ms(40);
        let cb_count = Arc::new(AtomicU64::new(0));
        let cb_count_ref = Arc::clone(&cb_count);
        host_join.set_refined_callback(Some(Arc::new(move |_, _| {
            cb_count_ref.fetch_add(1, Ordering::AcqRel);
        })));
        let sid_join = host_join.create_session(DecodeConfig { enable_user_learning: true, ..DecodeConfig::default() });
        let fast1 = fast_type(&host_join, sid_join, "wfjr");
        assert!(fast1.neural_pending && fast1.candidates[0].text == "写人");
        assert!(host_join.wait_until_in_flight(sid_join, Some(4), Duration::from_secs(2)));
        let c_join1 = host_join.process_key_fast(sid_join, KeyAction::SelectCandidate { index: 1 }, false).unwrap();
        assert!(!c_join1.neural_pending && c_join1.committed.as_deref() == Some("写仅"));
        assert_eq!(host_join.engine().user_store_summary().habit_count, 0);
        let joins_after_sel1 = host_join.stats().join_hits;
        assert!(joins_after_sel1 >= 1, "expected A1 Join hit on SelectCandidate(1), stats={:?}", host_join.stats());
        thread::sleep(Duration::from_millis(60));
        assert_eq!(cb_count.load(Ordering::Acquire), 0, "joined SelectCandidate(1) must suppress duplicate on_refined");
        assert!(host_join.poll_refined(sid_join, 0).is_none());

        // Digit '1' while Stage-2 is in-flight routes through Path A -> handle_select_candidate(1) -> A1 Join.
        let sid_join2 = host_join.create_session(DecodeConfig { enable_user_learning: true, ..DecodeConfig::default() });
        let fast2 = fast_type(&host_join, sid_join2, "wfjr");
        assert!(fast2.neural_pending && fast2.candidates[0].text == "写人");
        assert!(host_join.wait_until_in_flight(sid_join2, Some(4), Duration::from_secs(2)));
        let c_digit1 = host_join.process_key_fast(sid_join2, KeyAction::Char { ch: '1' }, false).unwrap();
        assert!(!c_digit1.neural_pending && c_digit1.committed.as_deref() == Some("写仅"));
        assert_eq!(host_join.engine().user_store_summary().habit_count, 0);
        assert!(host_join.stats().join_hits > joins_after_sel1, "expected A1 Join hit on pending digit '1'");

        // Direct Session with page_index > 0 and client_saw_stage1_only == true must preserve
        // Stage-1 WYSIWYG pinning even when index == 1 (page 2 #1 shows Stage-1 "写仅", whereas
        // Stage-2 page 2 #1 is "写人").
        let eng_paged = neural_flip_engine();
        let mut sess_paged = Session::new(DecodeConfig { enable_user_learning: true, page_size: 1, ..DecodeConfig::default() });
        for ch in ['w', 'f', 'j', 'r'] {
            let s = sess_paged.process_key_with_displayed_stage1_options(&eng_paged, KeyAction::Char { ch }, false, None, None, true, true);
            assert!(s.neural_pending);
        }
        let page1_s1 = sess_paged.process_key_with_displayed_stage1_options(&eng_paged, KeyAction::PageNext, false, None, None, true, true);
        assert_eq!((page1_s1.page_index, page1_s1.candidates[0].text.as_str()), (1, "写仅"));
        let sel_page1_1 = sess_paged.process_key_with_displayed_stage1_options(
            &eng_paged, KeyAction::SelectCandidate { index: 1 }, false, None, None, false, true,
        );
        assert_eq!(sel_page1_1.committed.as_deref(), Some("写仅"));
        assert_eq!(eng_paged.user_store_summary().habit_count, 0);

        host.reset_session(sid, true).unwrap();
        let refined = wait_for_refined(&host, sid, fast_type(&host, sid, "wfjr").revision);
        assert_eq!((refined.candidates[0].text.as_str(), refined.candidates[1].text.as_str()), ("写仅", "写人"));
        assert_eq!(host.process_key_fast(sid, KeyAction::SelectCandidate { index: 2 }, false).unwrap().committed.as_deref(), Some("写人"));
        let sum = host.engine().user_store_summary();
        assert!(sum.habit_count + sum.personal_entity_count > 0);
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
            enable_user_learning: false, page_size: 1, ..DecodeConfig::default()
        });
        let refined = wait_for_refined(&host, sid, fast_type(&host, sid, "wfwfwfwfwfjr").revision);
        assert!(!refined.neural_pending && refined.candidates[0].text == "写写写写写仅");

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

    #[test]
    fn test_phase2a_same_gen_space_join_and_no_duplicate_on_refined() {
        let host = Arc::new(AsyncEngineHost::new(neural_flip_engine()));
        host.set_test_worker_delay_ms(40);
        let cb_count = Arc::new(AtomicU64::new(0));
        let cb_count_ref = Arc::clone(&cb_count);
        host.set_refined_callback(Some(Arc::new(move |_, _| {
            cb_count_ref.fetch_add(1, Ordering::AcqRel);
        })));

        let sid = host.create_session(DecodeConfig { enable_user_learning: false, ..DecodeConfig::default() });
        let fast = fast_type(&host, sid, "wfjr");
        assert!(fast.neural_pending && fast.candidates[0].text == "写人");

        // Wait until worker is actively computing gen 4, then hit Space -> must Join without cancelling worker.
        assert!(host.wait_until_in_flight(sid, Some(4), Duration::from_secs(2)));
        let committed = host.process_key_fast(sid, KeyAction::Space, false).unwrap();
        assert!(!committed.neural_pending && committed.committed.as_deref() == Some("写仅"));
        assert!(host.stats().join_hits >= 1, "expected same-gen Space Join hit, stats={:?}", host.stats());

        // Worker must NOT have published to refined_ready or fired on_refined for the joined output.
        thread::sleep(Duration::from_millis(60));
        assert_eq!(cb_count.load(Ordering::Acquire), 0, "joined Space commit must suppress duplicate on_refined callback");
        assert!(host.poll_refined(sid, 0).is_none());

        // Changing live_context while worker is in-flight must block stale Join and take over instead.
        let join_before = host.stats().join_hits;
        let _ = fast_type(&host, sid, "wfjr");
        assert!(host.wait_until_in_flight(sid, None, Duration::from_secs(2)));
        host.ingest_live_context_text("测试词条");
        let committed2 = host.process_key_fast(sid, KeyAction::Space, false).unwrap();
        assert!(!committed2.neural_pending && committed2.committed.as_deref() == Some("写仅"));
        assert_eq!(host.stats().join_hits, join_before, "live_context change must prevent stale Join");
        assert!(host.stats().takeover_hits >= 1, "live_context change should fall back to takeover");
    }

    #[test]
    fn test_phase2a_cross_gen_hot_cache_takeover_and_burst_space_commit() {
        let host = AsyncEngineHost::new(neural_flip_engine());
        host.set_test_worker_delay_ms(40);
        let sid = host.create_session(DecodeConfig { enable_user_learning: false, ..DecodeConfig::default() });

        // Type even key "wf" (gen 2), wait for worker in-flight on gen 2.
        let _ = fast_type(&host, sid, "wf");
        assert!(host.wait_until_in_flight(sid, Some(2), Duration::from_secs(2)));
        // Type odd key 'j' (gen 3 -> exempted, so worker stays in-flight on gen 2!).
        let snap_j = host.process_key_fast(sid, KeyAction::Char { ch: 'j' }, false).unwrap();
        assert!(snap_j.neural_pending);
        assert_eq!(host.stats().odd_key_exemptions, 1);

        // Hit Space on gen 3 while worker is still in-flight on gen 2 -> cross-gen preemption & hot-cache takeover!
        let committed_wfj = host.process_key_fast(sid, KeyAction::Space, false).unwrap();
        assert!(!committed_wfj.neural_pending && committed_wfj.committed.is_some());
        assert!(host.stats().takeover_hits >= 1, "expected cross-gen takeover hit, stats={:?}", host.stats());

        // Rapid burst typing + immediate Space across varied worker timings: zero deadlocks, exact Stage-2 output.
        for delay_ms in [0u64, 5, 25, 0, 10] {
            host.set_test_worker_delay_ms(delay_ms);
            host.reset_session(sid, true).unwrap();
            let _ = fast_type(&host, sid, "wfjr");
            let committed = host.process_key_fast(sid, KeyAction::Space, false).unwrap();
            assert_eq!(committed.committed.as_deref(), Some("写仅"));
            assert!(!committed.neural_pending);
        }
    }

    #[test]
    fn test_phase2a_odd_key_incomplete_tail_exemption_both_paths() {
        let host = AsyncEngineHost::new(neural_flip_engine());
        host.set_test_worker_delay_ms(35);
        let sid = host.create_session(DecodeConfig { enable_user_learning: false, ..DecodeConfig::default() });

        // Path 1: Pause on odd key ('j' after "wf") -> worker finishes gen 2 (warming KV, no stale UI),
        // then immediately refines gen 3 so `poll_refined` succeeds!
        let _ = fast_type(&host, sid, "wf");
        assert!(host.wait_until_in_flight(sid, Some(2), Duration::from_secs(2)));
        let snap_odd = host.process_key_fast(sid, KeyAction::Char { ch: 'j' }, false).unwrap();
        assert!(snap_odd.neural_pending && snap_odd.committed.is_none());
        assert_eq!(host.stats().odd_key_exemptions, 1);

        let refined_odd = wait_for_refined(&host, sid, snap_odd.revision);
        assert_eq!(refined_odd.revision, snap_odd.revision);
        assert!(!refined_odd.neural_pending && refined_odd.raw_display == "wfj");

        // Path 2: Continuous typing through odd key ('j' exempted) -> next even key ('r') -> refines to "写仅".
        host.reset_session(sid, true).unwrap();
        let _ = fast_type(&host, sid, "wf");
        assert!(host.wait_until_in_flight(sid, None, Duration::from_secs(2)));
        let snap_odd2 = host.process_key_fast(sid, KeyAction::Char { ch: 'j' }, false).unwrap();
        assert!(snap_odd2.neural_pending);
        assert_eq!(host.stats().odd_key_exemptions, 2);

        let snap_even = host.process_key_fast(sid, KeyAction::Char { ch: 'r' }, false).unwrap();
        assert!(snap_even.neural_pending && snap_even.candidates[0].text == "写人");
        let refined_even = wait_for_refined(&host, sid, snap_even.revision);
        assert_eq!((refined_even.revision, refined_even.candidates[0].text.as_str()), (snap_even.revision, "写仅"));
    }

    #[test]
    fn test_phase2a_multi_session_2slot_lru_pool_concurrency_stress() {
        let host = Arc::new(AsyncEngineHost::new(neural_flip_engine()));
        host.set_test_worker_delay_ms(3);
        let cfg = DecodeConfig { enable_user_learning: false, page_size: 2, ..DecodeConfig::default() };

        let sids: Vec<u64> = (0..6).map(|_| host.create_session(cfg.clone())).collect();
        let mut handles = Vec::new();
        for (idx, &sid) in sids.iter().enumerate() {
            let h = Arc::clone(&host);
            handles.push(thread::spawn(move || {
                for round in 0..12 {
                    let _ = fast_type(&h, sid, "wf");
                    if round % 3 == 0 {
                        thread::sleep(Duration::from_millis(2));
                    }
                    let _ = fast_type(&h, sid, "jr");
                    match (idx + round) % 4 {
                        0 => {
                            let c = h.process_key_fast(sid, KeyAction::Space, false).unwrap();
                            assert_eq!(c.committed.as_deref(), Some("写仅"));
                            assert!(!c.neural_pending);
                        }
                        1 => {
                            let p = h.process_key_fast(sid, KeyAction::PageNext, false).unwrap();
                            assert!(!p.neural_pending);
                            let c = h.process_key_fast(sid, KeyAction::Space, false).unwrap();
                            assert_eq!(c.committed.as_deref(), Some("写仅"));
                        }
                        2 => {
                            let c = h.process_key_fast(sid, KeyAction::Char { ch: '.' }, false).unwrap();
                            assert_eq!(c.committed.as_deref(), Some("写仅。"));
                        }
                        _ => {
                            let _ = h.process_key_fast(sid, KeyAction::Backspace, false).unwrap();
                            let _ = h.reset_session(sid, round % 2 == 0).unwrap();
                        }
                    }
                    assert!(h.full_cache_pool_len() <= 2, "2-slot LRU pool exceeded bound");
                }
            }));
        }

        // Concurrently create and destroy ephemeral sessions to stress eviction & cleanup.
        let h_ephem = Arc::clone(&host);
        let cfg_ephem = cfg.clone();
        handles.push(thread::spawn(move || {
            for _ in 0..16 {
                let e_sid = h_ephem.create_session(cfg_ephem.clone());
                let _ = fast_type(&h_ephem, e_sid, "wfjr");
                let _ = h_ephem.process_key_fast(e_sid, KeyAction::Space, false);
                assert!(h_ephem.destroy_session(e_sid));
                assert!(h_ephem.full_cache_pool_len() <= 2);
            }
        }));

        for handle in handles {
            handle.join().expect("concurrent session worker panicked");
        }
        assert!(host.full_cache_pool_len() <= 2);
        for sid in sids {
            assert!(host.destroy_session(sid));
        }
        // Give the background worker a moment to finish any in-flight cancelled job on destroyed sessions.
        thread::sleep(Duration::from_millis(20));
        assert_eq!(host.full_cache_pool_len(), 0, "destroying all sessions must release all pooled caches");
    }

    #[test]
    fn test_p0_1_worker_loop_waits_for_checked_out_slot_instead_of_dropping_job() {
        let host = AsyncEngineHost::new(neural_flip_engine());
        let sid = host.create_session(DecodeConfig { enable_user_learning: false, ..DecodeConfig::default() });
        // Hold `slot.checked_out = true` across the keystroke enqueue window (simulating a departing
        // foreground RAII guard between session unlock and full_slot release).
        let holder = host.spawn_checked_out_hold_for_test(sid, Duration::from_millis(30));
        let snap = fast_type(&host, sid, "wfjr");
        assert!(snap.neural_pending && snap.candidates[0].text == "写人");
        holder.join().unwrap();

        // Worker must have waited for `checked_out == false` rather than dropping the dequeued job!
        let refined = wait_for_refined(&host, sid, snap.revision);
        assert_eq!(refined.revision, snap.revision);
        assert!(!refined.neural_pending);
        assert_eq!(refined.candidates[0].text, "写仅");
    }

    #[test]
    fn test_p1_3_set_config_and_update_default_config_keep_neural_scratch_pooled() {
        let host = AsyncEngineHost::new(neural_flip_engine());
        let cfg = DecodeConfig { enable_user_learning: false, ..DecodeConfig::default() };
        let sid = host.create_session(cfg.clone());
        let _idle_sid = host.create_session(cfg.clone());
        let _ = fast_type(&host, sid, "wfjr");

        let snap1 = host.set_config(sid, DecodeConfig { page_size: 4, ..cfg.clone() }).unwrap();
        assert_eq!(snap1.candidates[0].text, "写仅");
        assert!(
            !host.session_has_private_decode_neural_scratch(sid),
            "set_config must route neural scratch through pooled FullCacheGuard, not Session.decode_cache"
        );

        let _ = host.update_default_config(DecodeConfig { page_size: 5, ..cfg }).unwrap();
        assert!(
            !host.session_has_private_decode_neural_scratch(sid),
            "update_default_config must not leak private NeuralScratch into Session.decode_cache"
        );
        assert!(host.full_cache_pool_len() <= 2);
    }

    #[test]
    fn test_non_neural_space_commit_uses_session_cache_without_pooling() {
        let engine = Arc::new(Engine::from_parts(ASYNC_TEST_YAML, ASYNC_TEST_EN, ASYNC_TEST_LM).unwrap());
        assert!(!engine.has_neural());
        let host = AsyncEngineHost::new(engine);
        let sid = host.create_session(DecodeConfig { enable_user_learning: false, ..DecodeConfig::default() });
        let snap = fast_type(&host, sid, "wfjr");
        assert!(!snap.neural_pending && snap.candidates[0].text == "写人");
        let commit = host.process_key_fast(sid, KeyAction::Space, false).unwrap();
        assert_eq!(commit.committed.as_deref(), Some("写人"));
        assert_eq!(host.full_cache_pool_len(), 0, "non-neural engine must not allocate pooled full caches");
    }

    #[test]
    fn test_async_host_mohu_zrm_hot_switch_poll_refined_and_scheme_validation() {
        let mohu_yaml = concat!(
            "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n",
            "写\t109315\txxaa\n",
            "人\t2289348\trfbb\n",
            "仅\t92355\trfcc\n",
        );
        let mut engine = Engine::from_parts(ASYNC_TEST_YAML, ASYNC_TEST_EN, ASYNC_TEST_LM)
            .unwrap()
            .with_mohu_zrm_yaml(mohu_yaml)
            .unwrap();
        let nn_cfg = SyntheticConfig { alpha_3g: 1.0, eos_w_3g: 0.0, gate_tau_3g: 20.0, ..SyntheticConfig::default() };
        let nn = TinyTransformerLm::from_bytes(build_synthetic_tgrnn01(&nn_cfg, &['写', '人', '仅'], &[(6, 0.0), (7, 0.0), (8, 8.0)], true)).unwrap();
        engine.set_neural(nn);

        let root = std::env::temp_dir().join(format!("tiger-pool-mohu-{}", std::process::id()));
        let (data_dir, user_dir) = (root.join("data"), root.join("user"));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&data_dir).unwrap();
        std::fs::create_dir_all(&user_dir).unwrap();

        let host = AsyncEngineHost::from_engine_and_dirs(Arc::new(engine), data_dir.clone(), user_dir.clone());
        let sid = host.create_session(DecodeConfig { enable_user_learning: false, ..DecodeConfig::default() });

        // 1. Hot-switch in-memory without mutating `config.json`.
        let mohu_cfg = DecodeConfig { input_scheme: InputScheme::MohuZrm, enable_user_learning: false, ..DecodeConfig::default() };
        host.set_default_config_in_memory(mohu_cfg.clone()).unwrap();
        assert!(!user_dir.join("config.json").exists(), "set_default_config_in_memory must not persist config.json");

        // 2. Async key_fast + poll_refined under MohuZrm (`xxrf` -> stage1 `写人`, neural refined `写仅`).
        let fast = fast_type(&host, sid, "xxrf");
        assert!(fast.neural_pending && fast.candidates[0].text == "写人");
        let refined = wait_for_refined(&host, sid, fast.revision);
        assert_eq!((refined.revision, refined.neural_pending, refined.candidates[0].text.as_str()), (fast.revision, false, "写仅"));
        assert!(host.full_cache_pool_len() <= 2);

        // 3. Hot-switch back to Tiger mid-preedit (`wfjr` -> `写仅`).
        let tiger_cfg = DecodeConfig { input_scheme: InputScheme::Tiger, enable_user_learning: false, ..DecodeConfig::default() };
        let _ = host.set_config(sid, tiger_cfg.clone()).unwrap();
        let _ = host.reset_session(sid, true);
        let fast_t = fast_type(&host, sid, "wfjr");
        let refined_t = wait_for_refined(&host, sid, fast_t.revision);
        assert_eq!(refined_t.candidates[0].text, "写仅");
        assert!(host.full_cache_pool_len() <= 2);

        // 4. Persisted unavailable scheme is clamped to `Tiger` on load, and `update_default_config` rejects it.
        std::fs::write(user_dir.join("config.json"), r#"{"input_scheme":"mohu_zrm"}"#).unwrap();
        let tiger_only = Arc::new(Engine::from_parts(ASYNC_TEST_YAML, ASYNC_TEST_EN, ASYNC_TEST_LM).unwrap());
        let host_only = AsyncEngineHost::from_engine_and_dirs(tiger_only, data_dir, user_dir);
        assert_eq!(host_only.default_config().input_scheme, InputScheme::Tiger);
        assert!(host_only.update_default_config(mohu_cfg.clone()).is_err());

        // 5. `create_session` and `set_config` clamp unavailable schemes to the engine's first available scheme
        //    (both Tiger-only clamping `MohuZrm -> Tiger` and MohuZrm-only clamping `Tiger -> MohuZrm`).
        let sid_clamped = host_only.create_session(mohu_cfg.clone());
        assert_eq!(host_only.get_config(sid_clamped).unwrap().input_scheme, InputScheme::Tiger);
        let snap_clamped = host_only.set_config(sid_clamped, mohu_cfg).unwrap();
        assert_eq!(snap_clamped.config.input_scheme, InputScheme::Tiger);

        let mohu_only_engine = Arc::new(
            Engine::from_parts_for_scheme(mohu_yaml, ASYNC_TEST_EN, ASYNC_TEST_LM, InputScheme::MohuZrm).unwrap(),
        );
        let host_mohu_only = AsyncEngineHost::new(mohu_only_engine);
        assert_eq!(host_mohu_only.default_config().input_scheme, InputScheme::MohuZrm);
        let sid_m = host_mohu_only.create_session(tiger_cfg.clone());
        assert_eq!(host_mohu_only.get_config(sid_m).unwrap().input_scheme, InputScheme::MohuZrm);
        let snap_m = host_mohu_only.set_config(sid_m, tiger_cfg).unwrap();
        assert_eq!(snap_m.config.input_scheme, InputScheme::MohuZrm);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_rb5_worker_cannot_publish_stale_snapshot_under_fresh_revision() {
        use std::sync::Barrier;

        let mut engine = Engine::from_parts(ASYNC_TEST_YAML, ASYNC_TEST_EN, ASYNC_TEST_LM).unwrap();
        let nn_cfg = SyntheticConfig { alpha_3g: 1.0, eos_w_3g: 0.0, gate_tau_3g: 20.0, ..SyntheticConfig::default() };
        let nn = TinyTransformerLm::from_bytes(build_synthetic_tgrnn01(&nn_cfg, &['写', '人', '仅'], &[(6, 0.0), (7, 0.0), (8, 8.0)], true)).unwrap();
        engine.set_neural(nn);
        let engine = Arc::new(engine);

        let host = AsyncEngineHost::new(Arc::clone(&engine));
        let notified = Arc::new(AtomicU64::new(0));
        {
            let notified_cb = Arc::clone(&notified);
            host.set_refined_callback(Some(Arc::new(move |_, rev| {
                notified_cb.store(rev, Ordering::Release);
            })));
        }

        // Case 1: Store advances RIGHT AFTER `commit_refined_neural_output` and BEFORE publication.
        // Worker MUST compare against original `captured_revs` (R), detect R != R+1, and drop publication!
        let sid = host.create_session(DecodeConfig { enable_user_learning: true, ..DecodeConfig::default() });
        let enter_barrier = Arc::new(Barrier::new(2));
        let resume_barrier = Arc::new(Barrier::new(2));
        let hook_fired = Arc::new(AtomicBool::new(false));
        {
            let eb = Arc::clone(&enter_barrier);
            let rb = Arc::clone(&resume_barrier);
            let hf = Arc::clone(&hook_fired);
            host.set_test_post_commit_hook(Some(Arc::new(move || {
                if !hf.swap(true, Ordering::AcqRel) {
                    eb.wait();
                    rb.wait();
                }
            })));
        }

        let fast = fast_type(&host, sid, "wfjr");
        assert!(fast.neural_pending);

        // Wait until worker has finished `commit_refined_neural_output` at revision R.
        enter_barrier.wait();
        // Advance store from R -> R+1 via another session/write BEFORE worker publishes!
        engine.user_store().record_personal_entity("wfjr", "写人", Some(3.0));
        // Release worker to attempt publication.
        resume_barrier.wait();

        // Give worker thread a brief window to finish its loop iteration.
        thread::sleep(Duration::from_millis(40));
        assert_eq!(notified.load(Ordering::Acquire), 0, "R-B5: stale snapshot must NOT fire on_refined");
        assert!(host.poll_refined(sid, 0).is_none(), "R-B5: stale snapshot must NOT be published under R+1");

        // Case 2: Publication completes cleanly at R+1, then store advances to R+2 BEFORE `poll_refined()`.
        // Because `refined_ready` stores original `captured_revs` (R+1), `poll_refined()` rejects it!
        host.set_test_post_commit_hook(None);
        let _ = host.reset_session(sid, true);
        let fast2 = fast_type(&host, sid, "wfjr");
        assert!(fast2.neural_pending);
        let deadline = Instant::now() + Duration::from_secs(3);
        while notified.load(Ordering::Acquire) < fast2.revision {
            assert!(Instant::now() < deadline, "timed out waiting for clean publication");
            thread::sleep(Duration::from_millis(2));
        }
        // Advance store revision from R+1 -> R+2 before polling.
        engine.user_store().forget_habit("wfjr").unwrap();
        assert!(
            host.poll_refined(sid, 0).is_none(),
            "R-B5: poll_refined must reject published snapshot tagged R+1 once engine is at R+2"
        );
    }

    #[test]
    fn test_amend_mode_disables_odd_key_exemption_and_pending_aux2_path_a_join() {
        // Synthetic Tiger dict where `fa` has a 2-way aux2 collision at `fasw` (`设` + `社`),
        // Stage-1 prefers `设` (`开设`), and Stage-2 neural bias promotes `社` (`开社`).
        let yaml = concat!(
            "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n",
            "开\t500000\tka\n开\t500000\tkafq\n",
            "发\t450000\tfa\n发\t450000\tfabg\n",
            "设\t350000\tfa\n设\t350000\tfas\n设\t350000\tfasw\n",
            "社\t250000\tfa\n社\t250000\tfas\n社\t250000\tfasw\n",
        );
        let lm = concat!(
            "U\t开\t-4.0\nU\t发\t-4.1\nU\t设\t-4.6\nU\t社\t-4.9\n",
            "B\t开发\t-1.1\nW\t开发\t2.2\n",
            "B\t开设\t-1.3\nW\t开设\t1.9\n",
            "B\t开社\t-2.4\n",
        );
        let mut engine = Engine::from_parts(yaml, ASYNC_TEST_EN, lm).unwrap();
        let nn_cfg = SyntheticConfig { alpha_3g: 1.0, eos_w_3g: 0.0, gate_tau_3g: 20.0, ..SyntheticConfig::default() };
        let nn = TinyTransformerLm::from_bytes(build_synthetic_tgrnn01(
            &nn_cfg,
            &['开', '发', '设', '社'],
            &[(6, 0.0), (7, 8.0), (8, 0.0), (9, 8.0)],
            true,
        ))
        .unwrap();
        engine.set_neural(nn);

        let host = AsyncEngineHost::new(Arc::new(engine));
        host.set_test_worker_delay_ms(35);
        let sid = host.create_session(DecodeConfig {
            enable_user_learning: false,
            enable_fast_phrases: false,
            enable_smart_amend: true,
            ..DecodeConfig::default()
        });

        // 1. Typing aux keys inside amend mode (`SlotEmpty -> CapsuleAux1 -> aux2`) MUST NEVER
        //    trigger odd-key exemption (`odd_key_exemptions == 0`), even while a worker is in flight.
        let _ = fast_type(&host, sid, "kafa");
        let _ = host.process_key_fast(sid, KeyAction::Tab, false).unwrap();
        let aux1 = host.process_key_fast(sid, KeyAction::Char { ch: 's' }, false).unwrap();
        assert_eq!(aux1.amend_ui.as_ref().unwrap().phase, tiger_types::AmendPhase::CapsuleAux1);
        assert!(aux1.neural_pending);
        assert!(host.wait_until_in_flight(sid, None, Duration::from_secs(2)));
        assert_eq!(host.stats().odd_key_exemptions, 0, "entering CapsuleAux1 must not count as odd-key exemption");

        // Pressing 'w' triggers aux2 multi-collision -> optimistic Normal + PendingAux2Resolve.
        let aux2_opt = host.process_key_fast(sid, KeyAction::Char { ch: 'w' }, false).unwrap();
        assert_eq!(aux2_opt.amend_ui.as_ref().unwrap().phase, tiger_types::AmendPhase::Normal);
        assert_eq!(aux2_opt.candidates[0].text, "开设", "Stage-1 optimistic aux2 pin should pick 设 first");
        assert!(aux2_opt.neural_pending, "multi-collision aux2 must schedule background PendingAux2Resolve");
        assert_eq!(host.stats().odd_key_exemptions, 0, "aux2 transition must not trigger odd-key exemption");

        // Waiting for background PendingAux2Resolve refinement flips Normal #1 to `开社`!
        let refined = wait_for_refined(&host, sid, aux2_opt.revision);
        assert_eq!(refined.amend_ui.as_ref().unwrap().phase, tiger_types::AmendPhase::Normal);
        assert_eq!(refined.candidates[0].text, "开社", "PendingAux2Resolve Stage-2 rerank must promote 社 over 设");

        // 2. Path-A Join: pressing Space immediately while PendingAux2Resolve is in flight MUST
        //    join the in-flight worker (without cancelling it) and commit Stage-2 winner `开社`!
        let _ = host.reset_session(sid, true).unwrap();
        let joins_before = host.stats().join_hits;
        let _ = fast_type(&host, sid, "kafa");
        let _ = host.process_key_fast(sid, KeyAction::Tab, false).unwrap();
        let _ = host.process_key_fast(sid, KeyAction::Char { ch: 's' }, false).unwrap();
        let aux2_fast = host.process_key_fast(sid, KeyAction::Char { ch: 'w' }, false).unwrap();
        assert!(aux2_fast.neural_pending && aux2_fast.candidates[0].text == "开设");
        assert!(host.wait_until_in_flight(sid, None, Duration::from_secs(2)));

        let committed = host.process_key_fast(sid, KeyAction::Space, false).unwrap();
        assert_eq!(committed.committed.as_deref(), Some("开社"), "Space must Path-A Join PendingAux2Resolve and commit Stage-2 winner");
        assert!(!committed.neural_pending);
        assert!(
            host.stats().join_hits > joins_before,
            "expected Path-A Join hit on Space during in-flight PendingAux2Resolve"
        );
        assert_eq!(host.stats().odd_key_exemptions, 0);
    }

    #[test]
    fn test_p1_3_override_preemption_preserves_wysiwyg_and_blocks_hidden_select() {
        let host = AsyncEngineHost::new(neural_flip_engine());
        let sid = host.create_session(DecodeConfig {
            enable_user_learning: true,
            enable_fast_phrases: false,
            ..DecodeConfig::default()
        });

        // 1. Fast-type `wfjr` without polling refinement: Stage-1 displays `#1 写人, #2 写仅`,
        //    whereas Stage-2 flips to `#1 写仅, #2 写人`.
        let s1 = fast_type(&host, sid, "wfjr");
        assert!(s1.neural_pending);
        assert_eq!(s1.candidates[0].text, "写人");
        assert_eq!(s1.candidates[1].text, "写仅");

        // Pin unrelated `jg -> 个`: override preemption MUST NOT mark `last_polled_gen` as polled
        // on a session whose client has only seen Stage-1 candidates!
        host.pin_candidate_at(tiger_types::InputScheme::Tiger, "jg", "个", 1).unwrap();

        // Selecting displayed `#2` must still commit displayed Stage-1 `#2` (`写仅`), NOT Stage-2 `#2` (`写人`).
        let comm = host.process_key_fast(sid, KeyAction::SelectCandidate { index: 2 }, false).unwrap();
        assert_eq!(
            comm.committed.as_deref(),
            Some("写仅"),
            "unrelated override preemption must preserve unpolled Stage-1 WYSIWYG selection"
        );

        // 2. Fast-type `wfjr` again without polling refinement (`写仅` was learned to #1, so Stage-1
        //    displays `#2 写人`), then Hide displayed Stage-1 `#2` (`wfjr -> 写人`).
        //    Selecting stale displayed `#2` MUST be blocked and return refreshed candidates without committing `写人`.
        let s1_again = fast_type(&host, sid, "wfjr");
        assert_eq!(s1_again.candidates[1].text, "写人");
        host.hide_candidate(tiger_types::InputScheme::Tiger, Some("wfjr"), "写人").unwrap();

        let blocked = host.process_key_fast(sid, KeyAction::SelectCandidate { index: 2 }, false).unwrap();
        assert_eq!(blocked.committed, None, "selecting a newly hidden Stage-1 candidate must be blocked");
        assert!(
            !blocked.candidates.iter().any(|c| c.text == "写人"),
            "refreshed candidate list must exclude newly hidden '写人'"
        );
    }

    #[test]
    fn test_p1_3_round2_acked_stage2_override_wysiwyg_and_partial_consumed_keys_guard() {
        // R2-#1: Previously acknowledged Stage-2 selection must NOT commit the wrong candidate
        // after an out-of-band Pin reorders the unrefreshed candidate bar.
        let host = AsyncEngineHost::new(neural_flip_engine());
        let sid = host.create_session(DecodeConfig {
            enable_user_learning: false,
            enable_fast_phrases: false,
            ..DecodeConfig::default()
        });
        let s1 = fast_type(&host, sid, "wfjr");
        assert!(s1.neural_pending);
        let s2 = wait_for_refined(&host, sid, s1.revision);
        assert_eq!(s2.candidates[0].text, "写仅");
        assert_eq!(s2.candidates[1].text, "写人");

        // Pin `写人` at slot 1 without refreshing the client UI, then select displayed slot #2 (`写人`).
        host.pin_candidate_at(tiger_types::InputScheme::Tiger, "wfjr", "写人", 1).unwrap();
        let comm = host.process_key_fast(sid, KeyAction::SelectCandidate { index: 2 }, false).unwrap();
        assert_eq!(
            comm.committed.as_deref(),
            Some("写人"),
            "R2-#1: acknowledged Stage-2 slot #2 must commit displayed '写人', not newly displaced '写仅'"
        );

        // R2-#2: Stage-1 partial selection under Traditional output must NEVER match a full-buffer
        // Pin by text alone and silently discard uncommitted suffix keys (`jr`).
        let host2 = AsyncEngineHost::new(neural_flip_engine());
        let sid2 = host2.create_session(DecodeConfig {
            enable_user_learning: false,
            enable_fast_phrases: false,
            traditional_output: true,
            page_size: 16,
            ..DecodeConfig::default()
        });
        let s1_trad = fast_type(&host2, sid2, "wfjr");
        let partial_idx = s1_trad
            .candidates
            .iter()
            .position(|c| c.text == "寫" && c.consumed_keys == 2)
            .expect("expected 2-key partial candidate '寫' in Stage-1 list");

        // Pin full-buffer `wfjr -> 写` (4 keys) at slot 1 before polling refinement.
        host2.pin_candidate_at(tiger_types::InputScheme::Tiger, "wfjr", "写", 1).unwrap();

        // Select the displayed 2-key partial '寫': must commit '寫' and KEEP remaining 'jr' in preedit!
        let after_partial = host2
            .process_key_fast(sid2, KeyAction::SelectCandidate { index: partial_idx + 1 }, false)
            .unwrap();
        assert_eq!(after_partial.committed.as_deref(), Some("寫"));
        assert_eq!(
            after_partial.active_key_count, 2,
            "R2-#2: selecting 2-key partial '寫' must preserve uncommitted suffix 'jr' (2 keys left)"
        );
        assert_eq!(after_partial.raw_display, "jr");
    }

    #[test]
    fn test_p1_3_round3_unacked_top1_parity_snapshot_refresh_and_stale_refined_cache() {
        // R3-#1: Unrelated override must NEVER break authoritative Stage-2 top-1 parity on
        // unacknowledged page-0 #1 selection (`SelectCandidate { index: 1 }` == `Space`).
        let host1 = AsyncEngineHost::new(neural_flip_engine());
        let sid1 = host1.create_session(DecodeConfig {
            enable_user_learning: false,
            enable_fast_phrases: false,
            ..DecodeConfig::default()
        });
        let s1 = fast_type(&host1, sid1, "wfjr");
        assert!(s1.neural_pending && s1.candidates[0].text == "写人");
        host1.pin_candidate_at(tiger_types::InputScheme::Tiger, "jg", "个", 1).unwrap();
        let top1_sel = host1
            .process_key_fast(sid1, KeyAction::SelectCandidate { index: 1 }, false)
            .unwrap();
        assert_eq!(
            top1_sel.committed.as_deref(),
            Some("写仅"),
            "R3-#1: unacknowledged page-0 #1 after unrelated override must commit Stage-2 '写仅' (matching Space)"
        );

        // R3-#2: Explicit `host.snapshot(sid)` refresh after Pin must update display acknowledgment
        // so selecting `#2` commits the newly displayed `#2` (`写仅`), not stale pre-refresh `写人`.
        let host2 = AsyncEngineHost::new(neural_flip_engine());
        let sid2 = host2.create_session(DecodeConfig {
            enable_user_learning: false,
            enable_fast_phrases: false,
            ..DecodeConfig::default()
        });
        let f2 = fast_type(&host2, sid2, "wfjr");
        let r2 = wait_for_refined(&host2, sid2, f2.revision);
        assert_eq!((r2.candidates[0].text.as_str(), r2.candidates[1].text.as_str()), ("写仅", "写人"));
        host2.pin_candidate_at(tiger_types::InputScheme::Tiger, "wfjr", "写人", 1).unwrap();
        let refreshed2 = host2.snapshot(sid2).unwrap();
        assert_eq!(
            (refreshed2.candidates[0].text.as_str(), refreshed2.candidates[1].text.as_str()),
            ("写人", "写仅")
        );
        let sel2 = host2
            .process_key_fast(sid2, KeyAction::SelectCandidate { index: 2 }, false)
            .unwrap();
        assert_eq!(
            sel2.committed.as_deref(),
            Some("写仅"),
            "R3-#2: selecting #2 after explicit host.snapshot() refresh must commit displayed '写仅'"
        );

        // R3-#3: Synchronous refresh (`KeyAction::Right`) after an override invalidates `refined_exact_cache`
        // so a subsequent unrelated override anchors to the refreshed `[写人, 写仅]` list, not stale `[写仅, 写人]`.
        let host3 = AsyncEngineHost::new(neural_flip_engine());
        let sid3 = host3.create_session(DecodeConfig {
            enable_user_learning: false,
            enable_fast_phrases: false,
            ..DecodeConfig::default()
        });
        let f3 = fast_type(&host3, sid3, "wfjr");
        let r3 = wait_for_refined(&host3, sid3, f3.revision);
        assert_eq!((r3.candidates[0].text.as_str(), r3.candidates[1].text.as_str()), ("写仅", "写人"));
        host3.pin_candidate_at(tiger_types::InputScheme::Tiger, "wfjr", "写人", 1).unwrap();
        let synced3 = host3.process_key(sid3, KeyAction::Right, false).unwrap();
        assert_eq!(
            (synced3.candidates[0].text.as_str(), synced3.candidates[1].text.as_str()),
            ("写人", "写仅")
        );
        host3.pin_candidate_at(tiger_types::InputScheme::Tiger, "jg", "个", 1).unwrap();
        let sel3 = host3
            .process_key(sid3, KeyAction::SelectCandidate { index: 2 }, false)
            .unwrap();
        assert_eq!(
            sel3.committed.as_deref(),
            Some("写仅"),
            "R3-#3: synchronous Right refresh must drop stale refined_exact_cache before recording displayed list"
        );
    }

    #[test]
    fn test_p1_3_round4_sequence_fast_routing_meta_and_concurrent_snapshot_gen() {
        // R4-#3: `handle_sequence_fast("2")` must NOT pre-acknowledge an undisplayed snapshot
        // before running digit selection against an out-of-band Pin.
        let eng_seq = Engine::from_parts(ASYNC_TEST_YAML, ASYNC_TEST_EN, ASYNC_TEST_LM).unwrap();
        let mut sess_seq = Session::new(DecodeConfig {
            enable_user_learning: false,
            enable_fast_phrases: false,
            ..DecodeConfig::default()
        });
        let s_jr = sess_seq.handle_sequence_fast(&eng_seq, "jr");
        assert_eq!((s_jr.candidates[0].text.as_str(), s_jr.candidates[1].text.as_str()), ("人", "仅"));
        eng_seq.pin_candidate_at(tiger_types::InputScheme::Tiger, "jr", "仅", 1).unwrap();
        let sel_seq = sess_seq.handle_sequence_fast(&eng_seq, "2");
        assert_eq!(
            sel_seq.committed.as_deref(),
            Some("仅"),
            "R4-#3: handle_sequence_fast('2') must commit displayed #2 '仅', not newly displaced '人'"
        );

        // R4-#4: Snapshot refresh after unpinning a ZH Pin over an English token must refresh
        // `cached_top_last_span` / `cached_cand_count` so digit `'1'` extends `rust` -> `rust1`.
        let en_yaml = "...\n测\t1000\tru\n试\t1000\tst\n";
        let en_lex = "rust\trust\t-3.0\t1\n";
        let en_lm = "U\t测\t-5.0\nU\t试\t-5.0\n";
        let host_en = AsyncEngineHost::new(Arc::new(Engine::from_parts(en_yaml, en_lex, en_lm).unwrap()));
        let sid_en = host_en.create_session(DecodeConfig {
            enable_user_learning: false,
            enable_fast_phrases: false,
            ..DecodeConfig::default()
        });
        host_en.pin_candidate_at(tiger_types::InputScheme::Tiger, "rust", "测试", 1).unwrap();
        let s_pin = fast_type(&host_en, sid_en, "rust");
        assert_eq!(s_pin.candidates[0].text, "测试");
        host_en.unpin_candidate(tiger_types::InputScheme::Tiger, "rust", "测试").unwrap();
        let s_ref = host_en.snapshot(sid_en).unwrap();
        assert_eq!(s_ref.candidates[0].text, "rust");
        let after_digit = host_en.process_key(sid_en, KeyAction::Char { ch: '1' }, false).unwrap();
        assert_eq!(
            after_digit.committed, None,
            "R4-#4: after snapshot refresh exposes EngAuto 'rust', digit '1' must extend identifier instead of committing"
        );
        assert_eq!(after_digit.raw_display, "rust1");

        // Also verify R4-#4 on direct `Session::snapshot(&engine)` + `handle_key('1')`.
        let eng_en2 = Engine::from_parts(en_yaml, en_lex, en_lm).unwrap();
        let mut sess_en2 = Session::new(DecodeConfig {
            enable_user_learning: false,
            enable_fast_phrases: false,
            ..DecodeConfig::default()
        });
        eng_en2.pin_candidate_at(tiger_types::InputScheme::Tiger, "rust", "测试", 1).unwrap();
        let _ = sess_en2.handle_sequence_fast(&eng_en2, "rust");
        eng_en2.unpin_candidate(tiger_types::InputScheme::Tiger, "rust", "测试").unwrap();
        assert_eq!(sess_en2.snapshot(&eng_en2).candidates[0].text, "rust");
        let after_digit2 = sess_en2.handle_key(&eng_en2, KeyAction::Char { ch: '1' });
        assert_eq!(after_digit2.committed, None);
        assert_eq!(after_digit2.raw_display, "rust1");

        // R4-#5: Concurrent `host.snapshot(sid)` racing with an in-flight keystroke that reserved
        // `key_gen` BEFORE acquiring `entry.session` must only acknowledge `applied_key_gen`, NEVER
        // the unapplied future generation.
        let host5 = AsyncEngineHost::new(neural_flip_engine());
        let sid5 = host5.create_session(DecodeConfig {
            enable_user_learning: false,
            enable_fast_phrases: false,
            ..DecodeConfig::default()
        });
        let _ = fast_type(&host5, sid5, "wfj");
        assert!(host5.debug_stage1_unacked(sid5));

        // Simulate an in-flight `'r'` reserving `key_gen` before locking `entry.session`.
        let reserved_gen = host5.debug_reserve_in_flight_gen(sid5);
        // Concurrent `snapshot()` renders `wfj` and acknowledges `wfj`, NOT the unapplied `'r'`.
        let mid_snap = host5.snapshot(sid5).unwrap();
        assert_eq!(mid_snap.raw_display, "wfj");
        assert!(!host5.debug_stage1_unacked(sid5));

        // Now complete `'r'` as if Thread 1 resumed (`neural_pending = true` -> marks `stage1_unacked = true`).
        let r_snap = host5.debug_finish_reserved_fast_key(sid5, reserved_gen, KeyAction::Char { ch: 'r' });
        assert!(r_snap.neural_pending && r_snap.candidates[1].text == "写仅");
        assert!(host5.debug_stage1_unacked(sid5), "R4-#5: completing deferred 'r' must mark stage1_unacked");

        // Selecting displayed Stage-1 `#2` without polling refinement MUST commit Stage-1 `#2` (`写仅`).
        let sel5 = host5
            .process_key_fast(sid5, KeyAction::SelectCandidate { index: 2 }, false)
            .unwrap();
        assert_eq!(
            sel5.committed.as_deref(),
            Some("写仅"),
            "R4-#5: unpolled Stage-1 #2 must commit displayed '写仅', not Stage-2 '写人'"
        );

        // R5-#3: Override preemption during key reservation must NOT leave subsequent `snapshot()`
        // acknowledgment behind the override generation.
        let host6 = AsyncEngineHost::new(neural_flip_engine());
        let sid6 = host6.create_session(DecodeConfig {
            enable_user_learning: false,
            enable_fast_phrases: false,
            ..DecodeConfig::default()
        });
        let _ = fast_type(&host6, sid6, "wfj");
        let reserved6 = host6.debug_reserve_in_flight_gen(sid6);
        host6.pin_candidate_at(tiger_types::InputScheme::Tiger, "jg", "个", 1).unwrap();
        let r6 = host6.debug_finish_reserved_fast_key(sid6, reserved6, KeyAction::Char { ch: 'r' });
        assert!(r6.neural_pending && host6.debug_stage1_unacked(sid6));
        let snap6 = host6.snapshot(sid6).unwrap();
        assert_eq!(snap6.candidates[0].text, "写仅");
        assert!(!host6.debug_stage1_unacked(sid6), "R5-#3: snapshot() must acknowledge displayed Stage-2");
        host6.hide_candidate(tiger_types::InputScheme::Tiger, Some("wfjr"), "写仅").unwrap();
        let blocked6 = host6
            .process_key_fast(sid6, KeyAction::SelectCandidate { index: 1 }, false)
            .unwrap();
        assert_eq!(
            blocked6.committed, None,
            "R5-#3: selecting newly hidden acknowledged #1 '写仅' must be blocked instead of committing '写人'"
        );
        assert!(
            !blocked6.candidates.iter().any(|c| c.text == "写仅"),
            "R5-#3: refreshed list must omit hidden '写仅'"
        );

        // R6-#3: Out-of-order `sync_context` completing while `'r'` reservation is in flight must
        // NEVER implicitly acknowledge `'r'` once `'r'` finishes in session-application order.
        let host7 = AsyncEngineHost::new(neural_flip_engine());
        let sid7 = host7.create_session(DecodeConfig {
            enable_user_learning: false,
            enable_fast_phrases: false,
            ..DecodeConfig::default()
        });
        let _ = fast_type(&host7, sid7, "wfj");
        let reserved7 = host7.debug_reserve_in_flight_gen(sid7);
        assert!(host7.sync_context(sid7, ""));
        let r7 = host7.debug_finish_reserved_fast_key(sid7, reserved7, KeyAction::Char { ch: 'r' });
        assert!(r7.neural_pending && r7.candidates[1].text == "写仅");
        assert!(
            host7.debug_stage1_unacked(sid7),
            "R6-#3: deferred 'r' applied AFTER sync_context must remain unacknowledged Stage-1"
        );
        let sel7 = host7
            .process_key_fast(sid7, KeyAction::SelectCandidate { index: 2 }, false)
            .unwrap();
        assert_eq!(
            sel7.committed.as_deref(),
            Some("写仅"),
            "R6-#3: selecting unpolled Stage-1 #2 after out-of-order sync_context must commit displayed '写仅'"
        );

        // R7-#3: No-op AND active-preedit `sync_context` after a deferred keystroke MUST preserve
        // unacknowledged Stage-1 display state so selecting `#2` still commits displayed `写仅`.
        let host8 = AsyncEngineHost::new(neural_flip_engine());
        let sid8 = host8.create_session(DecodeConfig {
            enable_user_learning: false,
            enable_fast_phrases: false,
            ..DecodeConfig::default()
        });
        let f8 = fast_type(&host8, sid8, "wfjr");
        assert!(f8.neural_pending && f8.candidates[1].text == "写仅");
        assert!(host8.sync_context(sid8, ""));
        assert!(host8.debug_stage1_unacked(sid8), "R7-#3: no-op sync_context must preserve stage1_unacked");
        let sel8 = host8
            .process_key_fast(sid8, KeyAction::SelectCandidate { index: 2 }, false)
            .unwrap();
        assert_eq!(
            sel8.committed.as_deref(),
            Some("写仅"),
            "R7-#3: no-op sync_context must NOT silently acknowledge Stage-2 before selection"
        );

        // Active-preedit changed context without snapshot refresh must ALSO preserve Stage-1 WYSIWYG.
        let sid8b = host8.create_session(DecodeConfig {
            enable_user_learning: false,
            enable_fast_phrases: false,
            ..DecodeConfig::default()
        });
        let f8b = fast_type(&host8, sid8b, "wfjr");
        assert!(f8b.neural_pending && f8b.candidates[1].text == "写仅");
        assert!(host8.sync_context(sid8b, "我"));
        assert!(host8.debug_stage1_unacked(sid8b), "R7-#3: non-snapshot sync_context must preserve stage1_unacked");
        let sel8b = host8
            .process_key_fast(sid8b, KeyAction::SelectCandidate { index: 2 }, false)
            .unwrap();
        assert_eq!(
            sel8b.committed.as_deref(),
            Some("写仅"),
            "R7-#3: changed sync_context without snapshot refresh must preserve displayed Stage-1 #2 '写仅'"
        );

        // R8-#3: Changed `sync_context` while in Smart Amend `LockedFocus` (without UI refresh)
        // must preserve the displayed Amend replacement state so selecting `#1` pins the displayed
        // replacement (`人`) and keeps preedit intact instead of committing Normal `写仅`.
        let host9 = AsyncEngineHost::new(neural_flip_engine());
        let sid9 = host9.create_session(DecodeConfig {
            enable_user_learning: false,
            enable_fast_phrases: false,
            enable_smart_amend: true,
            ..DecodeConfig::default()
        });
        for ch in "wfjr".chars() {
            let _ = host9.process_key(sid9, KeyAction::Char { ch }, false).unwrap();
        }
        let locked_snap = host9.process_key(sid9, KeyAction::Left, false).unwrap();
        assert!(
            locked_snap
                .amend_ui
                .as_ref()
                .is_some_and(|u| u.digit_pins_only && u.phase == tiger_types::AmendPhase::LockedFocus),
            "R8-#3 setup: Left must enter LockedFocus with digit_pins_only=true"
        );
        let displayed_repl = locked_snap.candidates[0].text.clone();
        assert!(host9.sync_context(sid9, "我"));
        assert!(host9.is_in_amend_mode(sid9), "R8-#3: sync_context must preserve active AmendState");
        let after_sel9 = host9
            .process_key(sid9, KeyAction::SelectCandidate { index: 1 }, false)
            .unwrap();
        assert_eq!(
            after_sel9.committed, None,
            "R8-#3: selecting #1 in LockedFocus after sync_context must pin replacement, NOT commit sentence"
        );
        assert_eq!(after_sel9.active_key_count, 4, "R8-#3: preedit 'wfjr' must remain intact after pinning");
        assert!(
            after_sel9.candidates[0].text.ends_with(&displayed_repl),
            "R8-#3: pinned replacement '{displayed_repl}' must appear in updated Normal #1, got {:?}",
            after_sel9.candidates.first().map(|c| &c.text)
        );
    }
}
