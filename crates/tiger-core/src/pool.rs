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
use tiger_types::{CandidateOverrideEntry, CandidateView, EngineStats, InputScheme, RuntimeStatus};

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

        fn preempt_session(&self, session_id: u64, entry: &SessionEntry) {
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
                return session.set_config_with_external_full_cache(engine, config, None);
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
                session.set_config_with_external_full_cache(engine, config, Some(guard.cache_mut()))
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
                self.preempt_session(session_id, &entry);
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
                self.preempt_session(session_id, &entry);
                self.reset_pooled_full_cache(session_id, &entry, true);
                if let Some(cfg) = &new_config {
                    let _ = self.apply_session_config(session_id, &entry, &new_engine, cfg.clone());
                } else {
                    lock_unpoison(&entry.session).invalidate_decode_cache();
                }
            }
            Ok(new_stats)
        }

        fn preempt_all_sessions(&self) {
            for (session_id, entry) in self.all_entries() {
                self.preempt_session(session_id, &entry);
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

        pub fn execute_override_op(
            &self,
            scheme: InputScheme,
            target: &crate::overrides_ui::CandidateOverrideTarget,
            op: crate::overrides_ui::OverrideMenuOp,
        ) -> Result<crate::overrides_ui::OverrideOpOutcome, String> {
            let outcome = crate::overrides_ui::execute_override_op(&self.engine(), scheme, target, op)?;
            if outcome.changed {
                self.preempt_all_sessions();
            }
            Ok(outcome)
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
            let changed = lock_unpoison(&entry.session).sync_context_inner(surrounding_left);
            if changed {
                self.preempt_session(session_id, &entry);
            }
            true
        }

        pub fn note_passthrough_char(&self, session_id: u64, ch: char) -> bool {
            let Some(entry) = self.touch_entry(session_id) else { return false };
            let changed = lock_unpoison(&entry.session).note_passthrough_char_inner(ch);
            if changed {
                self.preempt_session(session_id, &entry);
            }
            true
        }

        pub fn note_host_prev_char(&self, session_id: u64, prev: char) -> bool {
            if !(prev.is_ascii_alphanumeric() || matches!(prev, '_' | '/' | ':' | '.')) {
                return self.has_session(session_id);
            }
            let Some(entry) = self.touch_entry(session_id) else { return false };
            let changed = lock_unpoison(&entry.session).note_host_prev_char_inner(prev);
            if changed {
                self.preempt_session(session_id, &entry);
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
            self.preempt_session(session_id, &entry);
            let engine = self.engine();
            let config = Self::clamp_config_scheme(&engine, config);
            let snap = self.apply_session_config(session_id, &entry, &engine, config);
            Some(snap)
        }

        pub fn reset_session(&self, session_id: u64, clear_history: bool) -> Option<SessionSnapshot> {
            let entry = self.touch_entry(session_id)?;
            self.preempt_session(session_id, &entry);
            self.reset_pooled_full_cache(session_id, &entry, clear_history);
            let engine = self.engine();
            let snap = lock_unpoison(&entry.session).reset(clear_history, &engine);
            Some(snap)
        }

        pub fn snapshot(&self, session_id: u64) -> Option<SessionSnapshot> {
            let entry = self.get_entry(session_id)?;
            let engine = self.engine();
            let snap = lock_unpoison(&entry.session).refresh_snapshot(&engine);
            Some(snap)
        }

        /// Return the full unpaged candidate list currently displayed for `session_id` in O(1)
        /// without mutating `page_index` or preempting background Stage-2 refinement.
        pub fn all_candidates(&self, session_id: u64) -> Vec<CandidateView> {
            let Some(entry) = self.get_entry(session_id) else { return Vec::new() };
            let engine = self.engine();
            let cands = lock_unpoison(&entry.session).all_displayed_candidates(&engine);
            cands
        }

        /// Select a candidate matching `text` (with optional 0-based `slot_hint`) across all pages,
        /// joining any same-generation Stage-2 worker before matching.
        pub fn select_candidate_matching(
            &self,
            session_id: u64,
            text: &str,
            slot_hint: Option<usize>,
        ) -> Option<SessionSnapshot> {
            let entry = self.touch_entry(session_id)?;
            let engine = self.engine();
            if !engine.has_neural() {
                self.preempt_session(session_id, &entry);
                let live_arc = lock_unpoison(&self.shared.live_context).snapshot_arc();
                let snap = lock_unpoison(&entry.session).select_candidate_matching_with_cache(
                    &engine, text, slot_hint, live_arc.as_deref(), None,
                );
                return Some(snap);
            }
            let cur_key_gen = entry.key_gen.load(Ordering::Acquire);
            let (probe_rev, eng_revs) = {
                let session = lock_unpoison(&entry.session);
                (session.revision(), session.engine_revisions(&engine))
            };
            let (live_arc, cur_live_ver) = lock_unpoison(&self.shared.live_context).snapshot_with_version();
            let (my_key_gen, joined_output) = {
                let (lock, cvar) = &entry.full_slot;
                let mut slot = lock_unpoison(lock);
                let can_join = entry.key_gen.load(Ordering::Acquire) == cur_key_gen
                    && slot.in_flight.is_some_and(|meta| {
                        meta.target_key_gen == cur_key_gen
                            && meta.engine_revs == eng_revs
                            && meta.live_ver == cur_live_ver
                    });
                if can_join {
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
                    (my_gen, joined)
                } else {
                    let my_gen = entry.key_gen.fetch_add(1, Ordering::AcqRel) + 1;
                    entry.worker_cancel_gen.fetch_add(1, Ordering::AcqRel);
                    while slot.checked_out {
                        slot = cvar.wait(slot).unwrap_or_else(|p| p.into_inner());
                    }
                    slot.checked_out = true;
                    slot.joined_output = None;
                    (my_gen, None)
                }
            };
            let (mut guard, _) = FullCacheGuard::checkout(&self.shared, &entry, session_id, false);
            self.clear_stale_async_state(session_id, my_key_gen);
            let snap = {
                let mut session = lock_unpoison(&entry.session);
                if let Some(out) = joined_output {
                    let _ = session.inject_joined_exact_cache(out, probe_rev, &engine);
                }
                session.select_candidate_matching_with_cache(
                    &engine, text, slot_hint, live_arc.as_deref(), Some(guard.cache_mut()),
                )
            };
            drop(guard);
            Some(snap)
        }

        pub fn is_in_amend_mode(&self, session_id: u64) -> bool {
            let Some(entry) = self.get_entry(session_id) else {
                return false;
            };
            let in_amend = lock_unpoison(&entry.session).in_amend_mode();
            in_amend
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
                self.preempt_session(session_id, &entry);
                let live_arc = lock_unpoison(&self.shared.live_context).snapshot_arc();
                let snap = lock_unpoison(&entry.session).process_key_with_external_full_cache(
                    &engine, action, false, live_arc.as_deref(), None, false, false, None,
                );
                return Some(snap);
            }

            // 1. Sample WYSIWYG state & perform O(1) read-only probe (< 0.5 us) before touching full_slot.
            let cur_key_gen = entry.key_gen.load(Ordering::Acquire);
            let (needs_unchanged, was_in_amend, probe_rev, eng_revs) = {
                let session = lock_unpoison(&entry.session);
                (
                    session.action_needs_unchanged_full_decode(&action),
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
                        false,
                        Some(guard.cache_mut()),
                    );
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
                    let snap = session.process_key_with_external_full_cache(
                        &engine,
                        action,
                        false,
                        live_arc.as_deref(),
                        None,
                        true,
                        false,
                        None,
                    );
                    let disallow = was_in_amend || session.in_amend_mode();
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
                    session.process_key_with_external_full_cache(
                        &engine,
                        action,
                        false,
                        live_arc.as_deref(),
                        cancel_token,
                        false,
                        false,
                        Some(guard.cache_mut()),
                    )
                };
                drop(guard);
                return Some(snapshot);
            }

            let cancel_token = Some(NeuralCancelToken::new(&entry.worker_cancel_gen, my_cancel_gen));
            let snapshot = {
                let mut session = lock_unpoison(&entry.session);
                session.process_key_with_external_full_cache(
                    &engine,
                    action,
                    false,
                    live_arc.as_deref(),
                    cancel_token,
                    true,
                    false,
                    None,
                )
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
            entry.last_delivered_refined_gen.fetch_max(snap_gen, Ordering::AcqRel);
            session.acknowledge_refined_display(snap.revision);
            Some(snap)
        }

        /// Poll a ready Stage-2 refined snapshot WITHOUT mutating session amend/Stage-1 display
        /// state until the remote client confirms rendering it via `ack_refined(session_id, rev)`.
        pub fn poll_refined_unacked(&self, session_id: u64, after_revision: u64) -> Option<SessionSnapshot> {
            let entry = self.get_entry(session_id)?;
            let (snap_gen, snap) = self.take_ready_refined(&entry, session_id, after_revision)?;
            entry.last_delivered_refined_gen.fetch_max(snap_gen, Ordering::AcqRel);
            Some(snap)
        }

        /// Acknowledge that a remote client has rendered the refined snapshot at `revision`.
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
    use std::sync::Barrier;
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    use crate::neural::test_helpers::{build_deterministic_tgrnn03_for_chars, fusion_params};
    use crate::neural::TinyTransformerLm;
    use tiger_types::{AmendPhase, InputScheme};

    const ASYNC_TEST_YAML: &str = "...\n人\t2289348\tjr\n仅\t92355\tjr\n写\t109315\twf\n个\t1485568\tjg\n";
    const ASYNC_TEST_EN: &str = "rust\trust\t-7.6\t1\n";
    const ASYNC_TEST_LM: &str = "U\t人\t-4.7\nU\t仅\t-6.0\nU\t写\t-7.3\nU\t个\t-5.1\nB\t写人\t-2.0\nB\t写仅\t-2.4\n";

    fn cfg_nolearn() -> DecodeConfig {
        DecodeConfig { enable_user_learning: false, enable_fast_phrases: false, ..DecodeConfig::default() }
    }

    fn flip_nn() -> TinyTransformerLm {
        let bytes = build_deterministic_tgrnn03_for_chars([fusion_params(1.0, 0.0, 20.0); 4], &['写', '人', '仅'], &[('仅', 8.0)]);
        TinyTransformerLm::from_bytes(bytes).unwrap()
    }

    fn neural_flip_engine() -> Arc<Engine> {
        let mut engine = Engine::from_parts(ASYNC_TEST_YAML, ASYNC_TEST_EN, ASYNC_TEST_LM).unwrap();
        engine.set_neural(flip_nn());
        Arc::new(engine)
    }

    fn key_fast(host: &AsyncEngineHost, sid: u64, action: KeyAction) -> SessionSnapshot {
        host.process_key_fast(sid, action, false).unwrap()
    }

    fn sel_fast(host: &AsyncEngineHost, sid: u64, index: usize) -> SessionSnapshot {
        key_fast(host, sid, KeyAction::SelectCandidate { index })
    }

    fn fast_type(host: &AsyncEngineHost, sid: u64, seq: &str) -> SessionSnapshot {
        seq.chars().map(|ch| key_fast(host, sid, KeyAction::Char { ch })).last().unwrap()
    }

    fn wait_for_refined(host: &AsyncEngineHost, sid: u64, after_rev: u64) -> SessionSnapshot {
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            if let Some(snap) = host.poll_refined(sid, after_rev) { return snap; }
            assert!(Instant::now() < deadline, "timed out waiting for poll_refined({sid}, {after_rev})");
            thread::sleep(Duration::from_millis(1));
        }
    }

    struct TempPoolDir { root: PathBuf, data: PathBuf, user: PathBuf }
    impl TempPoolDir {
        fn new(tag: &str) -> Self {
            let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
            let root = std::env::temp_dir().join(format!("tiger-pool-{tag}-{}-{nanos}", std::process::id()));
            let (data, user) = (root.join("data"), root.join("user"));
            std::fs::create_dir_all(&data).unwrap();
            std::fs::create_dir_all(&user).unwrap();
            std::fs::write(data.join("tigress.dict.yaml"), ASYNC_TEST_YAML).unwrap();
            std::fs::write(data.join("en_lexicon.tsv"), ASYNC_TEST_EN).unwrap();
            std::fs::write(data.join("zh_lm.tsv"), ASYNC_TEST_LM).unwrap();
            Self { root, data, user }
        }
    }
    impl Drop for TempPoolDir { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.root); } }

    #[test]
    fn test_async_engine_host_burst_preemption_space_commit_and_clean_drop() {
        let engine = neural_flip_engine();
        let host = AsyncEngineHost::new(Arc::clone(&engine));
        let sid = host.create_session(cfg_nolearn());

        let (mut prev_rev, mut last_fast) = (0u64, None);
        for ch in "wfjr".chars() {
            let snap = key_fast(&host, sid, KeyAction::Char { ch });
            assert!(snap.revision > prev_rev && snap.neural_pending && snap.committed.is_none());
            prev_rev = snap.revision;
            last_fast = Some(snap);
        }
        let fast = last_fast.unwrap();
        assert_eq!((fast.raw_display.as_str(), fast.candidates[0].text.as_str()), ("wfjr", "写人"));
        let refined = wait_for_refined(&host, sid, fast.revision);
        assert_eq!((refined.revision, refined.neural_pending, refined.committed.is_none(), refined.raw_display.as_str(), refined.candidates[0].text.as_str()),
            (fast.revision, false, true, "wfjr", "写仅"));
        assert!(host.poll_refined(sid, 0).is_none());

        host.reset_session(sid, true).unwrap();
        let fast_jr = fast_type(&host, sid, "jr");
        assert!(fast_jr.neural_pending && fast_jr.candidates[0].text == "人");
        let refined_jr = wait_for_refined(&host, sid, 0);
        assert_eq!((refined_jr.revision, refined_jr.neural_pending, refined_jr.candidates[0].text.as_str()), (fast_jr.revision, false, "仅"));

        // Immediate Space after fast preedit commits Stage-2 winner with no stray refined publication.
        host.reset_session(sid, true).unwrap();
        let f2 = fast_type(&host, sid, "jr");
        assert!(f2.neural_pending && f2.candidates[0].text == "人");
        let committed = key_fast(&host, sid, KeyAction::Space);
        assert_eq!((committed.neural_pending, committed.committed.as_deref(), committed.committed_history.as_str()), (false, Some("仅"), "仅"));
        thread::sleep(Duration::from_millis(15));
        assert!(host.poll_refined(sid, 0).is_none());

        // Clean drop with pending work finishes quickly.
        let start = Instant::now();
        for _ in 0..5 {
            let h = AsyncEngineHost::new(Arc::clone(&engine));
            for _ in 0..4 { let s = h.create_session(cfg_nolearn()); fast_type(&h, s, "wfjr"); }
        }
        assert!(start.elapsed() < Duration::from_secs(3));
    }

    #[test]
    fn test_async_engine_host_config_persistence_reload_dirs_and_secure_input() {
        let tmp = TempPoolDir::new("reload");
        {
            let host = AsyncEngineHost::from_dirs(tmp.data.clone(), Some(tmp.user.clone())).unwrap();
            let sid = host.create_session_default();
            assert!(!host.get_config(sid).unwrap().traditional_output);
            host.update_default_config(DecodeConfig { traditional_output: true, page_size: 5, ..host.default_config() }).unwrap();
            let sc = host.get_config(sid).unwrap();
            assert!(sc.traditional_output && sc.page_size == 5 && tmp.user.join("config.json").is_file());
            assert!(host.reload_engine().unwrap().tiger_char_count >= 1 && host.get_config(sid).unwrap().traditional_output);
        }
        let host2 = AsyncEngineHost::from_dirs(tmp.data.clone(), Some(tmp.user.clone())).unwrap();
        assert!(host2.default_config().traditional_output && host2.default_config().page_size == 5);
        assert_eq!(host2.get_config(host2.create_session_default()).unwrap().page_size, 5);

        // Reload preserves in-memory config & page_index even if config.json is removed.
        host2.update_default_config(DecodeConfig { traditional_output: true, page_size: 1, ..host2.default_config() }).unwrap();
        let sid_p = host2.create_session_default();
        fast_type(&host2, sid_p, "jr");
        assert_eq!(key_fast(&host2, sid_p, KeyAction::PageNext).page_index, 1);
        std::fs::remove_file(tmp.user.join("config.json")).unwrap();
        host2.reload_engine().unwrap();
        assert!(host2.default_config().traditional_output && host2.default_config().page_size == 1);
        assert_eq!(host2.snapshot(sid_p).unwrap().page_index, 1);

        // from_engine_and_dirs honors persisted packs + reload.
        let tmp_d = TempPoolDir::new("engine_dirs");
        let pack_dir = tmp_d.data.join("packs/dev");
        std::fs::create_dir_all(&pack_dir).unwrap();
        std::fs::write(pack_dir.join("manifest.json"), r#"{"id":"dev","name":"Dev","en_lexicon":"en.tsv"}"#).unwrap();
        std::fs::write(pack_dir.join("en.tsv"), "tokio\ttokio\t-5.0\t1\n").unwrap();
        save_persisted_config(&tmp_d.user, &DecodeConfig { page_size: 6, enabled_packs: vec!["dev".into()], ..DecodeConfig::default() }).unwrap();
        let prebuilt = Arc::new(Engine::load_from_dir_with_user_dir(&tmp_d.data, Some(&tmp_d.user)).unwrap());
        let host_d = AsyncEngineHost::from_engine_and_dirs(prebuilt, tmp_d.data.clone(), tmp_d.user.clone());
        let st = host_d.runtime_status();
        assert_eq!((st.default_config.page_size, st.default_config.enabled_packs.as_slice(), st.data_dir.is_some(), st.user_dir.is_some(), host_d.engine().enabled_packs().as_slice()),
            (6, &["dev".to_string()][..], true, true, &["dev".to_string()][..]));
        assert!(host_d.reload_engine().is_ok());

        // Secure input preempts & purges refined output without recording habits.
        let host_sec = AsyncEngineHost::new(neural_flip_engine());
        let sid_sec = host_sec.create_session(DecodeConfig { enable_user_learning: true, ..DecodeConfig::default() });
        let fast = fast_type(&host_sec, sid_sec, "wfjr");
        assert!(fast.neural_pending && fast.candidates[0].text == "写人");
        thread::sleep(Duration::from_millis(25));
        let sec = host_sec.process_key_fast(sid_sec, KeyAction::Char { ch: 'p' }, true).unwrap();
        assert!(sec.candidates.is_empty() && host_sec.poll_refined(sid_sec, 0).is_none());
        let sel = sel_fast(&host_sec, sid_sec, 2);
        assert_eq!((sel.committed.as_deref(), host_sec.engine().user_store_summary().habit_count), (Some("写仅"), 0));
    }

    #[test]
    fn test_async_engine_host_refined_push_callback_and_non_neural_no_pooling() {
        let host = Arc::new(AsyncEngineHost::new(neural_flip_engine()));
        let (tx, rx) = std::sync::mpsc::channel();
        let host_cb = Arc::clone(&host);
        host.set_refined_callback(Some(Arc::new(move |sid, rev| {
            if let Some(snap) = host_cb.poll_refined(sid, rev) { let _ = tx.send((sid, rev, snap.candidates[0].text.clone())); }
        })));
        let sid = host.create_session(cfg_nolearn());
        let last_rev = fast_type(&host, sid, "wfjr").revision;
        let deadline = Instant::now() + Duration::from_secs(3);
        let got = loop {
            let item = rx.recv_timeout(deadline.saturating_duration_since(Instant::now())).unwrap();
            if item.1 >= last_rev { break item; }
        };
        assert_eq!((got.0, got.1, got.2.as_str()), (sid, last_rev, "写仅"));

        // Non-neural engine commits without allocating pooled caches.
        let non_nn = Arc::new(Engine::from_parts(ASYNC_TEST_YAML, ASYNC_TEST_EN, ASYNC_TEST_LM).unwrap());
        assert!(!non_nn.has_neural());
        let h0 = AsyncEngineHost::new(non_nn);
        let s0 = h0.create_session(cfg_nolearn());
        let snap0 = fast_type(&h0, s0, "wfjr");
        assert!(!snap0.neural_pending && snap0.candidates[0].text == "写人");
        assert_eq!(key_fast(&h0, s0, KeyAction::Space).committed.as_deref(), Some("写人"));
        assert_eq!(h0.full_cache_pool_len(), 0);
    }

    #[test]
    fn test_async_engine_host_select_candidate_wysiwyg_pinning_and_a1_join() {
        let host = AsyncEngineHost::new(neural_flip_engine());
        let sid = host.create_session(DecodeConfig { enable_user_learning: true, ..DecodeConfig::default() });

        // Unpolled #2 (immediate or after background completion) commits displayed Stage-1 #2 ("写仅") with zero habit;
        // page-0 #1 commits authoritative Stage-2 #1 ("写仅") with zero habit.
        for (delay_ms, idx) in [(0u64, 2usize), (25, 2), (0, 1)] {
            host.reset_session(sid, true).unwrap();
            fast_type(&host, sid, "wfjr");
            if delay_ms > 0 { thread::sleep(Duration::from_millis(delay_ms)); }
            let c = sel_fast(&host, sid, idx);
            assert_eq!((c.neural_pending, c.committed.as_deref(), host.engine().user_store_summary().habit_count), (false, Some("写仅"), 0));
        }

        // Deterministic A1 Join on SelectCandidate(1) and digit '1' while worker is in-flight.
        let host_join = Arc::new(AsyncEngineHost::new(neural_flip_engine()));
        host_join.set_test_worker_delay_ms(40);
        let cb_count = Arc::new(AtomicU64::new(0));
        let cb_ref = Arc::clone(&cb_count);
        host_join.set_refined_callback(Some(Arc::new(move |_, _| { cb_ref.fetch_add(1, Ordering::AcqRel); })));
        let mut prev_joins = 0;
        for action in [KeyAction::SelectCandidate { index: 1 }, KeyAction::Char { ch: '1' }] {
            let s = host_join.create_session(DecodeConfig { enable_user_learning: true, ..DecodeConfig::default() });
            let f = fast_type(&host_join, s, "wfjr");
            assert!(f.neural_pending && f.candidates[0].text == "写人");
            assert!(host_join.wait_until_in_flight(s, Some(4), Duration::from_secs(2)));
            let c = key_fast(&host_join, s, action);
            assert_eq!((c.neural_pending, c.committed.as_deref(), host_join.engine().user_store_summary().habit_count), (false, Some("写仅"), 0));
            assert!(host_join.stats().join_hits > prev_joins);
            prev_joins = host_join.stats().join_hits;
        }
        thread::sleep(Duration::from_millis(60));
        assert_eq!(cb_count.load(Ordering::Acquire), 0);

        // Direct Session with page_index > 0 & client_saw_stage1_only preserves Stage-1 WYSIWYG on index == 1.
        let eng_paged = neural_flip_engine();
        let mut sess_paged = Session::new(DecodeConfig { enable_user_learning: true, page_size: 1, ..DecodeConfig::default() });
        for ch in "wfjr".chars() {
            assert!(sess_paged.process_key_with_displayed_stage1_options(&eng_paged, KeyAction::Char { ch }, false, None, None, true, true).neural_pending);
        }
        let p1 = sess_paged.process_key_with_displayed_stage1_options(&eng_paged, KeyAction::PageNext, false, None, None, true, true);
        assert_eq!((p1.page_index, p1.candidates[0].text.as_str()), (1, "写仅"));
        let sel1 = sess_paged.process_key_with_displayed_stage1_options(&eng_paged, KeyAction::SelectCandidate { index: 1 }, false, None, None, false, true);
        assert_eq!((sel1.committed.as_deref(), eng_paged.user_store_summary().habit_count), (Some("写仅"), 0));

        // After polling Stage-2 (`#1 写仅, #2 写人`), picking #2 commits `写人` and records a habit.
        host.reset_session(sid, true).unwrap();
        let refined = wait_for_refined(&host, sid, fast_type(&host, sid, "wfjr").revision);
        assert_eq!((refined.candidates[0].text.as_str(), refined.candidates[1].text.as_str()), ("写仅", "写人"));
        assert_eq!(sel_fast(&host, sid, 2).committed.as_deref(), Some("写人"));
        let sum = host.engine().user_store_summary();
        assert!(sum.habit_count + sum.personal_entity_count > 0);
    }

    #[test]
    fn test_paging_stage2_cache_hit_digit_routing_and_engine_rev() {
        let host = AsyncEngineHost::new(neural_flip_engine());
        let sid = host.create_session(DecodeConfig { page_size: 1, ..cfg_nolearn() });
        for (keys, top1, top2) in [("wfjr", "写仅", "写人"), ("wfwfwfwfwfjr", "写写写写写仅", "写写写写写人")] {
            host.reset_session(sid, true).unwrap();
            let refined = wait_for_refined(&host, sid, fast_type(&host, sid, keys).revision);
            assert_eq!((refined.neural_pending, refined.page_index, refined.candidates[0].text.as_str()), (false, 0, top1));
            let p1 = key_fast(&host, sid, KeyAction::PageNext);
            assert_eq!((p1.neural_pending, p1.page_index, p1.candidates[0].text.as_str()), (false, 1, top2));
            let p0 = key_fast(&host, sid, KeyAction::PagePrev);
            assert_eq!((p0.neural_pending, p0.page_index, p0.candidates[0].text.as_str()), (false, 0, top1));
        }

        let sid2 = host.create_session(DecodeConfig { page_size: 5, ..cfg_nolearn() });
        fast_type(&host, sid2, "wfjr");
        thread::sleep(Duration::from_millis(25));
        let d2 = key_fast(&host, sid2, KeyAction::Char { ch: '2' });
        assert_eq!((d2.committed.as_deref(), d2.raw_display.as_str()), (Some("写仅"), ""));

        let mut engine = Engine::from_parts(ASYNC_TEST_YAML, ASYNC_TEST_EN, ASYNC_TEST_LM).unwrap();
        let rev0 = engine.engine_revision();
        let mut sess = Session::new(cfg_nolearn());
        for ch in "wfjr".chars() { sess.handle_key(&engine, KeyAction::Char { ch }); }
        assert_eq!(sess.snapshot(&engine).candidates[0].text, "写人");
        engine.set_neural(flip_nn());
        assert!(engine.engine_revision() > rev0 && sess.handle_key(&engine, KeyAction::PagePrev).candidates[0].text == "写仅");
    }

    #[test]
    fn test_phase2a_join_takeover_odd_key_exemption_and_slot_wait() {
        let host = Arc::new(AsyncEngineHost::new(neural_flip_engine()));
        host.set_test_worker_delay_ms(40);
        let cb_count = Arc::new(AtomicU64::new(0));
        let cb_ref = Arc::clone(&cb_count);
        host.set_refined_callback(Some(Arc::new(move |_, _| { cb_ref.fetch_add(1, Ordering::AcqRel); })));
        let sid = host.create_session(cfg_nolearn());

        // Same-gen Space Join suppresses duplicate on_refined; live_context change forces takeover.
        let f = fast_type(&host, sid, "wfjr");
        assert!(f.neural_pending && f.candidates[0].text == "写人" && host.wait_until_in_flight(sid, Some(4), Duration::from_secs(2)));
        let c1 = key_fast(&host, sid, KeyAction::Space);
        assert_eq!((c1.neural_pending, c1.committed.as_deref()), (false, Some("写仅")));
        assert!(host.stats().join_hits >= 1);
        thread::sleep(Duration::from_millis(60));
        assert_eq!(cb_count.load(Ordering::Acquire), 0);
        assert!(host.poll_refined(sid, 0).is_none());

        let joins_before = host.stats().join_hits;
        let f2 = fast_type(&host, sid, "wfjr");
        assert!(host.wait_until_in_flight(sid, Some(f2.revision), Duration::from_secs(2)));
        host.ingest_live_context_text("测试词条");
        let c2 = key_fast(&host, sid, KeyAction::Space);
        assert_eq!((c2.neural_pending, c2.committed.as_deref(), host.stats().join_hits), (false, Some("写仅"), joins_before));
        assert!(host.stats().takeover_hits >= 1);

        // Odd-key IncompleteTail exemption: cross-gen Space takeover + pause-on-odd + continue-to-even paths.
        let host_odd = AsyncEngineHost::new(neural_flip_engine());
        host_odd.set_test_worker_delay_ms(40);
        let sid_odd = host_odd.create_session(cfg_nolearn());
        fast_type(&host_odd, sid_odd, "wf");
        assert!(host_odd.wait_until_in_flight(sid_odd, Some(2), Duration::from_secs(2)));
        let s_odd = key_fast(&host_odd, sid_odd, KeyAction::Char { ch: 'j' });
        assert!(s_odd.neural_pending && host_odd.stats().odd_key_exemptions == 1);
        let c_wfj = key_fast(&host_odd, sid_odd, KeyAction::Space);
        assert!(!c_wfj.neural_pending && c_wfj.committed.is_some() && host_odd.stats().takeover_hits >= 1);

        host_odd.reset_session(sid_odd, true).unwrap();
        let wf2 = fast_type(&host_odd, sid_odd, "wf");
        assert!(host_odd.wait_until_in_flight(sid_odd, Some(wf2.revision), Duration::from_secs(2)));
        let s_odd2 = key_fast(&host_odd, sid_odd, KeyAction::Char { ch: 'j' });
        assert_eq!(host_odd.stats().odd_key_exemptions, 2);
        let r_odd = wait_for_refined(&host_odd, sid_odd, s_odd2.revision);
        assert_eq!((r_odd.revision, r_odd.neural_pending, r_odd.raw_display.as_str()), (s_odd2.revision, false, "wfj"));

        host_odd.reset_session(sid_odd, true).unwrap();
        let wf3 = fast_type(&host_odd, sid_odd, "wf");
        assert!(host_odd.wait_until_in_flight(sid_odd, Some(wf3.revision), Duration::from_secs(2)));
        assert!(key_fast(&host_odd, sid_odd, KeyAction::Char { ch: 'j' }).neural_pending);
        assert_eq!(host_odd.stats().odd_key_exemptions, 3);
        let s_even = key_fast(&host_odd, sid_odd, KeyAction::Char { ch: 'r' });
        assert!(s_even.neural_pending && s_even.candidates[0].text == "写人");
        let r_even = wait_for_refined(&host_odd, sid_odd, s_even.revision);
        assert_eq!((r_even.revision, r_even.candidates[0].text.as_str()), (s_even.revision, "写仅"));

        // Rapid burst typing + immediate Space across delays.
        for delay_ms in [0u64, 5, 25, 0, 10] {
            host_odd.set_test_worker_delay_ms(delay_ms);
            host_odd.reset_session(sid_odd, true).unwrap();
            fast_type(&host_odd, sid_odd, "wfjr");
            let c = key_fast(&host_odd, sid_odd, KeyAction::Space);
            assert_eq!((c.committed.as_deref(), c.neural_pending), (Some("写仅"), false));
        }

        // Checked-out slot wait: worker waits instead of dropping job; set_config / update_default_config keep scratch pooled.
        let host_w = AsyncEngineHost::new(neural_flip_engine());
        let sid_w = host_w.create_session(cfg_nolearn());
        let _idle = host_w.create_session(cfg_nolearn());
        let holder = host_w.spawn_checked_out_hold_for_test(sid_w, Duration::from_millis(30));
        let sw = fast_type(&host_w, sid_w, "wfjr");
        assert!(sw.neural_pending && sw.candidates[0].text == "写人");
        holder.join().unwrap();
        let rw = wait_for_refined(&host_w, sid_w, sw.revision);
        assert_eq!((rw.revision, rw.neural_pending, rw.candidates[0].text.as_str()), (sw.revision, false, "写仅"));
        assert_eq!(host_w.set_config(sid_w, DecodeConfig { page_size: 4, ..cfg_nolearn() }).unwrap().candidates[0].text, "写仅");
        assert!(!host_w.session_has_private_decode_neural_scratch(sid_w));
        host_w.update_default_config(DecodeConfig { page_size: 5, ..cfg_nolearn() }).unwrap();
        assert!(!host_w.session_has_private_decode_neural_scratch(sid_w) && host_w.full_cache_pool_len() <= 2);
    }

    #[test]
    fn test_phase2a_multi_session_2slot_lru_pool_concurrency_stress() {
        let host = Arc::new(AsyncEngineHost::new(neural_flip_engine()));
        host.set_test_worker_delay_ms(3);
        let cfg = DecodeConfig { page_size: 2, ..cfg_nolearn() };
        let sids: Vec<u64> = (0..6).map(|_| host.create_session(cfg.clone())).collect();
        let mut handles: Vec<_> = sids.iter().enumerate().map(|(idx, &sid)| {
            let h = Arc::clone(&host);
            thread::spawn(move || {
                for round in 0..12 {
                    fast_type(&h, sid, "wf");
                    if round % 3 == 0 { thread::sleep(Duration::from_millis(2)); }
                    fast_type(&h, sid, "jr");
                    match (idx + round) % 4 {
                        0 => { let c = key_fast(&h, sid, KeyAction::Space); assert_eq!((c.committed.as_deref(), c.neural_pending), (Some("写仅"), false)); }
                        1 => {
                            assert!(!key_fast(&h, sid, KeyAction::PageNext).neural_pending);
                            assert_eq!(key_fast(&h, sid, KeyAction::Space).committed.as_deref(), Some("写仅"));
                        }
                        2 => assert_eq!(key_fast(&h, sid, KeyAction::Char { ch: '.' }).committed.as_deref(), Some("写仅。")),
                        _ => { key_fast(&h, sid, KeyAction::Backspace); h.reset_session(sid, round % 2 == 0).unwrap(); }
                    }
                    assert!(h.full_cache_pool_len() <= 2);
                }
            })
        }).collect();
        let (h_ephem, cfg_ephem) = (Arc::clone(&host), cfg);
        handles.push(thread::spawn(move || {
            for _ in 0..16 {
                let e = h_ephem.create_session(cfg_ephem.clone());
                fast_type(&h_ephem, e, "wfjr");
                let _ = h_ephem.process_key_fast(e, KeyAction::Space, false);
                assert!(h_ephem.destroy_session(e) && h_ephem.full_cache_pool_len() <= 2);
            }
        }));
        for h in handles { h.join().unwrap(); }
        assert!(host.full_cache_pool_len() <= 2);
        for sid in sids { assert!(host.destroy_session(sid)); }
        thread::sleep(Duration::from_millis(20));
        assert_eq!(host.full_cache_pool_len(), 0);
    }

    #[test]
    fn test_async_host_mohu_zrm_hot_switch_poll_refined_and_scheme_validation() {
        let mohu_yaml = "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n写\t109315\txxaa\n人\t2289348\trfbb\n仅\t92355\trfcc\n";
        let mut engine = Engine::from_parts(ASYNC_TEST_YAML, ASYNC_TEST_EN, ASYNC_TEST_LM).unwrap().with_mohu_zrm_yaml(mohu_yaml).unwrap();
        engine.set_neural(flip_nn());
        let tmp = TempPoolDir::new("mohu");
        let host = AsyncEngineHost::from_engine_and_dirs(Arc::new(engine), tmp.data.clone(), tmp.user.clone());
        let sid = host.create_session(cfg_nolearn());

        let mohu_cfg = DecodeConfig { input_scheme: InputScheme::MohuZrm, ..cfg_nolearn() };
        let tiger_cfg = DecodeConfig { input_scheme: InputScheme::Tiger, ..cfg_nolearn() };
        host.set_default_config_in_memory(mohu_cfg.clone()).unwrap();
        assert!(!tmp.user.join("config.json").exists());

        let f = fast_type(&host, sid, "xxrf");
        assert!(f.neural_pending && f.candidates[0].text == "写人");
        let r = wait_for_refined(&host, sid, f.revision);
        assert_eq!((r.revision, r.neural_pending, r.candidates[0].text.as_str()), (f.revision, false, "写仅"));
        assert!(host.full_cache_pool_len() <= 2);

        host.set_config(sid, tiger_cfg.clone()).unwrap();
        host.reset_session(sid, true).unwrap();
        let ft = fast_type(&host, sid, "wfjr");
        assert_eq!(wait_for_refined(&host, sid, ft.revision).candidates[0].text, "写仅");

        // Unavailable schemes are clamped on load/create/set_config and rejected by update_default_config.
        std::fs::write(tmp.user.join("config.json"), r#"{"input_scheme":"mohu_zrm"}"#).unwrap();
        let host_t = AsyncEngineHost::from_engine_and_dirs(Arc::new(Engine::from_parts(ASYNC_TEST_YAML, ASYNC_TEST_EN, ASYNC_TEST_LM).unwrap()), tmp.data.clone(), tmp.user.clone());
        assert_eq!(host_t.default_config().input_scheme, InputScheme::Tiger);
        assert!(host_t.update_default_config(mohu_cfg.clone()).is_err());
        let sc = host_t.create_session(mohu_cfg.clone());
        assert_eq!((host_t.get_config(sc).unwrap().input_scheme, host_t.set_config(sc, mohu_cfg).unwrap().config.input_scheme), (InputScheme::Tiger, InputScheme::Tiger));

        let host_m = AsyncEngineHost::new(Arc::new(Engine::from_parts_for_scheme(mohu_yaml, ASYNC_TEST_EN, ASYNC_TEST_LM, InputScheme::MohuZrm).unwrap()));
        let sm = host_m.create_session(tiger_cfg.clone());
        assert_eq!((host_m.default_config().input_scheme, host_m.get_config(sm).unwrap().input_scheme, host_m.set_config(sm, tiger_cfg).unwrap().config.input_scheme),
            (InputScheme::MohuZrm, InputScheme::MohuZrm, InputScheme::MohuZrm));
    }

    #[test]
    fn test_rb5_worker_cannot_publish_stale_snapshot_under_fresh_revision() {
        let engine = neural_flip_engine();
        let host = AsyncEngineHost::new(Arc::clone(&engine));
        let notified = Arc::new(AtomicU64::new(0));
        let notified_cb = Arc::clone(&notified);
        host.set_refined_callback(Some(Arc::new(move |_, rev| { notified_cb.store(rev, Ordering::Release); })));
        let sid = host.create_session(DecodeConfig { enable_user_learning: true, ..DecodeConfig::default() });

        // Case 1: Store advances after commit_refined_neural_output, before publication -> must drop!
        let (eb, rb, hf) = (Arc::new(Barrier::new(2)), Arc::new(Barrier::new(2)), Arc::new(AtomicBool::new(false)));
        let (eb2, rb2, hf2) = (Arc::clone(&eb), Arc::clone(&rb), Arc::clone(&hf));
        host.set_test_post_commit_hook(Some(Arc::new(move || { if !hf2.swap(true, Ordering::AcqRel) { eb2.wait(); rb2.wait(); } })));
        assert!(fast_type(&host, sid, "wfjr").neural_pending);
        eb.wait();
        engine.user_store().record_personal_entity("wfjr", "写人", Some(3.0));
        rb.wait();
        thread::sleep(Duration::from_millis(40));
        assert_eq!(notified.load(Ordering::Acquire), 0);
        assert!(host.poll_refined(sid, 0).is_none());

        // Case 2: Clean publication at R+1, then store advances to R+2 before poll_refined -> rejected!
        host.set_test_post_commit_hook(None);
        host.reset_session(sid, true).unwrap();
        let f2 = fast_type(&host, sid, "wfjr");
        let deadline = Instant::now() + Duration::from_secs(3);
        while notified.load(Ordering::Acquire) < f2.revision {
            assert!(Instant::now() < deadline);
            thread::sleep(Duration::from_millis(2));
        }
        engine.user_store().forget_habit("wfjr").unwrap();
        assert!(host.poll_refined(sid, 0).is_none());
    }

    #[test]
    fn test_amend_mode_disables_odd_key_exemption_and_post_pin_path_a_join() {
        let yaml = "...\n开\t500000\tka\n开\t500000\tkafq\n发\t450000\tfa\n发\t450000\tfabg\n设\t350000\tfa\n设\t350000\tfas\n设\t350000\tfasw\n社\t250000\tfa\n社\t250000\tfas\n社\t250000\tfasq\n账\t400000\tzh\n长\t300000\tzh\n";
        let lm = "U\t开\t-4.0\nU\t发\t-4.1\nU\t设\t-4.6\nU\t社\t-4.9\nU\t账\t-4.2\nU\t长\t-4.5\nB\t开发\t-1.1\nW\t开发\t2.2\nB\t开设\t-1.3\nW\t开设\t1.9\nB\t开社\t-2.4\nB\t设账\t-1.2\nB\t设长\t-2.6\n";
        let mut engine = Engine::from_parts(yaml, ASYNC_TEST_EN, lm).unwrap();
        let nn = TinyTransformerLm::from_bytes(build_deterministic_tgrnn03_for_chars(
            [fusion_params(1.0, 0.0, 20.0); 4], &['开', '发', '设', '社', '账', '长'], &[('长', 10.0)],
        )).unwrap();
        engine.set_neural(nn);
        let host = AsyncEngineHost::new(Arc::new(engine));
        host.set_test_worker_delay_ms(35);
        let sid = host.create_session(DecodeConfig { enable_smart_amend: true, ..cfg_nolearn() });

        // Entering SlotFocus & 4-code auto-pin disables odd-key exemption and refines post-pin sentence.
        fast_type(&host, sid, "kafazh");
        let focused = key_fast(&host, sid, KeyAction::FocusAmendSpan { span_index: 1 });
        assert_eq!(focused.amend_ui.as_ref().unwrap().phase, AmendPhase::SlotFocus);
        let aux1 = key_fast(&host, sid, KeyAction::Char { ch: 's' });
        assert!(aux1.amend_ui.as_ref().unwrap().phase == AmendPhase::SlotFocus && !aux1.neural_pending);
        assert_eq!(host.stats().odd_key_exemptions, 0);
        let aux2 = key_fast(&host, sid, KeyAction::Char { ch: 'w' });
        assert_eq!(
            (aux2.amend_ui.as_ref().unwrap().phase, aux2.candidates[0].text.as_str(), aux2.neural_pending, host.stats().odd_key_exemptions),
            (AmendPhase::Normal, "开设账", true, 0)
        );
        let refined = wait_for_refined(&host, sid, aux2.revision);
        assert_eq!((refined.amend_ui.as_ref().unwrap().phase, refined.candidates[0].text.as_str()), (AmendPhase::Normal, "开设长"));

        // Path-A Join: Space while post-pin Stage-2 refinement is in flight joins worker and commits Stage-2 `开设长`.
        host.reset_session(sid, true).unwrap();
        let joins_before = host.stats().join_hits;
        fast_type(&host, sid, "kafazh");
        key_fast(&host, sid, KeyAction::FocusAmendSpan { span_index: 1 });
        key_fast(&host, sid, KeyAction::Char { ch: 's' });
        let aux2_f = key_fast(&host, sid, KeyAction::Char { ch: 'w' });
        assert!(aux2_f.neural_pending && aux2_f.candidates[0].text == "开设账" && host.wait_until_in_flight(sid, Some(aux2_f.revision), Duration::from_secs(2)));
        let c = key_fast(&host, sid, KeyAction::Space);
        assert_eq!((c.committed.as_deref(), c.neural_pending, host.stats().odd_key_exemptions), (Some("开设长"), false, 0));
        assert!(host.stats().join_hits > joins_before);
    }

    #[test]
    fn test_p1_3_override_wysiwyg_rounds1_to_8_guards() {
        // R1: Unrelated Pin preserves unpolled Stage-1 WYSIWYG #2; Hide blocks stale displayed #2.
        let h1 = AsyncEngineHost::new(neural_flip_engine());
        let s1 = h1.create_session(DecodeConfig { enable_user_learning: true, enable_fast_phrases: false, ..DecodeConfig::default() });
        let f1 = fast_type(&h1, s1, "wfjr");
        assert!(f1.neural_pending && f1.candidates[0].text == "写人" && f1.candidates[1].text == "写仅");
        h1.pin_candidate_at(InputScheme::Tiger, "jg", "个", 1).unwrap();
        assert_eq!(sel_fast(&h1, s1, 2).committed.as_deref(), Some("写仅"));
        assert_eq!(fast_type(&h1, s1, "wfjr").candidates[1].text, "写人");
        h1.hide_candidate(InputScheme::Tiger, Some("wfjr"), "写人").unwrap();
        let blocked = sel_fast(&h1, s1, 2);
        assert!(blocked.committed.is_none() && blocked.candidates.iter().all(|c| c.text != "写人"));

        // R2-#1: Acked Stage-2 #2 (`写人`) stays WYSIWYG after out-of-band Pin reorders list.
        // R3-#1: Unacked page-0 #1 after unrelated Pin still matches Space (Stage-2 `写仅`).
        // R3-#2 & R3-#3: Explicit snapshot() and sync Right refresh update display anchor & drop stale refined_exact_cache.
        let h2 = AsyncEngineHost::new(neural_flip_engine());
        let s2 = h2.create_session(cfg_nolearn());
        let r2 = wait_for_refined(&h2, s2, fast_type(&h2, s2, "wfjr").revision);
        assert_eq!((r2.candidates[0].text.as_str(), r2.candidates[1].text.as_str()), ("写仅", "写人"));
        h2.pin_candidate_at(InputScheme::Tiger, "wfjr", "写人", 1).unwrap();
        assert_eq!(sel_fast(&h2, s2, 2).committed.as_deref(), Some("写人"));
        h2.unpin_candidate(InputScheme::Tiger, "wfjr", "写人").unwrap();

        let s_r3_1 = h2.create_session(cfg_nolearn());
        assert!(fast_type(&h2, s_r3_1, "wfjr").neural_pending);
        h2.pin_candidate_at(InputScheme::Tiger, "jg", "个", 1).unwrap();
        assert_eq!(sel_fast(&h2, s_r3_1, 1).committed.as_deref(), Some("写仅"));

        let s_r3_2 = h2.create_session(cfg_nolearn());
        wait_for_refined(&h2, s_r3_2, fast_type(&h2, s_r3_2, "wfjr").revision);
        h2.pin_candidate_at(InputScheme::Tiger, "wfjr", "写人", 1).unwrap();
        let ref2 = h2.snapshot(s_r3_2).unwrap();
        assert_eq!((ref2.candidates[0].text.as_str(), ref2.candidates[1].text.as_str()), ("写人", "写仅"));
        assert_eq!(sel_fast(&h2, s_r3_2, 2).committed.as_deref(), Some("写仅"));
        h2.unpin_candidate(InputScheme::Tiger, "wfjr", "写人").unwrap();

        let s_r3_3 = h2.create_session(cfg_nolearn());
        wait_for_refined(&h2, s_r3_3, fast_type(&h2, s_r3_3, "wfjr").revision);
        h2.pin_candidate_at(InputScheme::Tiger, "wfjr", "写人", 1).unwrap();
        let synced = h2.process_key(s_r3_3, KeyAction::Right, false).unwrap();
        assert_eq!((synced.candidates[0].text.as_str(), synced.candidates[1].text.as_str()), ("写人", "写仅"));
        h2.pin_candidate_at(InputScheme::Tiger, "jg", "个", 1).unwrap();
        assert_eq!(h2.process_key(s_r3_3, KeyAction::SelectCandidate { index: 2 }, false).unwrap().committed.as_deref(), Some("写仅"));

        // R2-#2: Traditional partial selection preserves remaining suffix keys even when full-buffer Pin shares text.
        let h_trad = AsyncEngineHost::new(neural_flip_engine());
        let s_trad = h_trad.create_session(DecodeConfig { traditional_output: true, page_size: 16, ..cfg_nolearn() });
        let f_trad = fast_type(&h_trad, s_trad, "wfjr");
        let p_idx = f_trad.candidates.iter().position(|c| c.text == "寫" && c.consumed_keys == 2).unwrap();
        h_trad.pin_candidate_at(InputScheme::Tiger, "wfjr", "写", 1).unwrap();
        let after_p = sel_fast(&h_trad, s_trad, p_idx + 1);
        assert_eq!((after_p.committed.as_deref(), after_p.active_key_count, after_p.raw_display.as_str()), (Some("寫"), 2, "jr"));

        // R4-#3: handle_sequence_fast("2") respects displayed list before out-of-band Pin.
        let eng_seq = Engine::from_parts(ASYNC_TEST_YAML, ASYNC_TEST_EN, ASYNC_TEST_LM).unwrap();
        let mut sess_seq = Session::new(cfg_nolearn());
        assert_eq!(sess_seq.handle_sequence_fast(&eng_seq, "jr").candidates[1].text, "仅");
        eng_seq.pin_candidate_at(InputScheme::Tiger, "jr", "仅", 1).unwrap();
        assert_eq!(sess_seq.handle_sequence_fast(&eng_seq, "2").committed.as_deref(), Some("仅"));

        // R4-#4: Unpinning ZH over English + snapshot/refresh_snapshot updates routing so digit '1' extends `rust1`.
        let (en_y, en_e, en_l) = ("...\n测\t1000\tru\n试\t1000\tst\n", "rust\trust\t-3.0\t1\n", "U\t测\t-5.0\nU\t试\t-5.0\n");
        let h_en = AsyncEngineHost::new(Arc::new(Engine::from_parts(en_y, en_e, en_l).unwrap()));
        let s_en = h_en.create_session(cfg_nolearn());
        h_en.pin_candidate_at(InputScheme::Tiger, "rust", "测试", 1).unwrap();
        assert_eq!(fast_type(&h_en, s_en, "rust").candidates[0].text, "测试");
        h_en.unpin_candidate(InputScheme::Tiger, "rust", "测试").unwrap();
        assert_eq!(h_en.snapshot(s_en).unwrap().candidates[0].text, "rust");
        let d1 = h_en.process_key(s_en, KeyAction::Char { ch: '1' }, false).unwrap();
        assert_eq!((d1.committed, d1.raw_display.as_str()), (None, "rust1"));

        let eng_en2 = Engine::from_parts(en_y, en_e, en_l).unwrap();
        let mut sess_en2 = Session::new(cfg_nolearn());
        eng_en2.pin_candidate_at(InputScheme::Tiger, "rust", "测试", 1).unwrap();
        sess_en2.handle_sequence_fast(&eng_en2, "rust");
        eng_en2.unpin_candidate(InputScheme::Tiger, "rust", "测试").unwrap();
        assert_eq!(sess_en2.refresh_snapshot(&eng_en2).candidates[0].text, "rust");
        let d2 = sess_en2.handle_key(&eng_en2, KeyAction::Char { ch: '1' });
        assert_eq!((d2.committed, d2.raw_display.as_str()), (None, "rust1"));

        // R7-#3: No-op and changed sync_context preserve unacked Stage-1 #2 (`写仅`).
        let h8 = AsyncEngineHost::new(neural_flip_engine());
        for ctx in ["", "我"] {
            let s8 = h8.create_session(cfg_nolearn());
            assert!(fast_type(&h8, s8, "wfjr").neural_pending);
            assert!(h8.sync_context(s8, ctx));
            assert_eq!(sel_fast(&h8, s8, 2).committed.as_deref(), Some("写仅"));
        }

        // R8-#3: Changed sync_context in Amend SlotFocus preserves AmendState & pins replacement instead of committing.
        let s9 = h8.create_session(DecodeConfig { enable_smart_amend: true, ..cfg_nolearn() });
        for ch in "wfjr".chars() { h8.process_key(s9, KeyAction::Char { ch }, false).unwrap(); }
        let locked = h8.process_key(s9, KeyAction::Left, false).unwrap();
        assert!(locked.amend_ui.as_ref().is_some_and(|u| u.digit_pins_only && u.phase == AmendPhase::SlotFocus));
        let repl = locked.candidates[0].text.clone();
        assert!(h8.sync_context(s9, "我") && h8.is_in_amend_mode(s9));
        let after9 = h8.process_key(s9, KeyAction::SelectCandidate { index: 1 }, false).unwrap();
        assert_eq!((after9.committed, after9.active_key_count), (None, 4));
        assert!(after9.candidates[0].text.ends_with(&repl));
    }

    #[test]
    fn test_poll_refined_unacked_and_ack_refined_two_phase_handshake() {
        let host = AsyncEngineHost::new(neural_flip_engine());
        let sid = host.create_session(cfg_nolearn());
        let wait_unacked = |after_rev: u64| {
            let deadline = Instant::now() + Duration::from_secs(3);
            loop {
                if let Some(s) = host.poll_refined_unacked(sid, after_rev) { return s; }
                assert!(Instant::now() < deadline, "timed out waiting for poll_refined_unacked");
                thread::sleep(Duration::from_millis(1));
            }
        };

        // 1. Delivered via poll_refined_unacked but NOT acked -> `#2` keeps Stage-1 WYSIWYG (`写仅`).
        let f1 = fast_type(&host, sid, "wfjr");
        assert!(f1.neural_pending && f1.candidates[0].text == "写人" && f1.candidates[1].text == "写仅");
        let r1 = wait_unacked(f1.revision);
        assert_eq!((r1.revision, r1.neural_pending, r1.candidates[0].text.as_str(), r1.candidates[1].text.as_str()),
            (f1.revision, false, "写仅", "写人"));
        assert!(host.poll_refined_unacked(sid, 0).is_none());
        assert!(!host.ack_refined(sid, f1.revision + 1));
        assert_eq!(sel_fast(&host, sid, 2).committed.as_deref(), Some("写仅"));
        assert!(!host.ack_refined(sid, f1.revision));

        // 2. Delivered via poll_refined_unacked AND acked -> `#2` switches to Stage-2 (`写人`).
        let f2 = fast_type(&host, sid, "wfjr");
        let r2 = wait_unacked(f2.revision);
        assert_eq!((r2.revision, r2.candidates[0].text.as_str(), r2.candidates[1].text.as_str()),
            (f2.revision, "写仅", "写人"));
        assert!(host.ack_refined(sid, f2.revision));
        assert_eq!(sel_fast(&host, sid, 2).committed.as_deref(), Some("写人"));
    }

    #[test]
    fn test_amend_select_candidate_matching_uses_pooled_scratch_in_slot_focus() {
        let yaml = "...\n开\t500000\tka\n开\t500000\tkafq\n发\t450000\tfa\n发\t450000\tfabg\n设\t350000\tfa\n设\t350000\tfas\n社\t250000\tfa\n社\t250000\tfas\n";
        let lm = "U\t开\t-4.0\nU\t发\t-4.1\nU\t设\t-4.6\nU\t社\t-4.9\nB\t开发\t-1.1\nW\t开发\t2.2\nB\t开设\t-1.3\nW\t开设\t1.9\nB\t开社\t-2.4\n";
        let mut engine = Engine::from_parts(yaml, ASYNC_TEST_EN, lm).unwrap();
        let nn = TinyTransformerLm::from_bytes(build_deterministic_tgrnn03_for_chars(
            [fusion_params(1.0, 0.0, 20.0); 4], &['开', '发', '设', '社'], &[('发', 8.0), ('社', 8.0)],
        )).unwrap();
        engine.set_neural(nn);
        let host = AsyncEngineHost::new(Arc::new(engine));
        let sid = host.create_session(DecodeConfig { enable_smart_amend: true, ..cfg_nolearn() });

        fast_type(&host, sid, "kafa");
        let focused = key_fast(&host, sid, KeyAction::FocusAmendSpan { span_index: 1 });
        assert_eq!(focused.amend_ui.as_ref().unwrap().phase, AmendPhase::SlotFocus);
        let aux1 = key_fast(&host, sid, KeyAction::Char { ch: 's' });
        assert_eq!(aux1.amend_ui.as_ref().unwrap().phase, AmendPhase::SlotFocus);

        // Selecting "社" via `select_candidate_matching` pins it cleanly and reuses FullCachePool.
        let pinned = host.select_candidate_matching(sid, "社", None).unwrap();
        assert_eq!(pinned.amend_ui.as_ref().unwrap().phase, AmendPhase::Normal);
        assert_eq!((pinned.committed.as_deref(), pinned.candidates[0].text.as_str()), (None, "开社"));
        assert!(!host.session_has_private_decode_neural_scratch(sid));
        assert!(host.full_cache_pool_len() <= 2);
    }

    #[test]
    fn test_p0_1_foreground_preedit_paths_never_leak_private_decode_neural_scratch() {
        let yaml = concat!(
            "...\n",
            "写\t500000\twf\n",
            "人\t500000\tjr\n",
            "仅\t100000\tjr\n",
            "个\t500000\tjg\n",
            "逛\t600000\tmnu\n",
            "案\t600000\tam\n",
            "奔\t500000\tmn\n",
            "扪\t500000\tuam\n",
        );
        let lm = concat!(
            "U\t写\t-4.0\nU\t人\t-4.0\nU\t仅\t-5.0\nU\t个\t-4.0\n",
            "U\t逛\t-3.5\nU\t案\t-3.5\nU\t奔\t-4.5\nU\t扪\t-4.5\n",
            "B\t写人\t-1.5\nB\t写仅\t-2.0\nB\t写个\t-1.5\n",
            "B\t逛案\t-0.8\nW\t逛案\t2.5\nB\t奔扪\t-1.8\n",
        );
        let mut engine = Engine::from_parts(yaml, ASYNC_TEST_EN, lm).unwrap();
        let nn = TinyTransformerLm::from_bytes(build_deterministic_tgrnn03_for_chars(
            [fusion_params(1.0, 0.0, 20.0); 4],
            &['写', '人', '仅', '个', '逛', '案', '奔', '扪'],
            &[('仅', 8.0)],
        )).unwrap();
        engine.set_neural(nn);
        let host = AsyncEngineHost::new(Arc::new(engine));
        let sid = host.create_session(DecodeConfig { enable_smart_amend: true, ..cfg_nolearn() });

        // (a) SlotDraft auto-splice (`Backspace` + replacement letter) via `process_key_fast`.
        fast_type(&host, sid, "wfjr");
        let focused = key_fast(&host, sid, KeyAction::FocusAmendSpan { span_index: 1 });
        assert_eq!(focused.amend_ui.as_ref().unwrap().phase, AmendPhase::SlotFocus);
        assert!(!host.session_has_private_decode_neural_scratch(sid));
        let drafted = key_fast(&host, sid, KeyAction::Backspace);
        assert!(drafted.amend_ui.as_ref().unwrap().editing_raw);
        let spliced = key_fast(&host, sid, KeyAction::Char { ch: 'g' });
        assert_eq!((spliced.raw_display.as_str(), spliced.amend_ui.as_ref().unwrap().editing_raw), ("wfjg", false));
        assert!(!host.session_has_private_decode_neural_scratch(sid));

        // Exit SlotFocus via Escape & Right must also keep `decode_cache.neural_scratch` unallocated.
        let exited = key_fast(&host, sid, KeyAction::Escape);
        assert_eq!(exited.amend_ui.as_ref().unwrap().phase, AmendPhase::Normal);
        assert!(!host.session_has_private_decode_neural_scratch(sid));

        // (b) `[` / `]` boundary nudge via `process_key_fast`.
        host.reset_session(sid, true).unwrap();
        fast_type(&host, sid, "mnuam");
        let f_reseg = key_fast(&host, sid, KeyAction::FocusAmendSpan { span_index: 0 });
        assert_eq!(f_reseg.amend_ui.as_ref().unwrap().phase, AmendPhase::SlotFocus);
        let nudged_left = key_fast(&host, sid, KeyAction::Char { ch: '[' });
        assert_eq!(nudged_left.amend_ui.as_ref().unwrap().focus_surface, "奔");
        assert!(!host.session_has_private_decode_neural_scratch(sid));
        let nudged_right = key_fast(&host, sid, KeyAction::Char { ch: ']' });
        assert_eq!(nudged_right.amend_ui.as_ref().unwrap().focus_surface, "逛");
        assert!(!host.session_has_private_decode_neural_scratch(sid));
        let _ = key_fast(&host, sid, KeyAction::Escape);
        assert!(!host.session_has_private_decode_neural_scratch(sid));

        // (c) Normal no-op `Right` (both before and after Stage-2 refinement).
        host.reset_session(sid, true).unwrap();
        let f_wfjr = fast_type(&host, sid, "wfjr");
        assert!(f_wfjr.neural_pending);
        let right_pre = key_fast(&host, sid, KeyAction::Right);
        assert_eq!(right_pre.raw_display, "wfjr");
        assert!(!host.session_has_private_decode_neural_scratch(sid));
        let refined = wait_for_refined(&host, sid, right_pre.revision);
        assert_eq!(refined.candidates[0].text, "写仅");
        let right_post = key_fast(&host, sid, KeyAction::Right);
        assert_eq!((right_post.candidates[0].text.as_str(), right_post.neural_pending), ("写仅", false));
        assert!(!host.session_has_private_decode_neural_scratch(sid));
        assert!(host.full_cache_pool_len() <= 2);
    }
}
