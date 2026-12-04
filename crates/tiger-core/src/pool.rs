//! Production multi-session LRU pool with bounded live-context entity ingestion.

use std::collections::HashMap;
use tiger_types::{DecodeConfig, KeyAction, SessionSnapshot};

use crate::lm::is_cjk_char;
use crate::session::Session;
use crate::Engine;

/// Maximum number of concurrently active input sessions retained in `SessionPool`.
pub const MAX_ACTIVE_SESSIONS: usize = 32;

/// Maximum number of ephemeral live-context entities retained in `SessionPool`.
pub const MAX_LIVE_ENTITIES: usize = 256;

struct SessionSlot {
    session: Session,
    last_used_tick: u64,
}

/// Bounded LRU pool managing multiple host-window `Session`s and ephemeral live-context entities.
pub struct SessionPool {
    next_session_id: u64,
    tick: u64,
    sessions: HashMap<u64, SessionSlot>,
    live_entities: HashMap<String, f64>,
    live_entity_ticks: HashMap<String, u64>,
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
            live_entities: HashMap::new(),
            live_entity_ticks: HashMap::new(),
        }
    }

    fn bump_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    /// Create a new `Session` bound to `app_id`, evicting the least-recently-used session if
    /// `MAX_ACTIVE_SESSIONS` has been reached.
    pub fn create_session(&mut self, app_id: Option<String>, config: DecodeConfig) -> u64 {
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
                session: Session::with_app_id(config, app_id),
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
        let live_ref = if secure_input || self.live_entities.is_empty() {
            None
        } else {
            Some(&self.live_entities)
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
                    self.upsert_live_entity(entity, 1.15);
                    ingested += 1;
                } else if run_len > 6 {
                    // For longer CJK runs, capture sliding 2..=4 char windows (capped per run).
                    let mut run_added = 0usize;
                    'outer: for wlen in [4usize, 3, 2] {
                        for pos in start..=(idx - wlen) {
                            let entity: String = chars[pos..pos + wlen].iter().collect();
                            self.upsert_live_entity(entity, 0.95);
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
                    self.upsert_live_entity(entity, 1.25);
                    ingested += 1;
                }
            } else {
                idx += 1;
            }
        }

        ingested
    }

    fn upsert_live_entity(&mut self, entity: String, base_bonus: f64) {
        let now = self.bump_tick();
        if let Some(existing) = self.live_entities.get_mut(&entity) {
            *existing = (*existing + 0.15).min(2.2);
            self.live_entity_ticks.insert(entity, now);
            return;
        }

        if self.live_entities.len() >= MAX_LIVE_ENTITIES {
            if let Some(oldest_key) = self
                .live_entity_ticks
                .iter()
                .min_by_key(|(_, &t)| t)
                .map(|(k, _)| k.clone())
            {
                self.live_entities.remove(&oldest_key);
                self.live_entity_ticks.remove(&oldest_key);
            }
        }

        self.live_entities.insert(entity.clone(), base_bonus);
        self.live_entity_ticks.insert(entity, now);
    }

    /// Clear all ephemeral live-context entities.
    pub fn clear_live_context(&mut self) {
        self.live_entities.clear();
        self.live_entity_ticks.clear();
    }

    /// Current number of ephemeral live-context entities stored in the pool.
    pub fn live_entity_count(&self) -> usize {
        self.live_entities.len()
    }
}

#[inline]
fn is_ascii_ident_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}
