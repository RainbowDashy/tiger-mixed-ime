#![forbid(unsafe_code)]

//! Pure safe Rust WebAssembly runtime for the Cloudflare Pages (`*.pages.dev`) demo site.
//! Mirrors `tiger-server`'s JSON API inside a browser Web Worker, with dynamic hot-mounting
//! of `TGRLM04` 5-gram and `Tiger-Qwen-BPE-8L` (`TGRNN02`) Stage-2 neural reranker binaries.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tiger_core::fivegram::FivegramLm;
use tiger_core::neural::TinyTransformerLm;
use tiger_core::{Engine, SessionPool};
use tiger_types::{
    CharCodeInfo, DecodeConfig, EngineStats, KeyAction, PackInfo, SessionSnapshot,
    UpsertPhraseRequest, UserStoreSummary, UserSyncSnapshot,
};
use wasm_bindgen::prelude::*;

#[derive(Debug, Serialize)]
struct InitResponse {
    stats: EngineStats,
    snapshot: SessionSnapshot,
    scenarios: Value,
    user_store: UserStoreSummary,
}

#[derive(Debug, Deserialize)]
struct BatchKeysRequest {
    sequence: String,
    #[serde(default)]
    reset_first: bool,
    #[serde(default)]
    commit_at_end: bool,
}

#[derive(Debug, Serialize)]
struct BatchKeysResponse {
    steps: Vec<SessionSnapshot>,
    final_snapshot: SessionSnapshot,
}

#[derive(Debug, Deserialize)]
struct ResetRequest {
    #[serde(default)]
    clear_history: bool,
}

#[derive(Debug, Deserialize)]
struct LookupRequest {
    text: String,
    #[serde(default)]
    enable_stem2: Option<bool>,
}

#[derive(Debug, Serialize)]
struct LookupResponse {
    chars: Vec<CharCodeInfo>,
    hint: String,
}

#[derive(Debug, Deserialize)]
struct DeletePhraseRequest {
    id: i64,
}

#[derive(Debug, Deserialize)]
struct ClearHabitsRequest {
    #[serde(default)]
    clear_phrases: bool,
    #[serde(default)]
    clear_notebook: bool,
}

#[derive(Debug, Deserialize)]
struct TogglePackRequest {
    id: String,
    enabled: bool,
}

#[derive(Debug, Serialize)]
struct TogglePackResponse {
    packs: Vec<PackInfo>,
    enabled_packs: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct ForgetHabitRequest {
    query: String,
}

#[derive(Debug, Serialize)]
struct ForgetHabitResponse {
    deleted: usize,
    summary: UserStoreSummary,
}

#[derive(Debug, Deserialize)]
struct LiveContextRequest {
    text: String,
}

#[derive(Debug, Serialize)]
struct LiveContextResponse {
    count: usize,
    total: usize,
}

#[derive(Debug, Default, Deserialize)]
struct PollRefinedRequest {
    #[serde(default)]
    after_revision: u64,
}

#[derive(Debug, Serialize)]
struct PollRefinedResponse {
    ready: bool,
    snapshot: Option<SessionSnapshot>,
}

fn map_sequence_char(ch: char) -> Option<KeyAction> {
    match ch {
        '\r' => None,
        ' ' => Some(KeyAction::Space),
        '⌫' | '\u{0008}' => Some(KeyAction::Backspace),
        '\n' => Some(KeyAction::Enter),
        '\u{001b}' => Some(KeyAction::Escape),
        c => Some(KeyAction::Char { ch: c }),
    }
}

fn sync_clock(now_unix_secs: f64) {
    #[cfg(target_arch = "wasm32")]
    {
        if now_unix_secs.is_finite() && now_unix_secs > 0.0 {
            tiger_core::set_now_unix_secs(now_unix_secs as u64);
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = now_unix_secs;
    }
}

#[wasm_bindgen]
pub struct TigerWasmSandbox {
    engine: Engine,
    pool: SessionPool,
    session_id: u64,
    scenarios: Value,
    pending_refined: Option<SessionSnapshot>,
    unrefined_stage1_displayed: bool,
}

#[wasm_bindgen]
impl TigerWasmSandbox {
    /// Initialize the sandbox from compiled `core.tigerdict` (`TGRDCT01`) bytes and companion TSVs.
    #[wasm_bindgen(constructor)]
    pub fn new(
        core_bytes: &[u8],
        roots_tsv: &str,
        quick_symbols_tsv: &str,
        pinyin_tsv: &str,
        scenarios_json: &str,
        now_unix_secs: f64,
    ) -> Result<TigerWasmSandbox, JsValue> {
        sync_clock(now_unix_secs);
        let engine = Engine::from_compiled_bytes(core_bytes, roots_tsv, quick_symbols_tsv, pinyin_tsv)
            .map_err(|e| JsValue::from_str(&e))?;
        let mut pool = SessionPool::new();
        let session_id = pool.create_session(DecodeConfig::default());
        let scenarios = serde_json::from_str::<Value>(scenarios_json).unwrap_or_else(|_| json!([]));
        Ok(Self {
            engine,
            pool,
            session_id,
            scenarios,
            pending_refined: None,
            unrefined_stage1_displayed: false,
        })
    }

    /// Hot-mount a `TGRLM04` / `TCSKNM03` 5-gram binary and return updated `EngineStats` JSON.
    pub fn mount_fivegram(&mut self, bytes: Vec<u8>, filename: &str) -> Result<String, JsValue> {
        let fg = FivegramLm::from_bytes(bytes).map_err(|e| JsValue::from_str(&e))?;
        let name = (!filename.trim().is_empty()).then_some(filename.trim());
        self.engine.set_fivegram_with_name(fg, name);
        self.pending_refined = None;
        self.unrefined_stage1_displayed = false;
        if let Some(sess) = self.pool.get_session_mut(self.session_id) {
            let cfg = sess.config().clone();
            let _ = sess.set_config(&self.engine, cfg);
        }
        serde_json::to_string(&self.engine.stats()).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Hot-mount a `TGRNN02` / `TGRNN01` neural reranker binary and return updated `EngineStats` JSON.
    pub fn mount_neural(&mut self, bytes: Vec<u8>, filename: &str) -> Result<String, JsValue> {
        let nn = TinyTransformerLm::from_bytes(bytes).map_err(|e| JsValue::from_str(&e))?;
        let name = (!filename.trim().is_empty()).then_some(filename.trim());
        self.engine.set_neural_with_name(nn, name);
        self.pending_refined = None;
        self.unrefined_stage1_displayed = false;
        serde_json::to_string(&self.engine.stats()).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Register an extra dictionary pack in-memory from manifest JSON and optional EN/ZH TSV text.
    /// Returns the registered `PackInfo` JSON.
    pub fn register_pack(
        &self,
        manifest_json: &str,
        en_tsv: Option<String>,
        zh_tsv: Option<String>,
    ) -> Result<String, JsValue> {
        let info = self
            .engine
            .register_pack_from_tsv(manifest_json, en_tsv.as_deref(), zh_tsv.as_deref())
            .map_err(|e| JsValue::from_str(&e))?;
        serde_json::to_string(&info).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Return current `EngineStats` JSON.
    pub fn stats_json(&self) -> Result<String, JsValue> {
        serde_json::to_string(&self.engine.stats()).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Return discovered extra dictionary packs (`Vec<PackInfo>`) as JSON.
    pub fn list_packs_json(&self) -> Result<String, JsValue> {
        serde_json::to_string(&self.engine.list_packs())
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Toggle an extra dictionary pack by ID and return `{ packs, enabled_packs }` JSON.
    pub fn toggle_pack_json(&mut self, pack_id: &str, enabled: bool) -> Result<String, JsValue> {
        self.toggle_pack_inner(pack_id, enabled)
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Replace the active enabled pack IDs (`["developer", ...]`) and return `{ packs, enabled_packs }` JSON.
    pub fn set_enabled_packs_json(&mut self, pack_ids_json: &str) -> Result<String, JsValue> {
        let pack_ids: Vec<String> = serde_json::from_str(pack_ids_json)
            .map_err(|e| JsValue::from_str(&format!("Invalid pack_ids JSON: {e}")))?;
        self.set_enabled_packs_inner(pack_ids)
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Forget learned user habits / personal entities matching `query` and return `{ deleted, summary }` JSON.
    pub fn forget_user_habit_json(&mut self, query: &str) -> Result<String, JsValue> {
        self.forget_user_habit_inner(query)
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Handle any `tiger-server`-compatible HTTP API call (`method`, `path`, `body_json`) in-process.
    pub fn handle_api(
        &mut self,
        method: &str,
        path: &str,
        body_json: &str,
        now_unix_secs: f64,
    ) -> Result<String, JsValue> {
        sync_clock(now_unix_secs);
        self.dispatch_api(method, path, body_json)
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Run Stage-2 neural refinement for `target_revision` if the session is still at that revision.
    pub fn refine_pending(&mut self, target_revision: f64, now_unix_secs: f64) -> Option<String> {
        sync_clock(now_unix_secs);
        let rev = target_revision.max(0.0) as u64;
        let live = self.pool.live_entities().cloned();
        let sess = self.pool.get_session_mut(self.session_id)?;
        if sess.revision() != rev {
            return None;
        }
        let refined = sess.refine_pending_neural(&self.engine, live.as_ref(), None)?;
        self.unrefined_stage1_displayed = false;
        self.pending_refined = Some(refined.clone());
        serde_json::to_string(&refined).ok()
    }
}

impl TigerWasmSandbox {
    fn toggle_pack_inner(&mut self, pack_id: &str, enabled: bool) -> Result<String, String> {
        let id = pack_id.trim().to_string();
        if id.is_empty() {
            return Err("Pack id must not be empty".to_string());
        }
        let known_packs = self.engine.list_packs();
        if !known_packs.iter().any(|p| p.id == id) {
            return Err(format!("Unknown pack id: {id}"));
        }
        let mut enabled_packs = self
            .pool
            .get_session(self.session_id)
            .map(|s| s.config().enabled_packs.clone())
            .unwrap_or_else(|| self.engine.enabled_packs());
        if enabled {
            if !enabled_packs.iter().any(|p| p == &id) {
                enabled_packs.push(id);
            }
        } else {
            enabled_packs.retain(|p| p != &id);
        }
        self.set_enabled_packs_inner(enabled_packs)
    }

    fn set_enabled_packs_inner(&mut self, pack_ids: Vec<String>) -> Result<String, String> {
        let known_packs = self.engine.list_packs();
        let mut normalized = Vec::with_capacity(pack_ids.len());
        for raw in pack_ids {
            let id = raw.trim().to_string();
            if id.is_empty() {
                return Err("Pack id must not be empty".to_string());
            }
            if !known_packs.iter().any(|p| p.id == id) {
                return Err(format!("Unknown pack id: {id}"));
            }
            if !normalized.iter().any(|p| p == &id) {
                normalized.push(id);
            }
        }
        self.pending_refined = None;
        self.unrefined_stage1_displayed = false;
        let packs = self.engine.set_enabled_packs(&normalized);
        if let Some(sess) = self.pool.get_session_mut(self.session_id) {
            let mut cfg = sess.config().clone();
            cfg.enabled_packs = normalized.clone();
            let _ = sess.set_config(&self.engine, cfg);
        }
        serde_json::to_string(&TogglePackResponse {
            packs,
            enabled_packs: normalized,
        })
        .map_err(|e| e.to_string())
    }

    fn forget_user_habit_inner(&mut self, query: &str) -> Result<String, String> {
        let trimmed = query.trim();
        if trimmed.is_empty() {
            return Err("Forget query must not be empty".to_string());
        }
        self.pending_refined = None;
        self.unrefined_stage1_displayed = false;
        let deleted = self.engine.forget_user_habit(trimmed)?;
        let summary = self.engine.user_store_summary();
        serde_json::to_string(&ForgetHabitResponse { deleted, summary }).map_err(|e| e.to_string())
    }

    fn dispatch_api(&mut self, method: &str, path: &str, body_json: &str) -> Result<String, String> {
        match (method, path) {
            ("GET", "/api/init") => {
                let sess = self
                    .pool
                    .get_session(self.session_id)
                    .ok_or_else(|| "Sandbox session missing".to_string())?;
                let payload = InitResponse {
                    stats: self.engine.stats(),
                    snapshot: sess.snapshot(&self.engine),
                    scenarios: self.scenarios.clone(),
                    user_store: self.engine.user_store_summary(),
                };
                serde_json::to_string(&payload).map_err(|e| e.to_string())
            }
            ("GET", "/api/user_store") => {
                serde_json::to_string(&self.engine.user_store_summary()).map_err(|e| e.to_string())
            }
            ("POST", "/api/phrases/upsert") => {
                let req: UpsertPhraseRequest = serde_json::from_str(body_json)
                    .map_err(|e| format!("Invalid UpsertPhraseRequest JSON: {e}"))?;
                let summary = self.engine.upsert_custom_phrase(req)?;
                serde_json::to_string(&summary).map_err(|e| e.to_string())
            }
            ("POST", "/api/phrases/delete") => {
                let req: DeletePhraseRequest = serde_json::from_str(body_json)
                    .map_err(|e| format!("Invalid delete phrase JSON: {e}"))?;
                let summary = self.engine.delete_custom_phrase(req.id)?;
                serde_json::to_string(&summary).map_err(|e| e.to_string())
            }
            ("POST", "/api/habits/clear") => {
                let req: ClearHabitsRequest = if body_json.trim().is_empty() {
                    ClearHabitsRequest {
                        clear_phrases: false,
                        clear_notebook: false,
                    }
                } else {
                    serde_json::from_str(body_json)
                        .map_err(|e| format!("Invalid clear habits JSON: {e}"))?
                };
                let summary = self
                    .engine
                    .clear_user_habits(req.clear_phrases, req.clear_notebook)?;
                serde_json::to_string(&summary).map_err(|e| e.to_string())
            }
            ("GET", "/api/packs") => {
                serde_json::to_string(&self.engine.list_packs()).map_err(|e| e.to_string())
            }
            ("POST", "/api/packs/toggle") => {
                let req: TogglePackRequest = serde_json::from_str(body_json)
                    .map_err(|e| format!("Invalid pack toggle JSON: {e}"))?;
                self.toggle_pack_inner(&req.id, req.enabled)
            }
            ("POST", "/api/habits/forget") => {
                let req: ForgetHabitRequest = serde_json::from_str(body_json)
                    .map_err(|e| format!("Invalid forget habit JSON: {e}"))?;
                self.forget_user_habit_inner(&req.query)
            }
            ("POST", "/api/key") => {
                let action: KeyAction = serde_json::from_str(body_json)
                    .map_err(|e| format!("Invalid KeyAction JSON: {e}"))?;
                let saw_stage1 = self.unrefined_stage1_displayed;
                self.pending_refined = None;
                let live = self.pool.live_entities().cloned();
                let sess = self
                    .pool
                    .get_session_mut(self.session_id)
                    .ok_or_else(|| "Sandbox session missing".to_string())?;
                let snap = sess.process_key_with_displayed_stage1_options(
                    &self.engine,
                    action,
                    false,
                    live.as_ref(),
                    None,
                    false,
                    saw_stage1,
                );
                self.unrefined_stage1_displayed = snap.neural_pending;
                serde_json::to_string(&snap).map_err(|e| e.to_string())
            }
            ("POST", "/api/key_fast") => {
                let action: KeyAction = serde_json::from_str(body_json)
                    .map_err(|e| format!("Invalid KeyAction JSON: {e}"))?;
                let saw_stage1 = self.unrefined_stage1_displayed;
                self.pending_refined = None;
                let live = self.pool.live_entities().cloned();
                let sess = self
                    .pool
                    .get_session_mut(self.session_id)
                    .ok_or_else(|| "Sandbox session missing".to_string())?;
                let snap = sess.process_key_with_displayed_stage1_options(
                    &self.engine,
                    action,
                    false,
                    live.as_ref(),
                    None,
                    true,
                    saw_stage1,
                );
                self.unrefined_stage1_displayed = snap.neural_pending;
                serde_json::to_string(&snap).map_err(|e| e.to_string())
            }
            ("POST", "/api/poll_refined") => {
                let req: PollRefinedRequest = if body_json.trim().is_empty() {
                    PollRefinedRequest::default()
                } else {
                    serde_json::from_str(body_json)
                        .map_err(|e| format!("Invalid poll_refined JSON: {e}"))?
                };
                let snapshot = match self.pending_refined.take() {
                    Some(s) if s.revision >= req.after_revision => Some(s),
                    _ => None,
                };
                serde_json::to_string(&PollRefinedResponse {
                    ready: snapshot.is_some(),
                    snapshot,
                })
                .map_err(|e| e.to_string())
            }
            ("POST", "/api/batch_keys") => {
                let batch: BatchKeysRequest = serde_json::from_str(body_json)
                    .map_err(|e| format!("Invalid batch_keys JSON: {e}"))?;
                self.pending_refined = None;
                self.unrefined_stage1_displayed = false;
                let live = self.pool.live_entities().cloned();
                let sess = self
                    .pool
                    .get_session_mut(self.session_id)
                    .ok_or_else(|| "Sandbox session missing".to_string())?;
                if batch.reset_first {
                    let _ = sess.reset(false, &self.engine);
                }
                let actions: Vec<KeyAction> = batch
                    .sequence
                    .chars()
                    .filter_map(map_sequence_char)
                    .collect();
                let mut steps = Vec::with_capacity(actions.len() + usize::from(batch.commit_at_end));
                let last_idx = actions.len().saturating_sub(1);
                for (idx, action) in actions.into_iter().enumerate() {
                    let defer_neural = !batch.commit_at_end && idx < last_idx || batch.commit_at_end;
                    steps.push(sess.process_key_with_options(
                        &self.engine,
                        action,
                        false,
                        live.as_ref(),
                        None,
                        defer_neural,
                    ));
                }
                if batch.commit_at_end {
                    steps.push(sess.process_key_with_live_context(
                        &self.engine,
                        KeyAction::Space,
                        false,
                        live.as_ref(),
                    ));
                }
                let final_snapshot = steps
                    .last()
                    .cloned()
                    .unwrap_or_else(|| sess.snapshot(&self.engine));
                serde_json::to_string(&BatchKeysResponse {
                    steps,
                    final_snapshot,
                })
                .map_err(|e| e.to_string())
            }
            ("POST", "/api/config") => {
                let cfg: DecodeConfig = serde_json::from_str(body_json)
                    .map_err(|e| format!("Invalid DecodeConfig JSON: {e}"))?;
                self.pending_refined = None;
                self.unrefined_stage1_displayed = false;
                self.engine.set_enabled_packs(&cfg.enabled_packs);
                let sess = self
                    .pool
                    .get_session_mut(self.session_id)
                    .ok_or_else(|| "Sandbox session missing".to_string())?;
                let snap = sess.set_config(&self.engine, cfg);
                serde_json::to_string(&snap).map_err(|e| e.to_string())
            }
            ("POST", "/api/reset") => {
                let req: ResetRequest = if body_json.trim().is_empty() {
                    ResetRequest {
                        clear_history: false,
                    }
                } else {
                    serde_json::from_str(body_json)
                        .map_err(|e| format!("Invalid reset JSON: {e}"))?
                };
                self.pending_refined = None;
                self.unrefined_stage1_displayed = false;
                let sess = self
                    .pool
                    .get_session_mut(self.session_id)
                    .ok_or_else(|| "Sandbox session missing".to_string())?;
                let snap = sess.reset(req.clear_history, &self.engine);
                serde_json::to_string(&snap).map_err(|e| e.to_string())
            }
            ("POST", "/api/lookup") => {
                let req: LookupRequest = serde_json::from_str(body_json)
                    .map_err(|e| format!("Invalid lookup JSON: {e}"))?;
                let enable_stem2 = match req.enable_stem2 {
                    Some(f) => f,
                    None => self
                        .pool
                        .get_session(self.session_id)
                        .map(|s| s.config().enable_1jian_stem2)
                        .unwrap_or(false),
                };
                let chars = self.engine.lookup_chars(&req.text, enable_stem2);
                let hint = self.engine.encode_sentence_hint(&req.text, enable_stem2);
                serde_json::to_string(&LookupResponse { chars, hint }).map_err(|e| e.to_string())
            }
            ("GET", "/api/sync/export") => {
                let snap = self.engine.export_sync_snapshot();
                serde_json::to_string(&snap).map_err(|e| e.to_string())
            }
            ("POST", "/api/sync/import") => {
                let snap: UserSyncSnapshot = serde_json::from_str(body_json)
                    .map_err(|e| format!("Invalid UserSyncSnapshot JSON: {e}"))?;
                let report = self.engine.import_sync_snapshot(&snap)?;
                serde_json::to_string(&report).map_err(|e| e.to_string())
            }
            ("POST", "/api/live_context") => {
                let req: LiveContextRequest = serde_json::from_str(body_json)
                    .map_err(|e| format!("Invalid live_context JSON: {e}"))?;
                let count = self.pool.ingest_live_context_text(&req.text);
                let total = self.pool.live_entity_count();
                serde_json::to_string(&LiveContextResponse { count, total })
                    .map_err(|e| e.to_string())
            }
            ("DELETE", "/api/live_context") => {
                self.pool.clear_live_context();
                Ok(r#"{"ok":true}"#.to_string())
            }
            _ => Err(format!("Unknown endpoint: {method} {path}")),
        }
    }
}
