#![forbid(unsafe_code)]

//! Pure safe Rust WebAssembly runtime for the Cloudflare Pages (`*.pages.dev`) demo site.
//! Mirrors `tiger-server`'s JSON API inside a browser Web Worker, with dynamic hot-mounting
//! of `TGRLM06` / `TGRLM05` / `TGRLM04` / `TCSKNM03` 5-gram and `TGRNN03` / `TGRNN02` / `TGRNN01`
//! Stage-2 neural reranker binaries.

use serde_json::{json, Value};
use tiger_core::fivegram::FivegramLm;
use tiger_core::neural::TinyTransformerLm;
use tiger_core::{Engine, FastPhraseTable, SessionPool};
use tiger_types::{
    map_sequence_char, BatchKeysRequest, BatchKeysResponse, ClearHabitsRequest, DecodeConfig,
    DeletePhraseRequest, ForgetHabitRequest, ForgetHabitResponse, InitResponse, InputScheme,
    KeyAction, LookupRequest, LookupResponse, PollRefinedRequest, PollRefinedResponse,
    ResetRequest, SessionSnapshot, TogglePackRequest, TogglePackResponse, UpsertPhraseRequest,
    UserSyncSnapshot,
};
use wasm_bindgen::prelude::*;

fn sync_clock(now_unix_secs: f64) {
    #[cfg(target_arch = "wasm32")]
    if now_unix_secs.is_finite() && now_unix_secs > 0.0 {
        tiger_core::set_now_unix_secs(now_unix_secs as u64);
    }
    #[cfg(not(target_arch = "wasm32"))]
    let _ = now_unix_secs;
}

fn to_json<T: serde::Serialize>(val: &T) -> Result<String, String> {
    serde_json::to_string(val).map_err(|e| e.to_string())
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
    /// Initialize the sandbox from compiled `core.tigerdict` (`TGRDCT01` v5) bytes and optional
    /// companion TSV overrides. When `roots_tsv`, `quick_symbols_tsv`, and `pinyin_tsv` are empty,
    /// embedded zero-copy `TGRCMP01` companion tables inside `core_bytes` are mounted directly.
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

    /// Overlay custom Tiger fast-phrase TSV entries onto the built-in table (or reset to built-in default if blank).
    pub fn mount_fast_phrases(&mut self, tsv: &str) -> Result<String, JsValue> {
        let mut tbl = FastPhraseTable::builtin_default();
        if !tsv.trim().is_empty() {
            tbl.apply_overlay_tsv(tsv);
        }
        self.engine.set_fast_phrases(tbl);
        self.pending_refined = None;
        self.unrefined_stage1_displayed = false;
        if let Some(sess) = self.pool.get_session_mut(self.session_id) {
            let cfg = sess.config().clone();
            let _ = sess.set_config(&self.engine, cfg);
        }
        self.stats_json()
    }

    /// Overlay custom Mohu ZRM 简快码 TSV entries onto the built-in Mohu table (or reset to built-in default if blank).
    pub fn mount_mohu_fast_phrases(&mut self, tsv: &str) -> Result<String, JsValue> {
        let mut tbl = FastPhraseTable::builtin_mohu_zrm();
        if !tsv.trim().is_empty() {
            tbl.apply_overlay_tsv(tsv);
        }
        self.engine.set_fast_phrases_for_scheme(InputScheme::MohuZrm, tbl);
        self.pending_refined = None;
        self.unrefined_stage1_displayed = false;
        if let Some(sess) = self.pool.get_session_mut(self.session_id) {
            let cfg = sess.config().clone();
            let _ = sess.set_config(&self.engine, cfg);
        }
        self.stats_json()
    }

    /// Hot-mount a `TGRLM06` / `TGRLM05` / `TGRLM04` / `TCSKNM03` 5-gram binary and return updated `EngineStats` JSON.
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
        self.stats_json()
    }

    /// Hot-mount a `TGRNN03` / `TGRNN02` / `TGRNN01` neural reranker binary and return updated `EngineStats` JSON.
    pub fn mount_neural(&mut self, bytes: Vec<u8>, filename: &str) -> Result<String, JsValue> {
        let nn = TinyTransformerLm::from_bytes(bytes).map_err(|e| JsValue::from_str(&e))?;
        let name = (!filename.trim().is_empty()).then_some(filename.trim());
        self.engine.set_neural_with_name(nn, name);
        self.pending_refined = None;
        self.unrefined_stage1_displayed = false;
        if let Some(sess) = self.pool.get_session_mut(self.session_id) {
            let cfg = sess.config().clone();
            let _ = sess.set_config(&self.engine, cfg);
        }
        self.stats_json()
    }

    /// Register an extra dictionary pack in-memory from manifest JSON and optional EN/ZH TSV text.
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
        to_json(&info).map_err(|e| JsValue::from_str(&e))
    }

    /// Return current `EngineStats` JSON.
    pub fn stats_json(&self) -> Result<String, JsValue> {
        to_json(&self.engine.stats()).map_err(|e| JsValue::from_str(&e))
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
        self.dispatch_api(method, path, body_json).map_err(|e| JsValue::from_str(&e))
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
    fn toggle_pack(&mut self, pack_id: &str, enabled: bool) -> Result<String, String> {
        let id = pack_id.trim().to_string();
        if id.is_empty() {
            return Err("Pack id must not be empty".to_string());
        }
        if !self.engine.list_packs().iter().any(|p| p.id == id) {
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
        self.pending_refined = None;
        self.unrefined_stage1_displayed = false;
        let packs = self.engine.set_enabled_packs(&enabled_packs);
        if let Some(sess) = self.pool.get_session_mut(self.session_id) {
            let mut cfg = sess.config().clone();
            cfg.enabled_packs = enabled_packs.clone();
            let _ = sess.set_config(&self.engine, cfg);
        }
        to_json(&TogglePackResponse { packs, enabled_packs })
    }

    fn process_key_api(&mut self, body_json: &str, defer_neural: bool) -> Result<String, String> {
        let action: KeyAction =
            serde_json::from_str(body_json).map_err(|e| format!("Invalid KeyAction JSON: {e}"))?;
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
            defer_neural,
            saw_stage1,
        );
        self.unrefined_stage1_displayed = snap.neural_pending;
        to_json(&snap)
    }

    fn dispatch_api(&mut self, method: &str, path: &str, body_json: &str) -> Result<String, String> {
        let clean_method = method.trim().to_ascii_uppercase();
        let clean_path = path.trim().split('?').next().unwrap_or("");
        match (clean_method.as_str(), clean_path) {
            ("GET", "/api/init") => {
                let sess = self
                    .pool
                    .get_session(self.session_id)
                    .ok_or_else(|| "Sandbox session missing".to_string())?;
                to_json(&InitResponse {
                    stats: self.engine.stats(),
                    snapshot: sess.snapshot(&self.engine),
                    scenarios: self.scenarios.clone(),
                    user_store: self.engine.user_store_summary(),
                })
            }
            ("GET", "/api/stats") => to_json(&self.engine.stats()),
            ("GET", "/api/config") => {
                let cfg = self
                    .pool
                    .get_session(self.session_id)
                    .map(|s| s.config().clone())
                    .unwrap_or_default();
                to_json(&cfg)
            }
            ("POST", "/api/config/reset") => {
                let cfg = DecodeConfig::default();
                self.pending_refined = None;
                self.unrefined_stage1_displayed = false;
                self.engine.set_enabled_packs(&cfg.enabled_packs);
                if let Some(sess) = self.pool.get_session_mut(self.session_id) {
                    let _ = sess.set_config(&self.engine, cfg.clone());
                }
                to_json(&cfg)
            }
            ("GET", "/api/user_store") => to_json(&self.engine.user_store_summary()),
            ("POST", "/api/phrases/upsert") => {
                let mut req: UpsertPhraseRequest = serde_json::from_str(body_json)
                    .map_err(|e| format!("Invalid UpsertPhraseRequest JSON: {e}"))?;
                let trimmed = req.code.trim();
                if req.id.is_none()
                    && req.input_scheme.is_none()
                    && !trimmed.starts_with('/')
                    && !trimmed.starts_with(';')
                    && !trimmed.starts_with("mohu_zrm:")
                {
                    req.input_scheme = Some(
                        self.pool
                            .get_session(self.session_id)
                            .map_or(tiger_types::InputScheme::Tiger, |s| s.config().input_scheme),
                    );
                }
                to_json(&self.engine.upsert_custom_phrase(req)?)
            }
            ("POST", "/api/phrases/delete") => {
                let req: DeletePhraseRequest = serde_json::from_str(body_json)
                    .map_err(|e| format!("Invalid delete phrase JSON: {e}"))?;
                to_json(&self.engine.delete_custom_phrase(req.id)?)
            }
            ("POST", "/api/habits/clear") => {
                let req: ClearHabitsRequest = if body_json.trim().is_empty() {
                    ClearHabitsRequest::default()
                } else {
                    serde_json::from_str(body_json).map_err(|e| format!("Invalid clear habits JSON: {e}"))?
                };
                to_json(&self.engine.clear_user_habits(req.clear_phrases, req.clear_notebook)?)
            }
            ("GET", "/api/packs") => to_json(&self.engine.list_packs()),
            ("POST", "/api/packs/toggle") => {
                let req: TogglePackRequest = serde_json::from_str(body_json)
                    .map_err(|e| format!("Invalid pack toggle JSON: {e}"))?;
                self.toggle_pack(&req.id, req.enabled)
            }
            ("POST", "/api/habits/forget") => {
                let req: ForgetHabitRequest = serde_json::from_str(body_json)
                    .map_err(|e| format!("Invalid forget habit JSON: {e}"))?;
                let query = req.query.trim();
                if query.is_empty() {
                    return Err("Forget query must not be empty".to_string());
                }
                self.pending_refined = None;
                self.unrefined_stage1_displayed = false;
                let deleted = self.engine.forget_user_habit_for_scheme(query, req.input_scheme)?;
                to_json(&ForgetHabitResponse { deleted, summary: self.engine.user_store_summary() })
            }
            ("POST", "/api/key") => self.process_key_api(body_json, false),
            ("POST", "/api/key_fast") => self.process_key_api(body_json, true),
            ("POST", "/api/poll_refined") => {
                let req: PollRefinedRequest = if body_json.trim().is_empty() {
                    PollRefinedRequest::default()
                } else {
                    serde_json::from_str(body_json).map_err(|e| format!("Invalid poll_refined JSON: {e}"))?
                };
                let snapshot = self.pending_refined.take().filter(|s| s.revision >= req.after_revision);
                to_json(&PollRefinedResponse { ready: snapshot.is_some(), snapshot })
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
                let actions: Vec<KeyAction> = batch.sequence.chars().filter_map(map_sequence_char).collect();
                let mut steps = Vec::with_capacity(actions.len() + usize::from(batch.commit_at_end));
                let last_idx = actions.len().saturating_sub(1);
                for (idx, action) in actions.into_iter().enumerate() {
                    let defer_neural = batch.commit_at_end || idx < last_idx;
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
                let final_snapshot = steps.last().cloned().unwrap_or_else(|| sess.snapshot(&self.engine));
                to_json(&BatchKeysResponse { steps, final_snapshot })
            }
            ("POST", "/api/config") => {
                let cfg: DecodeConfig = serde_json::from_str(body_json)
                    .map_err(|e| format!("Invalid DecodeConfig JSON: {e}"))?;
                if !self.engine.has_scheme(cfg.input_scheme) {
                    return Err(format!(
                        "Input scheme '{}' is not available in the loaded engine",
                        cfg.input_scheme.as_str()
                    ));
                }
                self.pending_refined = None;
                self.unrefined_stage1_displayed = false;
                self.engine.set_enabled_packs(&cfg.enabled_packs);
                let sess = self
                    .pool
                    .get_session_mut(self.session_id)
                    .ok_or_else(|| "Sandbox session missing".to_string())?;
                to_json(&sess.set_config(&self.engine, cfg))
            }
            ("POST", "/api/reset") => {
                let req: ResetRequest = if body_json.trim().is_empty() {
                    ResetRequest::default()
                } else {
                    serde_json::from_str(body_json).map_err(|e| format!("Invalid reset JSON: {e}"))?
                };
                self.pending_refined = None;
                self.unrefined_stage1_displayed = false;
                let sess = self
                    .pool
                    .get_session_mut(self.session_id)
                    .ok_or_else(|| "Sandbox session missing".to_string())?;
                to_json(&sess.reset(req.clear_history, &self.engine))
            }
            ("POST", "/api/lookup") => {
                let req: LookupRequest = serde_json::from_str(body_json)
                    .map_err(|e| format!("Invalid lookup JSON: {e}"))?;
                let enable_stem2 = req.enable_stem2.unwrap_or(true);
                let scheme = req.input_scheme.unwrap_or_else(|| {
                    self.pool
                        .get_session(self.session_id)
                        .map_or(tiger_types::InputScheme::Tiger, |s| s.config().input_scheme)
                });
                if !self.engine.has_scheme(scheme) {
                    return Err(format!(
                        "Input scheme '{}' is not available in the loaded engine",
                        scheme.as_str()
                    ));
                }
                let chars = self.engine.lookup_chars_for_scheme(&req.text, enable_stem2, scheme);
                let hint = self.engine.encode_sentence_hint_for_scheme(&req.text, enable_stem2, scheme);
                to_json(&LookupResponse { chars, hint })
            }
            ("GET", "/api/sync/export") => to_json(&self.engine.export_sync_snapshot()),
            ("POST", "/api/sync/import") => {
                let snap: UserSyncSnapshot = serde_json::from_str(body_json)
                    .map_err(|e| format!("Invalid UserSyncSnapshot JSON: {e}"))?;
                to_json(&self.engine.import_sync_snapshot(&snap)?)
            }
            _ => Err(format!("Unknown endpoint: {clean_method} {clean_path}")),
        }
    }
}
