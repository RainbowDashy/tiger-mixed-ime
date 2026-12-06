//! Stateless narrow C ABI wrapper around `tiger-core` (`AsyncEngineHost`).
//!
//! Every exported `extern "C"` function matches `crates/tiger-ffi/include/tiger_ffi.h`,
//! catches panics across the FFI boundary, and handles NULL pointers and invalid UTF-8 cleanly.

use std::ffi::{c_char, c_void, CStr, CString};
use std::panic::{self, AssertUnwindSafe};
use std::path::PathBuf;
use std::ptr;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tiger_core::AsyncEngineHost;
use tiger_types::{
    DecodeConfig, KeyAction, PackInfo, SessionSnapshot, UpsertPhraseRequest, UserStoreSummary,
    UserSyncSnapshot,
};

#[cfg(target_os = "android")]
mod android_jni;

#[derive(Serialize)]
struct TogglePackJson {
    packs: Vec<PackInfo>,
    enabled_packs: Vec<String>,
}

#[derive(Deserialize)]
struct TogglePackBody {
    id: String,
    enabled: bool,
}

#[derive(Deserialize)]
struct ForgetHabitBody {
    query: String,
}

#[derive(Serialize)]
struct ForgetHabitJson {
    deleted: usize,
    summary: UserStoreSummary,
}

/// Opaque handle owning a preemptible two-phase `AsyncEngineHost`.
pub struct TigerEngineHandle {
    pub(crate) host: AsyncEngineHost,
}

#[derive(Serialize)]
pub(crate) struct PollRefinedJson {
    pub(crate) ready: bool,
    pub(crate) snapshot: Option<SessionSnapshot>,
}

#[derive(Deserialize)]
struct DeletePhraseBody {
    id: i64,
}

#[derive(Deserialize, Default)]
struct ClearHabitsBody {
    #[serde(default)]
    clear_phrases: bool,
    #[serde(default)]
    clear_notebook: bool,
}

#[derive(Serialize)]
struct ErrorBody<'a> {
    error: &'a str,
}

fn json_error_string(msg: &str) -> String {
    serde_json::to_string(&ErrorBody { error: msg })
        .unwrap_or_else(|_| "{\"error\":\"internal serialization error\"}".to_string())
}

/// Dispatch an in-process `/api/*` JSON request against `AsyncEngineHost`, matching the exact
/// `settings.html` `window.TigerBridge.request(method, path, bodyJson)` contract.
pub(crate) fn dispatch_bridge_request(
    host: &AsyncEngineHost,
    method: &str,
    path: &str,
    body_json: &str,
) -> String {
    let clean_method = method.trim().to_ascii_uppercase();
    let clean_path = path.trim().split('?').next().unwrap_or("");
    let trimmed_body = body_json.trim();

    match (clean_method.as_str(), clean_path) {
        ("GET", "/api/status") => serde_json::to_string(&host.runtime_status())
            .unwrap_or_else(|e| json_error_string(&e.to_string())),
        ("GET", "/api/stats") => serde_json::to_string(&host.engine().stats())
            .unwrap_or_else(|e| json_error_string(&e.to_string())),
        ("GET", "/api/config") => serde_json::to_string(&host.default_config())
            .unwrap_or_else(|e| json_error_string(&e.to_string())),
        ("POST", "/api/config") => match serde_json::from_str::<DecodeConfig>(trimmed_body) {
            Ok(cfg) => match host.update_default_config(cfg) {
                Ok(saved) => serde_json::to_string(&saved)
                    .unwrap_or_else(|e| json_error_string(&e.to_string())),
                Err(msg) => json_error_string(&msg),
            },
            Err(err) => json_error_string(&format!("Invalid DecodeConfig JSON: {err}")),
        },
        ("POST", "/api/config/reset") => match host.update_default_config(DecodeConfig::default()) {
            Ok(saved) => serde_json::to_string(&saved)
                .unwrap_or_else(|e| json_error_string(&e.to_string())),
            Err(msg) => json_error_string(&msg),
        },
        ("POST", "/api/reload") => match host.reload_engine() {
            Ok(_) => serde_json::to_string(&host.runtime_status())
                .unwrap_or_else(|e| json_error_string(&e.to_string())),
            Err(msg) => json_error_string(&msg),
        },
        ("GET", "/api/user_store") => serde_json::to_string(&host.engine().user_store_summary())
            .unwrap_or_else(|e| json_error_string(&e.to_string())),
        ("POST", "/api/phrases/upsert") => {
            match serde_json::from_str::<UpsertPhraseRequest>(trimmed_body) {
                Ok(req) => match host.engine().upsert_custom_phrase(req) {
                    Ok(summary) => serde_json::to_string(&summary)
                        .unwrap_or_else(|e| json_error_string(&e.to_string())),
                    Err(msg) => json_error_string(&msg),
                },
                Err(err) => json_error_string(&format!("Invalid UpsertPhraseRequest JSON: {err}")),
            }
        }
        ("POST", "/api/phrases/delete") => {
            match serde_json::from_str::<DeletePhraseBody>(trimmed_body) {
                Ok(req) => match host.engine().delete_custom_phrase(req.id) {
                    Ok(summary) => serde_json::to_string(&summary)
                        .unwrap_or_else(|e| json_error_string(&e.to_string())),
                    Err(msg) => json_error_string(&msg),
                },
                Err(err) => json_error_string(&format!("Invalid DeletePhraseRequest JSON: {err}")),
            }
        }
        ("POST", "/api/habits/clear") => {
            let clear_req = if trimmed_body.is_empty() {
                Ok(ClearHabitsBody::default())
            } else {
                serde_json::from_str::<ClearHabitsBody>(trimmed_body)
            };
            match clear_req {
                Ok(req) => match host
                    .engine()
                    .clear_user_habits(req.clear_phrases, req.clear_notebook)
                {
                    Ok(summary) => serde_json::to_string(&summary)
                        .unwrap_or_else(|e| json_error_string(&e.to_string())),
                    Err(msg) => json_error_string(&msg),
                },
                Err(err) => json_error_string(&format!("Invalid ClearHabitsRequest JSON: {err}")),
            }
        }
        ("POST", "/api/habits/forget") => {
            match serde_json::from_str::<ForgetHabitBody>(trimmed_body) {
                Ok(req) => {
                    let trimmed = req.query.trim();
                    if trimmed.is_empty() {
                        json_error_string("query must not be empty")
                    } else {
                        match host.engine().forget_user_habit(trimmed) {
                            Ok(deleted) => {
                                let summary = host.engine().user_store_summary();
                                serde_json::to_string(&ForgetHabitJson { deleted, summary })
                                    .unwrap_or_else(|e| json_error_string(&e.to_string()))
                            }
                            Err(msg) => json_error_string(&msg),
                        }
                    }
                }
                Err(err) => json_error_string(&format!("Invalid ForgetHabitRequest JSON: {err}")),
            }
        }
        ("GET", "/api/packs") => serde_json::to_string(&host.engine().list_packs())
            .unwrap_or_else(|e| json_error_string(&e.to_string())),
        ("POST", "/api/packs/toggle") => {
            match serde_json::from_str::<TogglePackBody>(trimmed_body) {
                Ok(req) => {
                    let id = req.id.trim().to_string();
                    let known = host.engine().list_packs();
                    if id.is_empty() || !known.iter().any(|p| p.id == id) {
                        json_error_string(&format!("Unknown pack id: {id}"))
                    } else {
                        let mut cfg = host.default_config();
                        if req.enabled {
                            if !cfg.enabled_packs.iter().any(|p| p == &id) {
                                cfg.enabled_packs.push(id);
                            }
                        } else {
                            cfg.enabled_packs.retain(|p| p != &id);
                        }
                        match host.update_default_config(cfg) {
                            Ok(saved) => {
                                let packs = host.engine().set_enabled_packs(&saved.enabled_packs);
                                serde_json::to_string(&TogglePackJson {
                                    packs,
                                    enabled_packs: saved.enabled_packs,
                                })
                                .unwrap_or_else(|e| json_error_string(&e.to_string()))
                            }
                            Err(msg) => json_error_string(&msg),
                        }
                    }
                }
                Err(err) => json_error_string(&format!("Invalid TogglePackRequest JSON: {err}")),
            }
        }
        ("GET", "/api/sync/export") => serde_json::to_string(&host.engine().export_sync_snapshot())
            .unwrap_or_else(|e| json_error_string(&e.to_string())),
        ("POST", "/api/sync/import") => {
            match serde_json::from_str::<UserSyncSnapshot>(trimmed_body) {
                Ok(snap) => match host.engine().import_sync_snapshot(&snap) {
                    Ok(report) => serde_json::to_string(&report)
                        .unwrap_or_else(|e| json_error_string(&e.to_string())),
                    Err(msg) => json_error_string(&msg),
                },
                Err(err) => json_error_string(&format!("Invalid UserSyncSnapshot JSON: {err}")),
            }
        }
        _ => json_error_string(&format!("Unsupported bridge route: {clean_method} {clean_path}")),
    }
}

#[inline]
fn catch_ffi<T>(default: T, f: impl FnOnce() -> T) -> T {
    panic::catch_unwind(AssertUnwindSafe(f)).unwrap_or(default)
}

/// Convert a non-NULL, NUL-terminated C string pointer to `&str`.
///
/// # Safety
/// If `ptr` is non-NULL, it must point to a valid NUL-terminated C string for `'a`.
#[inline]
unsafe fn c_str_to_str<'a>(ptr: *const c_char) -> Option<&'a str> {
    if ptr.is_null() {
        return None;
    }
    CStr::from_ptr(ptr).to_str().ok()
}

/// Serialize `value` as JSON into a heap-allocated NUL-terminated C string.
/// Returns NULL if serialization fails or the output contains an interior NUL byte.
#[inline]
fn to_c_string_ptr<T: Serialize>(value: &T) -> *mut c_char {
    serde_json::to_string(value)
        .ok()
        .and_then(|json| CString::new(json).ok())
        .map(CString::into_raw)
        .unwrap_or(ptr::null_mut())
}

/// Load engine from `data_dir` (UTF-8 path). Returns NULL on failure.
///
/// # Safety
/// `data_dir`, if non-NULL, must point to a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn tiger_engine_new(data_dir: *const c_char) -> *mut TigerEngineHandle {
    tiger_engine_new_with_user_dir(data_dir, ptr::null())
}

/// Load read-only assets from `data_dir` and store writable `config.json`, `user_habits.db`, and
/// optional user models (`models/`) inside `user_dir` (may be NULL to fall back to `data_dir`).
/// Ideal for Android (`context.filesDir`), macOS (`Application Support`), and Windows (`LOCALAPPDATA`).
///
/// # Safety
/// `data_dir` and `user_dir`, if non-NULL, must point to valid NUL-terminated UTF-8 C strings.
#[no_mangle]
pub unsafe extern "C" fn tiger_engine_new_with_user_dir(
    data_dir: *const c_char,
    user_dir: *const c_char,
) -> *mut TigerEngineHandle {
    catch_ffi(ptr::null_mut(), || {
        let Some(dir_str) = c_str_to_str(data_dir) else {
            return ptr::null_mut();
        };
        if dir_str.is_empty() {
            return ptr::null_mut();
        }
        let user_opt = if user_dir.is_null() {
            None
        } else {
            let Some(u) = c_str_to_str(user_dir) else {
                return ptr::null_mut();
            };
            if u.is_empty() {
                None
            } else {
                Some(PathBuf::from(u))
            }
        };
        match AsyncEngineHost::from_dirs(PathBuf::from(dir_str), user_opt) {
            Ok(host) => Box::into_raw(Box::new(TigerEngineHandle { host })),
            Err(_) => ptr::null_mut(),
        }
    })
}

/// Destroy an engine handle created by `tiger_engine_new`. Safe to call with NULL.
///
/// # Safety
/// `engine` must either be NULL or a pointer previously returned by `tiger_engine_new`
/// that has not yet been freed and is not concurrently accessed.
#[no_mangle]
pub unsafe extern "C" fn tiger_engine_free(engine: *mut TigerEngineHandle) {
    catch_ffi((), || {
        if !engine.is_null() {
            drop(Box::from_raw(engine));
        }
    });
}

/// Create a new LRU-managed session. Returns 0 on error.
///
/// # Safety
/// `engine` must be a valid pointer from `tiger_engine_new` (or NULL).
#[no_mangle]
pub unsafe extern "C" fn tiger_session_create(engine: *mut TigerEngineHandle) -> u64 {
    catch_ffi(0, || {
        let Some(handle) = engine.as_ref() else {
            return 0;
        };
        handle.host.create_session_default()
    })
}

/// Destroy a session by ID.
///
/// # Safety
/// `engine` must be a valid pointer from `tiger_engine_new` (or NULL).
#[no_mangle]
pub unsafe extern "C" fn tiger_session_destroy(
    engine: *mut TigerEngineHandle,
    session_id: u64,
) -> bool {
    catch_ffi(false, || {
        let Some(handle) = engine.as_ref() else {
            return false;
        };
        handle.host.destroy_session(session_id)
    })
}

/// Process a `KeyAction` encoded as UTF-8 JSON with cross-keystroke `NeuralCancelToken` preemption.
/// When `secure_input` is true, returns a passthrough snapshot without mutating state or habits.
/// Caller must free the returned string with `tiger_string_free`. Returns NULL on error.
///
/// # Safety
/// `engine` must be a valid pointer from `tiger_engine_new` (or NULL).
/// `action_json`, if non-NULL, must point to a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn tiger_process_key_json(
    engine: *mut TigerEngineHandle,
    session_id: u64,
    action_json: *const c_char,
    secure_input: bool,
) -> *mut c_char {
    catch_ffi(ptr::null_mut(), || {
        let Some(handle) = engine.as_ref() else {
            return ptr::null_mut();
        };
        let Some(json_str) = c_str_to_str(action_json) else {
            return ptr::null_mut();
        };
        let Ok(action) = serde_json::from_str::<KeyAction>(json_str) else {
            return ptr::null_mut();
        };
        match handle.host.process_key(session_id, action, secure_input) {
            Some(snapshot) => to_c_string_ptr(&snapshot),
            None => ptr::null_mut(),
        }
    })
}

/// Two-phase fast keystroke processing: returns immediate Stage-1 candidates
/// (`neural_pending: true`) on non-committing preedit edits while scheduling background Stage-2
/// neural refinement, and always runs full Stage-2 on commit actions (`Space`, candidate
/// selection, punctuation commits).
/// Caller must free the returned string with `tiger_string_free`. Returns NULL on error.
///
/// # Safety
/// `engine` must be a valid pointer from `tiger_engine_new` (or NULL).
/// `action_json`, if non-NULL, must point to a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn tiger_process_key_fast_json(
    engine: *mut TigerEngineHandle,
    session_id: u64,
    action_json: *const c_char,
    secure_input: bool,
) -> *mut c_char {
    catch_ffi(ptr::null_mut(), || {
        let Some(handle) = engine.as_ref() else {
            return ptr::null_mut();
        };
        let Some(json_str) = c_str_to_str(action_json) else {
            return ptr::null_mut();
        };
        let Ok(action) = serde_json::from_str::<KeyAction>(json_str) else {
            return ptr::null_mut();
        };
        match handle
            .host
            .process_key_fast(session_id, action, secure_input)
        {
            Some(snapshot) => to_c_string_ptr(&snapshot),
            None => ptr::null_mut(),
        }
    })
}

/// Non-blocking poll for a completed background Stage-2 neural refinement for `session_id` at
/// `revision >= after_revision` (`after_revision == 0` accepts any ready snapshot for the current
/// generation). Returns JSON `{"ready":false,"snapshot":null}` or `{"ready":true,"snapshot":{...}}`.
/// Caller must free the returned string with `tiger_string_free`. Returns NULL if `engine` is NULL.
///
/// # Safety
/// `engine` must be a valid pointer from `tiger_engine_new` (or NULL).
#[no_mangle]
pub unsafe extern "C" fn tiger_poll_refined_json(
    engine: *mut TigerEngineHandle,
    session_id: u64,
    after_revision: u64,
) -> *mut c_char {
    catch_ffi(ptr::null_mut(), || {
        let Some(handle) = engine.as_ref() else {
            return ptr::null_mut();
        };
        let snapshot = handle.host.poll_refined(session_id, after_revision);
        to_c_string_ptr(&PollRefinedJson {
            ready: snapshot.is_some(),
            snapshot,
        })
    })
}

/// Sync text immediately to the left of the cursor from the host app.
///
/// # Safety
/// `engine` must be a valid pointer from `tiger_engine_new` (or NULL).
/// `surrounding_left`, if non-NULL, must point to a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn tiger_sync_context(
    engine: *mut TigerEngineHandle,
    session_id: u64,
    surrounding_left: *const c_char,
) -> bool {
    catch_ffi(false, || {
        let Some(handle) = engine.as_ref() else {
            return false;
        };
        let Some(left_str) = c_str_to_str(surrounding_left) else {
            return false;
        };
        handle.host.sync_context(session_id, left_str)
    })
}

/// Ingest ephemeral live-context entities from the active window/document.
///
/// # Safety
/// `engine` must be a valid pointer from `tiger_engine_new` (or NULL).
/// `text`, if non-NULL, must point to a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn tiger_ingest_live_context(
    engine: *mut TigerEngineHandle,
    text: *const c_char,
) -> usize {
    catch_ffi(0, || {
        let Some(handle) = engine.as_ref() else {
            return 0;
        };
        let Some(text_str) = c_str_to_str(text) else {
            return 0;
        };
        handle.host.ingest_live_context_text(text_str)
    })
}

/// Clear ephemeral live-context entities.
///
/// # Safety
/// `engine` must be a valid pointer from `tiger_engine_new` (or NULL).
#[no_mangle]
pub unsafe extern "C" fn tiger_clear_live_context(engine: *mut TigerEngineHandle) {
    catch_ffi((), || {
        let Some(handle) = engine.as_ref() else {
            return;
        };
        handle.host.clear_live_context();
    });
}

/// Get active `DecodeConfig` as JSON for `session_id`. Caller frees with `tiger_string_free`.
///
/// # Safety
/// `engine` must be a valid pointer from `tiger_engine_new` (or NULL).
#[no_mangle]
pub unsafe extern "C" fn tiger_get_config_json(
    engine: *mut TigerEngineHandle,
    session_id: u64,
) -> *mut c_char {
    catch_ffi(ptr::null_mut(), || {
        let Some(handle) = engine.as_ref() else {
            return ptr::null_mut();
        };
        match handle.host.get_config(session_id) {
            Some(config) => to_c_string_ptr(&config),
            None => ptr::null_mut(),
        }
    })
}

/// Update `DecodeConfig` from JSON for `session_id`, returning updated `SessionSnapshot` JSON.
/// Caller frees with `tiger_string_free`.
///
/// # Safety
/// `engine` must be a valid pointer from `tiger_engine_new` (or NULL).
/// `config_json`, if non-NULL, must point to a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn tiger_set_config_json(
    engine: *mut TigerEngineHandle,
    session_id: u64,
    config_json: *const c_char,
) -> *mut c_char {
    catch_ffi(ptr::null_mut(), || {
        let Some(handle) = engine.as_ref() else {
            return ptr::null_mut();
        };
        let Some(json_str) = c_str_to_str(config_json) else {
            return ptr::null_mut();
        };
        let Ok(config) = serde_json::from_str::<DecodeConfig>(json_str) else {
            return ptr::null_mut();
        };
        match handle.host.set_config(session_id, config) {
            Some(snapshot) => to_c_string_ptr(&snapshot),
            None => ptr::null_mut(),
        }
    })
}

/// Export portable `.tigersync` JSON snapshot. Caller frees with `tiger_string_free`.
///
/// # Safety
/// `engine` must be a valid pointer from `tiger_engine_new` (or NULL).
#[no_mangle]
pub unsafe extern "C" fn tiger_export_sync_json(engine: *mut TigerEngineHandle) -> *mut c_char {
    catch_ffi(ptr::null_mut(), || {
        let Some(handle) = engine.as_ref() else {
            return ptr::null_mut();
        };
        let snapshot = handle.host.engine().export_sync_snapshot();
        to_c_string_ptr(&snapshot)
    })
}

/// Import portable `.tigersync` JSON snapshot, returning `UserSyncImportReport` JSON.
/// Caller frees with `tiger_string_free`.
///
/// # Safety
/// `engine` must be a valid pointer from `tiger_engine_new` (or NULL).
/// `sync_json`, if non-NULL, must point to a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn tiger_import_sync_json(
    engine: *mut TigerEngineHandle,
    sync_json: *const c_char,
) -> *mut c_char {
    catch_ffi(ptr::null_mut(), || {
        let Some(handle) = engine.as_ref() else {
            return ptr::null_mut();
        };
        let Some(json_str) = c_str_to_str(sync_json) else {
            return ptr::null_mut();
        };
        let Ok(snapshot) = serde_json::from_str::<UserSyncSnapshot>(json_str) else {
            return ptr::null_mut();
        };
        match handle.host.engine().import_sync_snapshot(&snapshot) {
            Ok(report) => to_c_string_ptr(&report),
            Err(_) => ptr::null_mut(),
        }
    })
}

/// Return `EngineStats` as JSON. Caller frees with `tiger_string_free`.
///
/// # Safety
/// `engine` must be a valid pointer from `tiger_engine_new` (or NULL).
#[no_mangle]
pub unsafe extern "C" fn tiger_get_stats_json(engine: *mut TigerEngineHandle) -> *mut c_char {
    catch_ffi(ptr::null_mut(), || {
        let Some(handle) = engine.as_ref() else {
            return ptr::null_mut();
        };
        let stats = handle.host.engine().stats();
        to_c_string_ptr(&stats)
    })
}

/// Return `RuntimeStatus` (stats, persisted default config, active sessions, directories) as JSON.
/// Caller frees with `tiger_string_free`.
///
/// # Safety
/// `engine` must be a valid pointer from `tiger_engine_new` (or NULL).
#[no_mangle]
pub unsafe extern "C" fn tiger_get_status_json(engine: *mut TigerEngineHandle) -> *mut c_char {
    catch_ffi(ptr::null_mut(), || {
        let Some(handle) = engine.as_ref() else {
            return ptr::null_mut();
        };
        to_c_string_ptr(&handle.host.runtime_status())
    })
}

/// Return the persisted global default `DecodeConfig` as JSON. Caller frees with `tiger_string_free`.
///
/// # Safety
/// `engine` must be a valid pointer from `tiger_engine_new` (or NULL).
#[no_mangle]
pub unsafe extern "C" fn tiger_get_default_config_json(
    engine: *mut TigerEngineHandle,
) -> *mut c_char {
    catch_ffi(ptr::null_mut(), || {
        let Some(handle) = engine.as_ref() else {
            return ptr::null_mut();
        };
        to_c_string_ptr(&handle.host.default_config())
    })
}

/// Update & persist the global default `DecodeConfig` (to `<user_dir>/config.json`) and broadcast
/// it to all active sessions. Returns updated `DecodeConfig` JSON. Caller frees with `tiger_string_free`.
///
/// # Safety
/// `engine` must be a valid pointer from `tiger_engine_new` (or NULL).
/// `config_json`, if non-NULL, must point to a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn tiger_set_default_config_json(
    engine: *mut TigerEngineHandle,
    config_json: *const c_char,
) -> *mut c_char {
    catch_ffi(ptr::null_mut(), || {
        let Some(handle) = engine.as_ref() else {
            return ptr::null_mut();
        };
        let Some(json_str) = c_str_to_str(config_json) else {
            return ptr::null_mut();
        };
        let Ok(config) = serde_json::from_str::<DecodeConfig>(json_str) else {
            return ptr::null_mut();
        };
        match handle.host.update_default_config(config) {
            Ok(saved) => to_c_string_ptr(&saved),
            Err(_) => ptr::null_mut(),
        }
    })
}

/// Hot-reload dictionaries, 5-gram/neural models, user store, and `config.json`, returning updated
/// `RuntimeStatus` JSON. Caller frees with `tiger_string_free`.
///
/// # Safety
/// `engine` must be a valid pointer from `tiger_engine_new` (or NULL).
#[no_mangle]
pub unsafe extern "C" fn tiger_reload_engine_json(engine: *mut TigerEngineHandle) -> *mut c_char {
    catch_ffi(ptr::null_mut(), || {
        let Some(handle) = engine.as_ref() else {
            return ptr::null_mut();
        };
        match handle.host.reload_engine() {
            Ok(_) => to_c_string_ptr(&handle.host.runtime_status()),
            Err(_) => ptr::null_mut(),
        }
    })
}

/// Return `UserStoreSummary` (custom phrases, habits, lookup notebook) as JSON.
/// Caller frees with `tiger_string_free`.
///
/// # Safety
/// `engine` must be a valid pointer from `tiger_engine_new` (or NULL).
#[no_mangle]
pub unsafe extern "C" fn tiger_get_user_store_json(engine: *mut TigerEngineHandle) -> *mut c_char {
    catch_ffi(ptr::null_mut(), || {
        let Some(handle) = engine.as_ref() else {
            return ptr::null_mut();
        };
        let summary = handle.host.engine().user_store_summary();
        to_c_string_ptr(&summary)
    })
}

/// Create or update a custom phrase from `UpsertPhraseRequest` JSON, returning updated
/// `UserStoreSummary` JSON. Caller frees with `tiger_string_free`.
///
/// # Safety
/// `engine` must be a valid pointer from `tiger_engine_new` (or NULL).
/// `req_json`, if non-NULL, must point to a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn tiger_upsert_phrase_json(
    engine: *mut TigerEngineHandle,
    req_json: *const c_char,
) -> *mut c_char {
    catch_ffi(ptr::null_mut(), || {
        let Some(handle) = engine.as_ref() else {
            return ptr::null_mut();
        };
        let Some(json_str) = c_str_to_str(req_json) else {
            return ptr::null_mut();
        };
        let Ok(req) = serde_json::from_str::<UpsertPhraseRequest>(json_str) else {
            return ptr::null_mut();
        };
        match handle.host.engine().upsert_custom_phrase(req) {
            Ok(summary) => to_c_string_ptr(&summary),
            Err(_) => ptr::null_mut(),
        }
    })
}

/// Delete a custom phrase by ID, returning updated `UserStoreSummary` JSON.
/// Caller frees with `tiger_string_free`.
///
/// # Safety
/// `engine` must be a valid pointer from `tiger_engine_new` (or NULL).
#[no_mangle]
pub unsafe extern "C" fn tiger_delete_phrase_json(
    engine: *mut TigerEngineHandle,
    phrase_id: i64,
) -> *mut c_char {
    catch_ffi(ptr::null_mut(), || {
        let Some(handle) = engine.as_ref() else {
            return ptr::null_mut();
        };
        match handle.host.engine().delete_custom_phrase(phrase_id) {
            Ok(summary) => to_c_string_ptr(&summary),
            Err(_) => ptr::null_mut(),
        }
    })
}

/// Clear learned habits (and optionally custom phrases / lookup notebook), returning updated
/// `UserStoreSummary` JSON. Caller frees with `tiger_string_free`.
///
/// # Safety
/// `engine` must be a valid pointer from `tiger_engine_new` (or NULL).
#[no_mangle]
pub unsafe extern "C" fn tiger_clear_habits_json(
    engine: *mut TigerEngineHandle,
    clear_phrases: bool,
    clear_notebook: bool,
) -> *mut c_char {
    catch_ffi(ptr::null_mut(), || {
        let Some(handle) = engine.as_ref() else {
            return ptr::null_mut();
        };
        match handle
            .host
            .engine()
            .clear_user_habits(clear_phrases, clear_notebook)
        {
            Ok(summary) => to_c_string_ptr(&summary),
            Err(_) => ptr::null_mut(),
        }
    })
}

/// C ABI push callback signature invoked on completed Stage-2 neural refinements.
pub type TigerRefinedCallback =
    Option<unsafe extern "C" fn(session_id: u64, revision: u64, user_data: *mut c_void)>;

struct RawCallbackCtx(usize);
// SAFETY: Caller of `tiger_set_refined_callback` guarantees `user_data` remains valid and
// thread-safe while registered until cleared or `tiger_engine_free`.
unsafe impl Send for RawCallbackCtx {}
unsafe impl Sync for RawCallbackCtx {}

/// Register or clear (`callback == None`) a C push notification callback for completed Stage-2
/// neural refinements.
///
/// # Safety
/// `engine` must be a valid pointer from `tiger_engine_new` (or NULL).
/// If `callback` is non-NULL, `user_data` must remain valid for concurrent invocations from the
/// background worker thread until cleared or `tiger_engine_free(engine)`.
#[no_mangle]
pub unsafe extern "C" fn tiger_set_refined_callback(
    engine: *mut TigerEngineHandle,
    callback: TigerRefinedCallback,
    user_data: *mut c_void,
) {
    catch_ffi((), || {
        let Some(handle) = engine.as_ref() else {
            return;
        };
        match callback {
            Some(cb_fn) => {
                let raw_ctx = RawCallbackCtx(user_data as usize);
                handle.host.set_refined_callback(Some(Arc::new(move |sid, rev| {
                    let ptr = raw_ctx.0 as *mut c_void;
                    let _ = panic::catch_unwind(AssertUnwindSafe(|| unsafe {
                        cb_fn(sid, rev, ptr);
                    }));
                })));
            }
            None => handle.host.set_refined_callback(None),
        }
    });
}

/// Execute an in-process Settings/Bridge API request (`method`, `path`, `body_json`) matching
/// `settings.html`'s `window.TigerBridge.request(method, path, bodyJson)` contract.
/// Caller frees with `tiger_string_free`. Returns NULL if `engine`, `method`, or `path` is NULL.
///
/// # Safety
/// `engine` must be a valid pointer from `tiger_engine_new` (or NULL).
/// `method`, `path`, and `body_json` (if non-NULL) must point to valid NUL-terminated UTF-8 strings.
#[no_mangle]
pub unsafe extern "C" fn tiger_bridge_request_json(
    engine: *mut TigerEngineHandle,
    method: *const c_char,
    path: *const c_char,
    body_json: *const c_char,
) -> *mut c_char {
    catch_ffi(ptr::null_mut(), || {
        let Some(handle) = engine.as_ref() else {
            return ptr::null_mut();
        };
        let Some(method_str) = c_str_to_str(method) else {
            return ptr::null_mut();
        };
        let Some(path_str) = c_str_to_str(path) else {
            return ptr::null_mut();
        };
        let body_str = if body_json.is_null() {
            ""
        } else {
            c_str_to_str(body_json).unwrap_or("")
        };
        let resp = dispatch_bridge_request(&handle.host, method_str, path_str, body_str);
        CString::new(resp)
            .map(CString::into_raw)
            .unwrap_or(ptr::null_mut())
    })
}

/// Return discovered extra dictionary packs (`Vec<PackInfo>`) as JSON.
/// Caller must free the returned string with `tiger_string_free`. Returns NULL if `engine` is NULL.
///
/// # Safety
/// `engine` must be a valid pointer from `tiger_engine_new` (or NULL).
#[no_mangle]
pub unsafe extern "C" fn tiger_list_packs_json(engine: *mut TigerEngineHandle) -> *mut c_char {
    catch_ffi(ptr::null_mut(), || {
        let Some(handle) = engine.as_ref() else {
            return ptr::null_mut();
        };
        let packs = handle.host.engine().list_packs();
        to_c_string_ptr(&packs)
    })
}

/// Toggle an extra dictionary pack by ID, persisting `config.json` and updating active sessions.
/// Returns JSON `{"packs":[...],"enabled_packs":[...]}`.
/// Caller must free the returned string with `tiger_string_free`. Returns NULL on error or unknown pack ID.
///
/// # Safety
/// `engine` must be a valid pointer from `tiger_engine_new` (or NULL).
/// `pack_id`, if non-NULL, must point to a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn tiger_toggle_pack_json(
    engine: *mut TigerEngineHandle,
    pack_id: *const c_char,
    enabled: bool,
) -> *mut c_char {
    catch_ffi(ptr::null_mut(), || {
        let Some(handle) = engine.as_ref() else {
            return ptr::null_mut();
        };
        let Some(raw_id) = c_str_to_str(pack_id) else {
            return ptr::null_mut();
        };
        let id = raw_id.trim().to_string();
        if id.is_empty() {
            return ptr::null_mut();
        }
        let known_packs = handle.host.engine().list_packs();
        if !known_packs.iter().any(|p| p.id == id) {
            return ptr::null_mut();
        }
        let mut cfg = handle.host.default_config();
        if enabled {
            if !cfg.enabled_packs.iter().any(|p| p == &id) {
                cfg.enabled_packs.push(id);
            }
        } else {
            cfg.enabled_packs.retain(|p| p != &id);
        }
        let Ok(saved) = handle.host.update_default_config(cfg) else {
            return ptr::null_mut();
        };
        let packs = handle.host.engine().set_enabled_packs(&saved.enabled_packs);
        to_c_string_ptr(&TogglePackJson {
            packs,
            enabled_packs: saved.enabled_packs,
        })
    })
}

/// Forget learned habits and personal entities matching `query` (surface or raw code).
/// Returns JSON `{"deleted":N,"summary":{...}}`.
/// Caller must free the returned string with `tiger_string_free`. Returns NULL on error or empty query.
///
/// # Safety
/// `engine` must be a valid pointer from `tiger_engine_new` (or NULL).
/// `query`, if non-NULL, must point to a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn tiger_forget_habit_json(
    engine: *mut TigerEngineHandle,
    query: *const c_char,
) -> *mut c_char {
    catch_ffi(ptr::null_mut(), || {
        let Some(handle) = engine.as_ref() else {
            return ptr::null_mut();
        };
        let Some(raw_query) = c_str_to_str(query) else {
            return ptr::null_mut();
        };
        let trimmed = raw_query.trim();
        if trimmed.is_empty() {
            return ptr::null_mut();
        }
        match handle.host.engine().forget_user_habit(trimmed) {
            Ok(deleted) => {
                let summary = handle.host.engine().user_store_summary();
                to_c_string_ptr(&ForgetHabitJson { deleted, summary })
            }
            Err(_) => ptr::null_mut(),
        }
    })
}

/// Free a UTF-8 C string returned by any `tiger_*` function. Safe to call with NULL.
///
/// # Safety
/// `ptr` must either be NULL or a pointer previously returned by a `tiger_*` function
/// that has not yet been freed.
#[no_mangle]
pub unsafe extern "C" fn tiger_string_free(ptr: *mut c_char) {
    catch_ffi((), || {
        if !ptr.is_null() {
            drop(CString::from_raw(ptr));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use tiger_types::{EngineStats, InputMode, SessionSnapshot, UserSyncImportReport};

    fn real_data_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root should exist")
            .join("data")
    }

    unsafe fn take_json_string(ptr: *mut c_char) -> String {
        assert!(!ptr.is_null(), "expected non-NULL JSON string pointer");
        let s = CStr::from_ptr(ptr)
            .to_str()
            .expect("FFI string must be valid UTF-8")
            .to_owned();
        tiger_string_free(ptr);
        s
    }

    #[test]
    fn test_null_and_invalid_inputs_are_safe() {
        unsafe {
            assert!(tiger_engine_new(ptr::null()).is_null());

            let bad_dir = CString::new("/nonexistent/tiger_ffi_test_dir_12345").unwrap();
            assert!(tiger_engine_new(bad_dir.as_ptr()).is_null());

            let invalid_utf8: [c_char; 3] = [0xFFu8 as c_char, 0xFEu8 as c_char, 0];
            assert!(tiger_engine_new(invalid_utf8.as_ptr()).is_null());

            tiger_engine_free(ptr::null_mut());
            tiger_string_free(ptr::null_mut());
            tiger_clear_live_context(ptr::null_mut());

            assert_eq!(tiger_session_create(ptr::null_mut()), 0);
            assert!(!tiger_session_destroy(ptr::null_mut(), 1));
            assert!(tiger_process_key_json(ptr::null_mut(), 1, ptr::null(), false).is_null());
            assert!(tiger_process_key_fast_json(ptr::null_mut(), 1, ptr::null(), false).is_null());
            assert!(tiger_poll_refined_json(ptr::null_mut(), 1, 0).is_null());
            assert!(!tiger_sync_context(ptr::null_mut(), 1, ptr::null()));
            assert_eq!(tiger_ingest_live_context(ptr::null_mut(), ptr::null()), 0);
            assert!(tiger_get_config_json(ptr::null_mut(), 1).is_null());
            assert!(tiger_set_config_json(ptr::null_mut(), 1, ptr::null()).is_null());
            assert!(tiger_export_sync_json(ptr::null_mut()).is_null());
            assert!(tiger_import_sync_json(ptr::null_mut(), ptr::null()).is_null());
            assert!(tiger_get_stats_json(ptr::null_mut()).is_null());
            assert!(tiger_list_packs_json(ptr::null_mut()).is_null());
            assert!(tiger_toggle_pack_json(ptr::null_mut(), ptr::null(), true).is_null());
            assert!(tiger_forget_habit_json(ptr::null_mut(), ptr::null()).is_null());
        }
    }

    #[test]
    fn test_packs_and_forget_habit_ffi_exports() {
        let pid = std::process::id();
        let root = std::env::temp_dir().join(format!("tiger-ffi-packs-forget-{pid}"));
        let data_dir = root.join("data");
        let user_dir = root.join("user");
        let dev_dir = data_dir.join("packs").join("developer");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&dev_dir).unwrap();
        std::fs::create_dir_all(&user_dir).unwrap();
        std::fs::write(
            data_dir.join("tigress.dict.yaml"),
            "...\n我\t2302420\tt\ttu\n虎\t150000\tzh\n",
        )
        .unwrap();
        std::fs::write(data_dir.join("en_lexicon.tsv"), "rust\tRust\t-7.6\t1\n").unwrap();
        std::fs::write(data_dir.join("zh_lm.tsv"), "U\t我\t-4.7\nU\t虎\t-6.5\n").unwrap();
        std::fs::write(
            dev_dir.join("manifest.json"),
            r#"{"id":"developer","name":"Developer","version":"1.0.0","en_lexicon":"en.tsv"}"#,
        )
        .unwrap();
        std::fs::write(dev_dir.join("en.tsv"), "kubectl\tkubectl\t-7.5\t1\n").unwrap();

        let data_c = CString::new(data_dir.to_str().unwrap()).unwrap();
        let user_c = CString::new(user_dir.to_str().unwrap()).unwrap();

        unsafe {
            let engine = tiger_engine_new_with_user_dir(data_c.as_ptr(), user_c.as_ptr());
            assert!(!engine.is_null());

            // 1. tiger_list_packs_json
            let packs_json = take_json_string(tiger_list_packs_json(engine));
            let packs: Vec<PackInfo> = serde_json::from_str(&packs_json).unwrap();
            assert_eq!(packs.len(), 1);
            assert_eq!(packs[0].id, "developer");
            assert!(!packs[0].enabled);

            // 2. tiger_toggle_pack_json: unknown/empty -> NULL, valid -> enabled & persisted
            let bad_pack = CString::new("nonexistent").unwrap();
            let empty_pack = CString::new("   ").unwrap();
            assert!(tiger_toggle_pack_json(engine, bad_pack.as_ptr(), true).is_null());
            assert!(tiger_toggle_pack_json(engine, empty_pack.as_ptr(), true).is_null());

            let dev_c = CString::new("developer").unwrap();
            let enable_json = take_json_string(tiger_toggle_pack_json(engine, dev_c.as_ptr(), true));
            let enable_val: serde_json::Value = serde_json::from_str(&enable_json).unwrap();
            assert_eq!(enable_val["enabled_packs"], serde_json::json!(["developer"]));
            assert_eq!(enable_val["packs"][0]["enabled"], serde_json::json!(true));
            assert_eq!(
                tiger_core::load_persisted_config(&user_dir).enabled_packs,
                vec!["developer".to_string()]
            );

            let disable_json =
                take_json_string(tiger_toggle_pack_json(engine, dev_c.as_ptr(), false));
            let disable_val: serde_json::Value = serde_json::from_str(&disable_json).unwrap();
            assert_eq!(disable_val["enabled_packs"], serde_json::json!([]));
            assert_eq!(disable_val["packs"][0]["enabled"], serde_json::json!(false));

            // 3. tiger_forget_habit_json: empty -> NULL, seeded habit -> deleted >= 1
            assert!(tiger_forget_habit_json(engine, empty_pack.as_ptr()).is_null());
            let seed_snap = UserSyncSnapshot {
                version: 2,
                exported_at_secs: 2000,
                cleared_before_epoch: 0,
                habits: vec![tiger_types::UserSyncHabit {
                    raw_code: "zh".to_string(),
                    context_prev: String::new(),
                    surface: "虎".to_string(),
                    pos_hits: 2,
                    locked_hits: 1,
                    neg_hits: 0,
                    updated_at: 2000,
                    effective_weight: None,
                }],
                bigrams: Vec::new(),
                negative_feedback: Vec::new(),
                personal_entities: Vec::new(),
            };
            let seed_c = CString::new(serde_json::to_string(&seed_snap).unwrap()).unwrap();
            let _ = take_json_string(tiger_import_sync_json(engine, seed_c.as_ptr()));

            let query_c = CString::new("虎").unwrap();
            let forget_json = take_json_string(tiger_forget_habit_json(engine, query_c.as_ptr()));
            let forget_val: serde_json::Value = serde_json::from_str(&forget_json).unwrap();
            assert!(forget_val["deleted"].as_u64().unwrap() >= 1);
            assert_eq!(forget_val["summary"]["habit_count"], serde_json::json!(0));

            tiger_engine_free(engine);
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_full_ffi_lifecycle_against_real_data() {
        let data_dir = real_data_dir();
        assert!(
            data_dir.is_dir(),
            "expected workspace data dir at {}",
            data_dir.display()
        );
        let data_dir_c = CString::new(data_dir.to_str().unwrap()).unwrap();

        unsafe {
            let engine = tiger_engine_new(data_dir_c.as_ptr());
            assert!(!engine.is_null(), "tiger_engine_new should load real data/");

            // 1. Engine stats
            let stats_json = take_json_string(tiger_get_stats_json(engine));
            let stats: EngineStats = serde_json::from_str(&stats_json).unwrap();
            assert!(stats.tiger_char_count > 50_000);
            assert!(stats.en_word_count > 0);

            // 2. Session creation
            let sid1 = tiger_session_create(engine);
            let sid2 = tiger_session_create(engine);
            assert_ne!(sid1, 0);
            assert_ne!(sid2, 0);
            assert_ne!(sid1, sid2);

            // 3. Process keys (normal typing -> "写个")
            let mut last_snap: Option<SessionSnapshot> = None;
            for ch in ['w', 'f', 'j', 'g'] {
                let action_json =
                    CString::new(serde_json::to_string(&KeyAction::Char { ch }).unwrap()).unwrap();
                let resp = take_json_string(tiger_process_key_json(
                    engine,
                    sid1,
                    action_json.as_ptr(),
                    false,
                ));
                last_snap = Some(serde_json::from_str(&resp).unwrap());
            }
            let typed_snap = last_snap.unwrap();
            assert!(!typed_snap.candidates.is_empty());
            assert_eq!(typed_snap.candidates[0].text, "写个");
            assert_eq!(typed_snap.active_key_count, 4);

            // Invalid JSON / unknown session return NULL
            let bad_json = CString::new("{not valid json").unwrap();
            assert!(tiger_process_key_json(engine, sid1, bad_json.as_ptr(), false).is_null());
            let space_json = CString::new(serde_json::to_string(&KeyAction::Space).unwrap()).unwrap();
            assert!(tiger_process_key_json(engine, 999_999, space_json.as_ptr(), false).is_null());

            // 4. Secure input passthrough returns an Idle snapshot and must NOT mutate session preedit
            let secret_char =
                CString::new(serde_json::to_string(&KeyAction::Char { ch: 'x' }).unwrap()).unwrap();
            let secure_resp = take_json_string(tiger_process_key_json(
                engine,
                sid1,
                secret_char.as_ptr(),
                true,
            ));
            let secure_snap: SessionSnapshot = serde_json::from_str(&secure_resp).unwrap();
            assert_eq!(secure_snap.mode, InputMode::Idle);
            assert_eq!(secure_snap.active_key_count, 0);
            assert!(secure_snap.candidates.is_empty());
            assert!(secure_snap.committed.is_none());

            // Commit via Space (proving the secure-input `'x'` did not pollute `"写个"`)
            let commit_resp = take_json_string(tiger_process_key_json(
                engine,
                sid1,
                space_json.as_ptr(),
                false,
            ));
            let commit_snap: SessionSnapshot = serde_json::from_str(&commit_resp).unwrap();
            assert_eq!(commit_snap.committed.as_deref(), Some("写个"));
            assert_eq!(commit_snap.mode, InputMode::Idle);

            // 5. Sync surrounding left context
            let ctx = CString::new("前面已经输入的中文内容").unwrap();
            assert!(tiger_sync_context(engine, sid1, ctx.as_ptr()));
            assert!(!tiger_sync_context(engine, 999_999, ctx.as_ptr()));
            assert!(!tiger_sync_context(engine, sid1, ptr::null()));

            // 6. Ingest & clear live context
            let live_text = CString::new("正在编辑 TigerEngineHandle 架构文档和核心解码器").unwrap();
            let ingested = tiger_ingest_live_context(engine, live_text.as_ptr());
            assert!(ingested >= 2, "expected >= 2 ingested entities, got {ingested}");
            assert_eq!(tiger_ingest_live_context(engine, ptr::null()), 0);
            tiger_clear_live_context(engine);

            // 7. Get & set DecodeConfig
            let cfg_json = take_json_string(tiger_get_config_json(engine, sid1));
            let mut cfg: DecodeConfig = serde_json::from_str(&cfg_json).unwrap();
            let toggled = !cfg.enable_1jian_stem2;
            cfg.enable_1jian_stem2 = toggled;

            let new_cfg_c = CString::new(serde_json::to_string(&cfg).unwrap()).unwrap();
            let set_snap_json =
                take_json_string(tiger_set_config_json(engine, sid1, new_cfg_c.as_ptr()));
            let set_snap: SessionSnapshot = serde_json::from_str(&set_snap_json).unwrap();
            assert_eq!(set_snap.mode, InputMode::Idle);

            let cfg_after_json = take_json_string(tiger_get_config_json(engine, sid1));
            let cfg_after: DecodeConfig = serde_json::from_str(&cfg_after_json).unwrap();
            assert_eq!(cfg_after.enable_1jian_stem2, toggled);

            assert!(tiger_get_config_json(engine, 999_999).is_null());
            assert!(tiger_set_config_json(engine, sid1, bad_json.as_ptr()).is_null());

            // 8. Export & import `.tigersync` JSON snapshot
            let exported_json = take_json_string(tiger_export_sync_json(engine));
            let exported_snapshot: UserSyncSnapshot = serde_json::from_str(&exported_json).unwrap();
            assert!(exported_snapshot.version >= 1);

            let exported_c = CString::new(exported_json).unwrap();
            let import_report_json =
                take_json_string(tiger_import_sync_json(engine, exported_c.as_ptr()));
            let _report: UserSyncImportReport = serde_json::from_str(&import_report_json).unwrap();
            assert!(tiger_import_sync_json(engine, bad_json.as_ptr()).is_null());

            // 9. Destroy sessions & free engine
            assert!(tiger_session_destroy(engine, sid1));
            assert!(!tiger_session_destroy(engine, sid1));
            assert!(tiger_session_destroy(engine, sid2));
            tiger_engine_free(engine);
        }
    }

    fn build_synthetic_tgrnn01_bytes(
        extra_chars: &[char],
        lm_bias_overrides: &[(usize, f32)],
    ) -> Vec<u8> {
        const HEADER_SIZE: usize = 256;
        const SPECIALS: [&str; 6] = ["<pad>", "<unk>", "<bos>", "<eos>", "<en>", "<num>"];
        let d_model = 16usize;
        let n_layers = 1usize;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let d_ff = 24usize;
        let max_seq_len = 32usize;
        let top_k_rerank = 8usize;
        let head_dim = d_model / n_heads;
        let kv_dim = n_kv_heads * head_dim;
        let vocab_size = SPECIALS.len() + extra_chars.len();

        let push_align4 = |buf: &mut Vec<u8>| {
            while buf.len() % 4 != 0 {
                buf.push(0);
            }
        };
        let push_f32_vec = |buf: &mut Vec<u8>, vals: &[f32]| {
            push_align4(buf);
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        };
        let push_zero_qlinear = |buf: &mut Vec<u8>, rows: usize, cols: usize| {
            push_f32_vec(buf, &vec![0.0f32; rows]);
            buf.extend(std::iter::repeat_n(0u8, rows * cols));
        };

        let mut buf = vec![0u8; HEADER_SIZE];
        let vocab_offset = buf.len() as u64;
        for &tok in &SPECIALS {
            let b = tok.as_bytes();
            buf.extend_from_slice(&(b.len() as u16).to_le_bytes());
            buf.extend_from_slice(b);
        }
        for &ch in extra_chars {
            let mut tmp = [0u8; 4];
            let b = ch.encode_utf8(&mut tmp).as_bytes();
            buf.extend_from_slice(&(b.len() as u16).to_le_bytes());
            buf.extend_from_slice(b);
        }
        let vocab_bytes = (buf.len() as u64) - vocab_offset;

        push_align4(&mut buf);
        let weights_offset = buf.len() as u64;
        push_zero_qlinear(&mut buf, vocab_size, d_model);
        for _ in 0..n_layers {
            push_f32_vec(&mut buf, &vec![1.0f32; d_model]);
            push_zero_qlinear(&mut buf, d_model, d_model);
            push_zero_qlinear(&mut buf, kv_dim, d_model);
            push_zero_qlinear(&mut buf, kv_dim, d_model);
            push_zero_qlinear(&mut buf, d_model, d_model);
            push_f32_vec(&mut buf, &vec![1.0f32; d_model]);
            push_zero_qlinear(&mut buf, d_ff, d_model);
            push_zero_qlinear(&mut buf, d_ff, d_model);
            push_zero_qlinear(&mut buf, d_model, d_ff);
        }
        push_f32_vec(&mut buf, &vec![1.0f32; d_model]);
        push_zero_qlinear(&mut buf, vocab_size, d_model);

        let mut lm_bias = vec![-2.0f32; vocab_size];
        for &(id, val) in lm_bias_overrides {
            if id < vocab_size {
                lm_bias[id] = val;
            }
        }
        push_f32_vec(&mut buf, &lm_bias);
        push_f32_vec(&mut buf, &vec![0.0f32; d_model]);
        push_f32_vec(&mut buf, &[0.25f32]);

        let weights_bytes = (buf.len() as u64) - weights_offset;
        let total_file_bytes = buf.len() as u64;

        buf[0..8].copy_from_slice(b"TGRNN01\0");
        buf[8..12].copy_from_slice(&1u32.to_le_bytes());
        buf[12..16].copy_from_slice(&(HEADER_SIZE as u32).to_le_bytes());
        buf[16..24].copy_from_slice(&total_file_bytes.to_le_bytes());
        buf[24..28].copy_from_slice(&(vocab_size as u32).to_le_bytes());
        buf[28..32].copy_from_slice(&(d_model as u32).to_le_bytes());
        buf[32..36].copy_from_slice(&(n_layers as u32).to_le_bytes());
        buf[36..40].copy_from_slice(&(n_heads as u32).to_le_bytes());
        buf[40..44].copy_from_slice(&(n_kv_heads as u32).to_le_bytes());
        buf[44..48].copy_from_slice(&(d_ff as u32).to_le_bytes());
        buf[48..52].copy_from_slice(&(max_seq_len as u32).to_le_bytes());
        buf[52..56].copy_from_slice(&10_000.0f32.to_le_bytes());
        buf[56..60].copy_from_slice(&1e-5f32.to_le_bytes());
        buf[60..64].copy_from_slice(&(top_k_rerank as u32).to_le_bytes());
        buf[64..68].copy_from_slice(&1.0f32.to_le_bytes());
        buf[68..72].copy_from_slice(&0.0f32.to_le_bytes());
        buf[72..76].copy_from_slice(&20.0f32.to_le_bytes());
        buf[76..80].copy_from_slice(&0.25f32.to_le_bytes());
        buf[80..84].copy_from_slice(&0.10f32.to_le_bytes());
        buf[84..88].copy_from_slice(&2.0f32.to_le_bytes());
        buf[88..96].copy_from_slice(&vocab_offset.to_le_bytes());
        buf[96..104].copy_from_slice(&vocab_bytes.to_le_bytes());
        buf[104..112].copy_from_slice(&weights_offset.to_le_bytes());
        buf[112..120].copy_from_slice(&weights_bytes.to_le_bytes());
        buf
    }

    #[test]
    fn test_ffi_two_phase_fast_poll_refined_space_commit_and_clean_free() {
        use std::fs;
        use std::thread;
        use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

        #[derive(serde::Deserialize)]
        struct PollResp {
            ready: bool,
            snapshot: Option<SessionSnapshot>,
        }

        let unique = format!(
            "tiger_ffi_async_test_{}_{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        );
        let temp_dir = std::env::temp_dir().join(unique);
        fs::create_dir_all(&temp_dir).expect("create temp test dir");
        fs::write(
            temp_dir.join("tigress.dict.yaml"),
            "...\n人\t2289348\tjr\n仅\t92355\tjr\n写\t109315\twf\n",
        )
        .unwrap();
        fs::write(temp_dir.join("en_lexicon.tsv"), "rust\trust\t-7.6\t1\n").unwrap();
        fs::write(
            temp_dir.join("zh_lm.tsv"),
            "U\t人\t-4.7\nU\t仅\t-6.0\nU\t写\t-7.3\nB\t写人\t-2.0\nB\t写仅\t-2.4\n",
        )
        .unwrap();
        let nn_bytes = build_synthetic_tgrnn01_bytes(&['写', '人', '仅'], &[(6, 0.0), (7, 0.0), (8, 8.0)]);
        fs::write(temp_dir.join("tiger-micro-4l.tgrnn"), nn_bytes).unwrap();

        let dir_c = CString::new(temp_dir.to_str().unwrap()).unwrap();
        unsafe {
            let engine = tiger_engine_new(dir_c.as_ptr());
            assert!(!engine.is_null(), "tiger_engine_new should load temp dir");

            let stats_json = take_json_string(tiger_get_stats_json(engine));
            let stats: EngineStats = serde_json::from_str(&stats_json).unwrap();
            assert!(
                stats.has_neural,
                "synthetic tiger-micro-4l.tgrnn must be auto-mounted"
            );

            let sid = tiger_session_create(engine);
            assert_ne!(sid, 0);

            let mut cfg = DecodeConfig::default();
            cfg.enable_user_learning = false;
            let cfg_c = CString::new(serde_json::to_string(&cfg).unwrap()).unwrap();
            let _ = take_json_string(tiger_set_config_json(engine, sid, cfg_c.as_ptr()));

            // 1. Rapid burst via tiger_process_key_fast_json (`wfjr`):
            // returns immediate Stage-1 (`写人`, neural_pending=true).
            let mut last_snap: Option<SessionSnapshot> = None;
            for ch in ['w', 'f', 'j', 'r'] {
                let act_c =
                    CString::new(serde_json::to_string(&KeyAction::Char { ch }).unwrap()).unwrap();
                let resp = take_json_string(tiger_process_key_fast_json(
                    engine,
                    sid,
                    act_c.as_ptr(),
                    false,
                ));
                let snap: SessionSnapshot = serde_json::from_str(&resp).unwrap();
                assert!(snap.neural_pending);
                last_snap = Some(snap);
            }
            let fast = last_snap.unwrap();
            assert_eq!(fast.candidates[0].text, "写人");

            // 2. Poll via tiger_poll_refined_json delivers Stage-2 (`写仅`, ready=true).
            let deadline = Instant::now() + Duration::from_secs(3);
            let refined = loop {
                let poll_json = take_json_string(tiger_poll_refined_json(engine, sid, fast.revision));
                let parsed: PollResp = serde_json::from_str(&poll_json).unwrap();
                if parsed.ready {
                    break parsed.snapshot.expect("ready=true must carry snapshot");
                }
                assert!(parsed.snapshot.is_none());
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for tiger_poll_refined_json"
                );
                thread::sleep(Duration::from_millis(1));
            };
            assert_eq!(refined.revision, fast.revision);
            assert!(!refined.neural_pending);
            assert_eq!(refined.candidates[0].text, "写仅");

            // Second poll returns {"ready":false,"snapshot":null}
            let poll_again: PollResp =
                serde_json::from_str(&take_json_string(tiger_poll_refined_json(engine, sid, 0)))
                    .unwrap();
            assert!(!poll_again.ready);
            assert!(poll_again.snapshot.is_none());

            // 3. Space commit immediately after fast preedit (`jr`) commits Stage-2 ("仅")!
            let esc_c = CString::new(serde_json::to_string(&KeyAction::Escape).unwrap()).unwrap();
            let _ = take_json_string(tiger_process_key_fast_json(engine, sid, esc_c.as_ptr(), false));
            for ch in ['j', 'r'] {
                let act_c =
                    CString::new(serde_json::to_string(&KeyAction::Char { ch }).unwrap()).unwrap();
                let _ = take_json_string(tiger_process_key_fast_json(
                    engine,
                    sid,
                    act_c.as_ptr(),
                    false,
                ));
            }
            let space_c = CString::new(serde_json::to_string(&KeyAction::Space).unwrap()).unwrap();
            let commit_snap: SessionSnapshot = serde_json::from_str(&take_json_string(
                tiger_process_key_fast_json(engine, sid, space_c.as_ptr(), false),
            ))
            .unwrap();
            assert!(!commit_snap.neural_pending);
            assert_eq!(commit_snap.committed.as_deref(), Some("仅"));

            // 4. Queue one more fast preedit and immediately free handle: worker joins cleanly!
            let j_c =
                CString::new(serde_json::to_string(&KeyAction::Char { ch: 'j' }).unwrap()).unwrap();
            let _ = take_json_string(tiger_process_key_fast_json(engine, sid, j_c.as_ptr(), false));
            tiger_engine_free(engine);
        }

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn test_bridge_request_json_settings_contract() {
        let temp_root = std::env::temp_dir().join(format!(
            "tiger_ffi_bridge_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let data_dir = temp_root.join("data");
        let user_dir = temp_root.join("user");
        std::fs::create_dir_all(&data_dir).unwrap();
        std::fs::write(data_dir.join("tigress.dict.yaml"), "...\n我\t2302420\tt\ttu\n").unwrap();
        std::fs::write(data_dir.join("en_lexicon.tsv"), "rust\tRust\t-7.6\t1\n").unwrap();
        std::fs::write(data_dir.join("zh_lm.tsv"), "U\t我\t-4.7\n").unwrap();

        unsafe {
            let d_c = CString::new(data_dir.to_str().unwrap()).unwrap();
            let u_c = CString::new(user_dir.to_str().unwrap()).unwrap();
            let engine = tiger_engine_new_with_user_dir(d_c.as_ptr(), u_c.as_ptr());
            assert!(!engine.is_null());

            let get_c = CString::new("GET").unwrap();
            let post_c = CString::new("POST").unwrap();
            let status_p = CString::new("/api/status").unwrap();
            let cfg_p = CString::new("/api/config").unwrap();
            let store_p = CString::new("/api/user_store").unwrap();
            let upsert_p = CString::new("/api/phrases/upsert").unwrap();

            let status_raw = take_json_string(tiger_bridge_request_json(
                engine,
                get_c.as_ptr(),
                status_p.as_ptr(),
                ptr::null(),
            ));
            let status_val: serde_json::Value = serde_json::from_str(&status_raw).unwrap();
            assert!(status_val["stats"]["tiger_char_count"].as_u64().unwrap() >= 1);

            let mut cfg: DecodeConfig =
                serde_json::from_value(status_val["default_config"].clone()).unwrap();
            cfg.enable_1jian_stem2 = true;
            let cfg_body = CString::new(serde_json::to_string(&cfg).unwrap()).unwrap();
            let saved_raw = take_json_string(tiger_bridge_request_json(
                engine,
                post_c.as_ptr(),
                cfg_p.as_ptr(),
                cfg_body.as_ptr(),
            ));
            let saved_cfg: DecodeConfig = serde_json::from_str(&saved_raw).unwrap();
            assert!(saved_cfg.enable_1jian_stem2);

            let store0_raw = take_json_string(tiger_bridge_request_json(
                engine,
                get_c.as_ptr(),
                store_p.as_ptr(),
                ptr::null(),
            ));
            let store0_val: serde_json::Value = serde_json::from_str(&store0_raw).unwrap();
            let base_phrases = store0_val["custom_phrase_count"].as_u64().unwrap();

            let phrase_body =
                CString::new(r#"{"code":"/hi","content":"你好","comment":"greet"}"#).unwrap();
            let store_raw = take_json_string(tiger_bridge_request_json(
                engine,
                post_c.as_ptr(),
                upsert_p.as_ptr(),
                phrase_body.as_ptr(),
            ));
            let store_val: serde_json::Value = serde_json::from_str(&store_raw).unwrap();
            assert_eq!(store_val["custom_phrase_count"].as_u64(), Some(base_phrases + 1));

            let store2_raw = take_json_string(tiger_bridge_request_json(
                engine,
                get_c.as_ptr(),
                store_p.as_ptr(),
                ptr::null(),
            ));
            let store2_val: serde_json::Value = serde_json::from_str(&store2_raw).unwrap();
            assert_eq!(store2_val["custom_phrase_count"].as_u64(), Some(base_phrases + 1));

            tiger_engine_free(engine);
        }

        let _ = std::fs::remove_dir_all(&temp_root);
    }
}
