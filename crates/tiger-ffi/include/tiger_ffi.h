#ifndef TIGER_FFI_H
#define TIGER_FFI_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TigerEngineHandle TigerEngineHandle;

/// Load engine from `data_dir` (UTF-8 path). Returns NULL on failure.
TigerEngineHandle *tiger_engine_new(const char *data_dir);

/// Load read-only assets from `data_dir` and store writable `config.json`, `user_habits.db`, and
/// optional user models (`models/`) inside `user_dir` (may be NULL to fall back to `data_dir`).
TigerEngineHandle *tiger_engine_new_with_user_dir(const char *data_dir, const char *user_dir);

/// Destroy an engine handle created by `tiger_engine_new`. Safe to call with NULL.
void tiger_engine_free(TigerEngineHandle *engine);

/// Create a new LRU-managed session. Returns 0 on error.
uint64_t tiger_session_create(TigerEngineHandle *engine);

/// Destroy a session by ID.
bool tiger_session_destroy(TigerEngineHandle *engine, uint64_t session_id);

/// Process a `KeyAction` encoded as UTF-8 JSON with cross-keystroke `NeuralCancelToken` preemption.
/// When `secure_input` is true, returns a passthrough snapshot without mutating state or habits.
/// Caller must free the returned string with `tiger_string_free`. Returns NULL on error.
char *tiger_process_key_json(
    TigerEngineHandle *engine,
    uint64_t session_id,
    const char *action_json,
    bool secure_input
);

/// Two-phase fast keystroke processing: returns immediate Stage-1 candidates (`neural_pending: true`)
/// on non-committing preedit edits while scheduling background Stage-2 neural refinement, and always
/// runs full Stage-2 on commit actions (`Space`, candidate selection, punctuation commits).
/// Caller must free the returned string with `tiger_string_free`. Returns NULL on error.
char *tiger_process_key_fast_json(
    TigerEngineHandle *engine,
    uint64_t session_id,
    const char *action_json,
    bool secure_input
);

/// Non-blocking poll for a completed background Stage-2 neural refinement for `session_id` at
/// `revision >= after_revision` (`after_revision == 0` accepts any ready snapshot for the current
/// generation). Returns JSON `{"ready":false,"snapshot":null}` or `{"ready":true,"snapshot":{...}}`.
/// Caller must free the returned string with `tiger_string_free`. Returns NULL if `engine` is NULL.
char *tiger_poll_refined_json(
    TigerEngineHandle *engine,
    uint64_t session_id,
    uint64_t after_revision
);

/// Sync text immediately to the left of the cursor from the host app.
bool tiger_sync_context(
    TigerEngineHandle *engine,
    uint64_t session_id,
    const char *surrounding_left
);

/// Ingest ephemeral live-context entities from the active window/document.
size_t tiger_ingest_live_context(TigerEngineHandle *engine, const char *text);

/// Clear ephemeral live-context entities.
void tiger_clear_live_context(TigerEngineHandle *engine);

/// Get active `DecodeConfig` as JSON for `session_id`. Caller frees with `tiger_string_free`.
char *tiger_get_config_json(TigerEngineHandle *engine, uint64_t session_id);

/// Update `DecodeConfig` from JSON for `session_id`, returning updated `SessionSnapshot` JSON.
/// Caller frees with `tiger_string_free`.
char *tiger_set_config_json(
    TigerEngineHandle *engine,
    uint64_t session_id,
    const char *config_json
);

/// Export portable `.tigersync` JSON snapshot. Caller frees with `tiger_string_free`.
char *tiger_export_sync_json(TigerEngineHandle *engine);

/// Import portable `.tigersync` JSON snapshot, returning `UserSyncImportReport` JSON.
/// Caller frees with `tiger_string_free`.
char *tiger_import_sync_json(TigerEngineHandle *engine, const char *sync_json);

/// Return `EngineStats` as JSON. Caller frees with `tiger_string_free`.
char *tiger_get_stats_json(TigerEngineHandle *engine);

/// Return `RuntimeStatus` (stats, persisted default config, sessions, dirs) as JSON.
/// Caller frees with `tiger_string_free`.
char *tiger_get_status_json(TigerEngineHandle *engine);

/// Return the persisted global default `DecodeConfig` as JSON. Caller frees with `tiger_string_free`.
char *tiger_get_default_config_json(TigerEngineHandle *engine);

/// Update & persist the global default `DecodeConfig` and broadcast to all active sessions.
/// Returns updated `DecodeConfig` JSON. Caller frees with `tiger_string_free`.
char *tiger_set_default_config_json(TigerEngineHandle *engine, const char *config_json);

/// Hot-reload dictionaries, models, user store, and `config.json`, returning `RuntimeStatus` JSON.
/// Caller frees with `tiger_string_free`.
char *tiger_reload_engine_json(TigerEngineHandle *engine);

/// Return `UserStoreSummary` (custom phrases, habits, lookup notebook) as JSON.
/// Caller frees with `tiger_string_free`.
char *tiger_get_user_store_json(TigerEngineHandle *engine);

/// Upsert a custom phrase from `UpsertPhraseRequest` JSON, returning `UserStoreSummary` JSON.
/// Caller frees with `tiger_string_free`.
char *tiger_upsert_phrase_json(TigerEngineHandle *engine, const char *req_json);

/// Delete a custom phrase by ID, returning `UserStoreSummary` JSON. Caller frees with `tiger_string_free`.
char *tiger_delete_phrase_json(TigerEngineHandle *engine, int64_t phrase_id);

/// Clear learned habits (and optionally phrases/notebook), returning `UserStoreSummary` JSON.
/// Caller frees with `tiger_string_free`.
char *tiger_clear_habits_json(
    TigerEngineHandle *engine,
    bool clear_phrases,
    bool clear_notebook
);

/// Optional push notification callback invoked on the background neural worker thread when a
/// Stage-2 refinement finishes for `(session_id, revision)`.
typedef void (*TigerRefinedCallback)(uint64_t session_id, uint64_t revision, void *user_data);

/// Register or clear (`callback == NULL`) a push notification callback for completed Stage-2
/// neural refinements.
void tiger_set_refined_callback(
    TigerEngineHandle *engine,
    TigerRefinedCallback callback,
    void *user_data
);

/// Execute an in-process Settings/Bridge API request (`method`, `path`, `body_json`) matching
/// `settings.html`'s `window.TigerBridge.request(method, path, bodyJson)` contract.
/// Always returns a heap-allocated UTF-8 JSON object (`{"error":"..."}` on failure, or NULL if
/// `engine` is NULL). Caller frees with `tiger_string_free`.
char *tiger_bridge_request_json(
    TigerEngineHandle *engine,
    const char *method,
    const char *path,
    const char *body_json
);

/// Return discovered extra dictionary packs (`PackInfo[]`) as JSON.
/// Caller frees with `tiger_string_free`.
char *tiger_list_packs_json(TigerEngineHandle *engine);

/// Toggle an extra dictionary pack by ID, persisting `config.json` and broadcasting to sessions.
/// Returns JSON `{"packs":[...],"enabled_packs":[...]}`. Caller frees with `tiger_string_free`.
char *tiger_toggle_pack_json(TigerEngineHandle *engine, const char *pack_id, bool enabled);

/// Forget learned habits and personal entities matching `query` (surface or raw code).
/// Returns JSON `{"deleted":N,"summary":{...}}`. Caller frees with `tiger_string_free`.
char *tiger_forget_habit_json(TigerEngineHandle *engine, const char *query);

/// Free a UTF-8 C string returned by any `tiger_*` function. Safe to call with NULL.
void tiger_string_free(char *ptr);

#ifdef __cplusplus
}
#endif

#endif /* TIGER_FFI_H */
