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

/// Destroy an engine handle created by `tiger_engine_new`. Safe to call with NULL.
void tiger_engine_free(TigerEngineHandle *engine);

/// Create a new LRU-managed session for `app_id` (may be NULL). Returns 0 on error.
uint64_t tiger_session_create(TigerEngineHandle *engine, const char *app_id);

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

/// Free a UTF-8 C string returned by any `tiger_*` function. Safe to call with NULL.
void tiger_string_free(char *ptr);

#ifdef __cplusplus
}
#endif

#endif /* TIGER_FFI_H */
