#ifndef TIGER_FFI_H
#define TIGER_FFI_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TigerEngineHandle TigerEngineHandle;

/// Load assets from `data_dir` and writable config/habits/models from `user_dir` (NULL -> `data_dir`).
TigerEngineHandle *tiger_engine_new_with_user_dir(const char *data_dir, const char *user_dir);

/// Destroy an engine handle created by `tiger_engine_new_with_user_dir` (NULL-safe).
void tiger_engine_free(TigerEngineHandle *engine);

/// Create a new LRU-managed session (returns 0 on error).
uint64_t tiger_session_create(TigerEngineHandle *engine);

/// Destroy a session by ID.
bool tiger_session_destroy(TigerEngineHandle *engine, uint64_t session_id);

/// Process a `KeyAction` JSON synchronously (with cross-keystroke preemption). Free with `tiger_string_free`.
char *tiger_process_key_json(TigerEngineHandle *engine, uint64_t session_id, const char *action_json, bool secure_input);

/// Two-phase fast keystroke processing (`neural_pending: true` on preedit, full Stage-2 on commit). Free with `tiger_string_free`.
char *tiger_process_key_fast_json(TigerEngineHandle *engine, uint64_t session_id, const char *action_json, bool secure_input);

/// Non-blocking poll for completed Stage-2 refinement (`revision >= after_revision`). Free with `tiger_string_free`.
char *tiger_poll_refined_json(TigerEngineHandle *engine, uint64_t session_id, uint64_t after_revision);

/// Sync surrounding text to the left of the cursor from the host app.
bool tiger_sync_context(TigerEngineHandle *engine, uint64_t session_id, const char *surrounding_left);

/// Return `EngineStats` as JSON. Free with `tiger_string_free`.
char *tiger_get_stats_json(TigerEngineHandle *engine);

/// Execute an in-process `/api/*` JSON request matching `window.TigerBridge.request(method, path, bodyJson)`.
char *tiger_bridge_request_json(TigerEngineHandle *engine, const char *method, const char *path, const char *body_json);

/// Free a UTF-8 C string returned by any `tiger_*` function (NULL-safe).
void tiger_string_free(char *ptr);

#ifdef __cplusplus
}
#endif

#endif /* TIGER_FFI_H */
