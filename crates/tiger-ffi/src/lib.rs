//! Stateless narrow C ABI wrapper around `tiger-core` (`Engine` + `SessionPool`).
//!
//! Every exported `extern "C"` function matches `crates/tiger-ffi/include/tiger_ffi.h`,
//! catches panics across the FFI boundary, and handles NULL pointers and invalid UTF-8 cleanly.

use std::ffi::{c_char, CStr, CString};
use std::panic::{self, AssertUnwindSafe};
use std::path::Path;
use std::ptr;
use std::sync::Mutex;

use serde::Serialize;
use tiger_core::{Engine, SessionPool};
use tiger_types::{DecodeConfig, KeyAction, UserSyncSnapshot};

/// Opaque handle owning a loaded `Engine` and a mutex-guarded LRU `SessionPool`.
pub struct TigerEngineHandle {
    engine: Engine,
    pool: Mutex<SessionPool>,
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
    catch_ffi(ptr::null_mut(), || {
        let Some(dir_str) = c_str_to_str(data_dir) else {
            return ptr::null_mut();
        };
        if dir_str.is_empty() {
            return ptr::null_mut();
        }
        match Engine::load_from_dir(Path::new(dir_str)) {
            Ok(engine) => Box::into_raw(Box::new(TigerEngineHandle {
                engine,
                pool: Mutex::new(SessionPool::new()),
            })),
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

/// Create a new LRU-managed session for `app_id` (may be NULL). Returns 0 on error.
///
/// # Safety
/// `engine` must be a valid pointer from `tiger_engine_new` (or NULL).
/// `app_id`, if non-NULL, must point to a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn tiger_session_create(
    engine: *mut TigerEngineHandle,
    app_id: *const c_char,
) -> u64 {
    catch_ffi(0, || {
        let Some(handle) = engine.as_ref() else {
            return 0;
        };
        let app_opt = if app_id.is_null() {
            None
        } else {
            let Some(s) = c_str_to_str(app_id) else {
                return 0;
            };
            if s.is_empty() {
                None
            } else {
                Some(s.to_owned())
            }
        };
        let Ok(mut pool) = handle.pool.lock() else {
            return 0;
        };
        pool.create_session(app_opt, DecodeConfig::default())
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
        let Ok(mut pool) = handle.pool.lock() else {
            return false;
        };
        pool.destroy_session(session_id)
    })
}

/// Process a `KeyAction` encoded as UTF-8 JSON.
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
        let Ok(mut pool) = handle.pool.lock() else {
            return ptr::null_mut();
        };
        match pool.process_key(&handle.engine, session_id, action, secure_input) {
            Some(snapshot) => to_c_string_ptr(&snapshot),
            None => ptr::null_mut(),
        }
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
        let Ok(mut pool) = handle.pool.lock() else {
            return false;
        };
        pool.sync_context(session_id, left_str)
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
        let Ok(mut pool) = handle.pool.lock() else {
            return 0;
        };
        pool.ingest_live_context_text(text_str)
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
        if let Ok(mut pool) = handle.pool.lock() {
            pool.clear_live_context();
        }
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
        let Ok(pool) = handle.pool.lock() else {
            return ptr::null_mut();
        };
        match pool.get_session(session_id) {
            Some(session) => to_c_string_ptr(session.config()),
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
        let Ok(mut pool) = handle.pool.lock() else {
            return ptr::null_mut();
        };
        match pool.get_session_mut(session_id) {
            Some(session) => {
                let snapshot = session.set_config(&handle.engine, config);
                to_c_string_ptr(&snapshot)
            }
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
        let snapshot = handle.engine.export_sync_snapshot();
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
        match handle.engine.import_sync_snapshot(&snapshot) {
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
        let stats = handle.engine.stats();
        to_c_string_ptr(&stats)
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

            assert_eq!(tiger_session_create(ptr::null_mut(), ptr::null()), 0);
            assert!(!tiger_session_destroy(ptr::null_mut(), 1));
            assert!(tiger_process_key_json(ptr::null_mut(), 1, ptr::null(), false).is_null());
            assert!(!tiger_sync_context(ptr::null_mut(), 1, ptr::null()));
            assert_eq!(tiger_ingest_live_context(ptr::null_mut(), ptr::null()), 0);
            assert!(tiger_get_config_json(ptr::null_mut(), 1).is_null());
            assert!(tiger_set_config_json(ptr::null_mut(), 1, ptr::null()).is_null());
            assert!(tiger_export_sync_json(ptr::null_mut()).is_null());
            assert!(tiger_import_sync_json(ptr::null_mut(), ptr::null()).is_null());
            assert!(tiger_get_stats_json(ptr::null_mut()).is_null());
        }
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

            // 2. Session creation (named app_id + NULL app_id + invalid UTF-8 rejection)
            let app_id = CString::new("com.apple.Terminal").unwrap();
            let sid1 = tiger_session_create(engine, app_id.as_ptr());
            let sid2 = tiger_session_create(engine, ptr::null());
            assert_ne!(sid1, 0);
            assert_ne!(sid2, 0);
            assert_ne!(sid1, sid2);

            let invalid_utf8: [c_char; 3] = [0xFFu8 as c_char, 0xFEu8 as c_char, 0];
            assert_eq!(tiger_session_create(engine, invalid_utf8.as_ptr()), 0);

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
}
