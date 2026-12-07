//! Stateless narrow C ABI wrapper around `tiger-core` (`AsyncEngineHost`).
//! Matches `crates/tiger-ffi/include/tiger_ffi.h` and catches panics across the FFI boundary.

use std::ffi::{c_char, CStr, CString};
use std::panic::{self, AssertUnwindSafe};
use std::path::PathBuf;
use std::ptr;

use serde::Serialize;
use tiger_core::AsyncEngineHost;
use tiger_types::{
    ClearHabitsRequest, DecodeConfig, DeletePhraseRequest, ForgetHabitRequest, ForgetHabitResponse,
    KeyAction, PollRefinedResponse, TogglePackRequest, TogglePackResponse, UpsertPhraseRequest,
    UserSyncSnapshot,
};

#[cfg(target_os = "android")]
mod android_jni;

pub struct TigerEngineHandle {
    pub(crate) host: AsyncEngineHost,
}

#[derive(Serialize)]
struct ErrorBody<'a> {
    error: &'a str,
}

fn json_ok<T: Serialize>(val: &T) -> String {
    serde_json::to_string(val).unwrap_or_else(|e| json_err(&e.to_string()))
}

fn json_err(msg: &str) -> String {
    serde_json::to_string(&ErrorBody { error: msg })
        .unwrap_or_else(|_| "{\"error\":\"internal serialization error\"}".to_string())
}

fn json_res<T: Serialize>(res: Result<T, String>) -> String {
    res.map_or_else(|msg| json_err(&msg), |v| json_ok(&v))
}

/// Dispatch an in-process `/api/*` JSON request matching `window.TigerBridge.request`.
pub(crate) fn dispatch_bridge_request(
    host: &AsyncEngineHost,
    method: &str,
    path: &str,
    body_json: &str,
) -> String {
    let clean_method = method.trim().to_ascii_uppercase();
    let clean_path = path.trim().split('?').next().unwrap_or("");
    let body = body_json.trim();

    match (clean_method.as_str(), clean_path) {
        ("GET", "/api/status") => json_ok(&host.runtime_status()),
        ("GET", "/api/stats") => json_ok(&host.engine().stats()),
        ("GET", "/api/config") => json_ok(&host.default_config()),
        ("POST", "/api/config") => serde_json::from_str::<DecodeConfig>(body)
            .map_or_else(|e| json_err(&format!("Invalid DecodeConfig JSON: {e}")), |cfg| json_res(host.update_default_config(cfg))),
        ("POST", "/api/config/reset") => json_res(host.update_default_config(DecodeConfig::default())),
        ("POST", "/api/reload") => json_res(host.reload_engine().map(|_| host.runtime_status())),
        ("GET", "/api/user_store") => json_ok(&host.engine().user_store_summary()),
        ("POST", "/api/phrases/upsert") => serde_json::from_str::<UpsertPhraseRequest>(body)
            .map_or_else(|e| json_err(&format!("Invalid UpsertPhraseRequest JSON: {e}")), |r| json_res(host.engine().upsert_custom_phrase(r))),
        ("POST", "/api/phrases/delete") => serde_json::from_str::<DeletePhraseRequest>(body)
            .map_or_else(|e| json_err(&format!("Invalid DeletePhraseRequest JSON: {e}")), |r| json_res(host.engine().delete_custom_phrase(r.id))),
        ("POST", "/api/habits/clear") => {
            let parsed = if body.is_empty() { Ok(ClearHabitsRequest::default()) } else { serde_json::from_str::<ClearHabitsRequest>(body) };
            parsed.map_or_else(
                |e| json_err(&format!("Invalid ClearHabitsRequest JSON: {e}")),
                |r| json_res(host.engine().clear_user_habits(r.clear_phrases, r.clear_notebook)),
            )
        }
        ("POST", "/api/habits/forget") => match serde_json::from_str::<ForgetHabitRequest>(body) {
            Ok(req) if !req.query.trim().is_empty() => json_res(
                host.engine().forget_user_habit(req.query.trim()).map(|deleted| ForgetHabitResponse {
                    deleted,
                    summary: host.engine().user_store_summary(),
                }),
            ),
            Ok(_) => json_err("query must not be empty"),
            Err(e) => json_err(&format!("Invalid ForgetHabitRequest JSON: {e}")),
        },
        ("GET", "/api/packs") => json_ok(&host.engine().list_packs()),
        ("POST", "/api/packs/toggle") => match serde_json::from_str::<TogglePackRequest>(body) {
            Ok(req) => {
                let id = req.id.trim().to_string();
                if id.is_empty() || !host.engine().list_packs().iter().any(|p| p.id == id) {
                    return json_err(&format!("Unknown pack id: {id}"));
                }
                let mut cfg = host.default_config();
                if req.enabled {
                    if !cfg.enabled_packs.contains(&id) {
                        cfg.enabled_packs.push(id);
                    }
                } else {
                    cfg.enabled_packs.retain(|p| p != &id);
                }
                json_res(host.update_default_config(cfg).map(|saved| TogglePackResponse {
                    packs: host.engine().list_packs(),
                    enabled_packs: saved.enabled_packs,
                }))
            }
            Err(e) => json_err(&format!("Invalid TogglePackRequest JSON: {e}")),
        },
        ("GET", "/api/sync/export") => json_ok(&host.engine().export_sync_snapshot()),
        ("POST", "/api/sync/import") => serde_json::from_str::<UserSyncSnapshot>(body)
            .map_or_else(|e| json_err(&format!("Invalid UserSyncSnapshot JSON: {e}")), |s| json_res(host.engine().import_sync_snapshot(&s))),
        _ => json_err(&format!("Unsupported bridge route: {clean_method} {clean_path}")),
    }
}

fn catch_ffi<T>(default: T, f: impl FnOnce() -> T) -> T {
    panic::catch_unwind(AssertUnwindSafe(f)).unwrap_or(default)
}

unsafe fn c_str_to_str<'a>(ptr: *const c_char) -> Option<&'a str> {
    (!ptr.is_null()).then(|| CStr::from_ptr(ptr).to_str().ok()).flatten()
}

fn to_c_string_ptr<T: Serialize>(value: &T) -> *mut c_char {
    serde_json::to_string(value)
        .ok()
        .and_then(|json| CString::new(json).ok())
        .map_or(ptr::null_mut(), CString::into_raw)
}

unsafe fn process_key_impl(
    engine: *mut TigerEngineHandle,
    session_id: u64,
    action_json: *const c_char,
    secure_input: bool,
    fast: bool,
) -> *mut c_char {
    catch_ffi(None, || {
        let handle = engine.as_ref()?;
        let action: KeyAction = serde_json::from_str(c_str_to_str(action_json)?).ok()?;
        let snap = if fast {
            handle.host.process_key_fast(session_id, action, secure_input)?
        } else {
            handle.host.process_key(session_id, action, secure_input)?
        };
        Some(to_c_string_ptr(&snap))
    })
    .unwrap_or(ptr::null_mut())
}

/// # Safety
/// `data_dir` and `user_dir`, if non-NULL, must point to valid NUL-terminated UTF-8 C strings.
#[no_mangle]
pub unsafe extern "C" fn tiger_engine_new_with_user_dir(
    data_dir: *const c_char,
    user_dir: *const c_char,
) -> *mut TigerEngineHandle {
    catch_ffi(None, || {
        let dir_str = c_str_to_str(data_dir).filter(|s| !s.is_empty())?;
        let user_opt = if user_dir.is_null() {
            None
        } else {
            c_str_to_str(user_dir).map(|u| (!u.is_empty()).then(|| PathBuf::from(u)))?
        };
        AsyncEngineHost::from_dirs(PathBuf::from(dir_str), user_opt)
            .ok()
            .map(|host| Box::into_raw(Box::new(TigerEngineHandle { host })))
    })
    .unwrap_or(ptr::null_mut())
}

/// # Safety
/// `engine` must be NULL or a live pointer from `tiger_engine_new_with_user_dir`.
#[no_mangle]
pub unsafe extern "C" fn tiger_engine_free(engine: *mut TigerEngineHandle) {
    catch_ffi((), || {
        if !engine.is_null() {
            drop(Box::from_raw(engine));
        }
    });
}

/// # Safety
/// `engine` must be NULL or a valid `TigerEngineHandle` pointer.
#[no_mangle]
pub unsafe extern "C" fn tiger_session_create(engine: *mut TigerEngineHandle) -> u64 {
    catch_ffi(0, || engine.as_ref().map_or(0, |h| h.host.create_session_default()))
}

/// # Safety
/// `engine` must be NULL or a valid `TigerEngineHandle` pointer.
#[no_mangle]
pub unsafe extern "C" fn tiger_session_destroy(engine: *mut TigerEngineHandle, session_id: u64) -> bool {
    catch_ffi(false, || engine.as_ref().is_some_and(|h| h.host.destroy_session(session_id)))
}

/// # Safety
/// `engine` and `action_json` must be NULL or valid pointers.
#[no_mangle]
pub unsafe extern "C" fn tiger_process_key_json(
    engine: *mut TigerEngineHandle,
    session_id: u64,
    action_json: *const c_char,
    secure_input: bool,
) -> *mut c_char {
    process_key_impl(engine, session_id, action_json, secure_input, false)
}

/// # Safety
/// `engine` and `action_json` must be NULL or valid pointers.
#[no_mangle]
pub unsafe extern "C" fn tiger_process_key_fast_json(
    engine: *mut TigerEngineHandle,
    session_id: u64,
    action_json: *const c_char,
    secure_input: bool,
) -> *mut c_char {
    process_key_impl(engine, session_id, action_json, secure_input, true)
}

/// # Safety
/// `engine` must be NULL or a valid `TigerEngineHandle` pointer.
#[no_mangle]
pub unsafe extern "C" fn tiger_poll_refined_json(
    engine: *mut TigerEngineHandle,
    session_id: u64,
    after_revision: u64,
) -> *mut c_char {
    catch_ffi(None, || {
        let snapshot = engine.as_ref()?.host.poll_refined(session_id, after_revision);
        Some(to_c_string_ptr(&PollRefinedResponse { ready: snapshot.is_some(), snapshot }))
    })
    .unwrap_or(ptr::null_mut())
}

/// # Safety
/// `engine` and `surrounding_left` must be NULL or valid pointers.
#[no_mangle]
pub unsafe extern "C" fn tiger_sync_context(
    engine: *mut TigerEngineHandle,
    session_id: u64,
    surrounding_left: *const c_char,
) -> bool {
    catch_ffi(false, || {
        let (Some(h), Some(left)) = (engine.as_ref(), c_str_to_str(surrounding_left)) else { return false };
        h.host.sync_context(session_id, left)
    })
}

/// # Safety
/// `engine` must be NULL or a valid `TigerEngineHandle` pointer.
#[no_mangle]
pub unsafe extern "C" fn tiger_get_stats_json(engine: *mut TigerEngineHandle) -> *mut c_char {
    catch_ffi(ptr::null_mut(), || {
        engine.as_ref().map_or(ptr::null_mut(), |h| to_c_string_ptr(&h.host.engine().stats()))
    })
}

/// # Safety
/// `engine`, `method`, `path`, and `body_json` must be NULL or valid pointers.
#[no_mangle]
pub unsafe extern "C" fn tiger_bridge_request_json(
    engine: *mut TigerEngineHandle,
    method: *const c_char,
    path: *const c_char,
    body_json: *const c_char,
) -> *mut c_char {
    catch_ffi(None, || {
        let handle = engine.as_ref()?;
        let (m, p) = (c_str_to_str(method)?, c_str_to_str(path)?);
        let resp = if body_json.is_null() {
            dispatch_bridge_request(&handle.host, m, p, "")
        } else if let Some(b) = c_str_to_str(body_json) {
            dispatch_bridge_request(&handle.host, m, p, b)
        } else {
            json_err("invalid UTF-8 body")
        };
        CString::new(resp).ok().map(CString::into_raw)
    })
    .unwrap_or(ptr::null_mut())
}

/// # Safety
/// `ptr` must be NULL or a pointer previously returned by a `tiger_*` function.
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
    use std::{fs, thread};
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
    use tiger_types::{
        EngineStats, InputMode, PackInfo, RuntimeStatus, SessionSnapshot, UserStoreSummary,
        UserSyncImportReport, UserSyncSnapshot,
    };

    fn real_data_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().and_then(|p| p.parent()).unwrap().join("data")
    }

    unsafe fn take_json(ptr: *mut c_char) -> String {
        assert!(!ptr.is_null());
        let s = CStr::from_ptr(ptr).to_str().unwrap().to_owned();
        tiger_string_free(ptr);
        s
    }

    unsafe fn bridge_call(engine: *mut TigerEngineHandle, method: &str, path: &str, body: &str) -> String {
        let (m, p, b) = (CString::new(method).unwrap(), CString::new(path).unwrap(), CString::new(body).unwrap());
        take_json(tiger_bridge_request_json(engine, m.as_ptr(), p.as_ptr(), if body.is_empty() { ptr::null() } else { b.as_ptr() }))
    }

    #[test]
    fn test_null_and_invalid_inputs_are_safe() {
        unsafe {
            assert!(tiger_engine_new_with_user_dir(ptr::null(), ptr::null()).is_null());
            let bad = CString::new("/nonexistent/tiger_ffi_test_dir_12345").unwrap();
            assert!(tiger_engine_new_with_user_dir(bad.as_ptr(), ptr::null()).is_null());
            let invalid_utf8: [c_char; 3] = [0xFFu8 as c_char, 0xFEu8 as c_char, 0];
            assert!(tiger_engine_new_with_user_dir(invalid_utf8.as_ptr(), ptr::null()).is_null());

            tiger_engine_free(ptr::null_mut());
            tiger_string_free(ptr::null_mut());
            assert_eq!(tiger_session_create(ptr::null_mut()), 0);
            assert!(!tiger_session_destroy(ptr::null_mut(), 1));
            assert!(tiger_process_key_json(ptr::null_mut(), 1, ptr::null(), false).is_null());
            assert!(tiger_process_key_fast_json(ptr::null_mut(), 1, ptr::null(), false).is_null());
            assert!(tiger_poll_refined_json(ptr::null_mut(), 1, 0).is_null());
            assert!(!tiger_sync_context(ptr::null_mut(), 1, ptr::null()));
            assert!(tiger_get_stats_json(ptr::null_mut()).is_null());
            assert!(tiger_bridge_request_json(ptr::null_mut(), ptr::null(), ptr::null(), ptr::null()).is_null());
        }
    }

    #[test]
    fn test_bridge_request_json_full_management_packs_phrases_habits_and_sync() {
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
        let root = std::env::temp_dir().join(format!("tiger-ffi-bridge-{}-{nonce}", std::process::id()));
        let (data_dir, user_dir, dev_dir) = (root.join("data"), root.join("user"), root.join("data/packs/developer"));
        fs::create_dir_all(&dev_dir).unwrap();
        fs::create_dir_all(&user_dir).unwrap();
        fs::write(data_dir.join("tigress.dict.yaml"), "...\n我\t2302420\tt\ttu\n虎\t150000\tzh\n").unwrap();
        fs::write(data_dir.join("en_lexicon.tsv"), "rust\tRust\t-7.6\t1\n").unwrap();
        fs::write(data_dir.join("zh_lm.tsv"), "U\t我\t-4.7\nU\t虎\t-6.5\n").unwrap();
        fs::write(dev_dir.join("manifest.json"), r#"{"id":"developer","name":"Developer","version":"1.0.0","en_lexicon":"en.tsv"}"#).unwrap();
        fs::write(dev_dir.join("en.tsv"), "kubectl\tkubectl\t-7.5\t1\n").unwrap();

        let (data_c, user_c) = (CString::new(data_dir.to_str().unwrap()).unwrap(), CString::new(user_dir.to_str().unwrap()).unwrap());
        unsafe {
            let engine = tiger_engine_new_with_user_dir(data_c.as_ptr(), user_c.as_ptr());
            assert!(!engine.is_null());

            let status: RuntimeStatus = serde_json::from_str(&bridge_call(engine, "GET", "/api/status", "")).unwrap();
            let stats: EngineStats = serde_json::from_str(&bridge_call(engine, "GET", "/api/stats", "")).unwrap();
            assert!(status.stats.tiger_char_count >= 2 && stats.tiger_char_count == status.stats.tiger_char_count);

            let mut cfg: DecodeConfig = serde_json::from_str(&bridge_call(engine, "GET", "/api/config", "")).unwrap();
            cfg.enable_1jian_stem2 = true;
            cfg.page_size = 7;
            let saved: DecodeConfig = serde_json::from_str(&bridge_call(engine, "POST", "/api/config", &serde_json::to_string(&cfg).unwrap())).unwrap();
            assert!(saved.enable_1jian_stem2 && saved.page_size == 7);
            let reloaded: RuntimeStatus = serde_json::from_str(&bridge_call(engine, "POST", "/api/reload", "")).unwrap();
            assert_eq!(reloaded.default_config.page_size, 7);
            let reset_cfg: DecodeConfig = serde_json::from_str(&bridge_call(engine, "POST", "/api/config/reset", "")).unwrap();
            assert_eq!(reset_cfg.page_size, DecodeConfig::default().page_size);

            let packs: Vec<PackInfo> = serde_json::from_str(&bridge_call(engine, "GET", "/api/packs", "")).unwrap();
            assert!(packs.len() == 1 && !packs[0].enabled);
            assert!(bridge_call(engine, "POST", "/api/packs/toggle", r#"{"id":"nonexistent","enabled":true}"#).contains("\"error\""));
            assert!(bridge_call(engine, "POST", "/api/packs/toggle", r#"{"id":"  ","enabled":true}"#).contains("\"error\""));

            let en_val: serde_json::Value = serde_json::from_str(&bridge_call(engine, "POST", "/api/packs/toggle", r#"{"id":"developer","enabled":true}"#)).unwrap();
            assert_eq!(en_val["enabled_packs"], serde_json::json!(["developer"]));
            assert_eq!(en_val["packs"][0]["enabled"], serde_json::json!(true));
            assert_eq!(tiger_core::load_persisted_config(&user_dir).enabled_packs, vec!["developer".to_string()]);

            let dis_val: serde_json::Value = serde_json::from_str(&bridge_call(engine, "POST", "/api/packs/toggle", r#"{"id":"developer","enabled":false}"#)).unwrap();
            assert_eq!(dis_val["enabled_packs"], serde_json::json!([]));
            assert_eq!(dis_val["packs"][0]["enabled"], serde_json::json!(false));

            let s0: UserStoreSummary = serde_json::from_str(&bridge_call(engine, "GET", "/api/user_store", "")).unwrap();
            let s1: UserStoreSummary = serde_json::from_str(&bridge_call(engine, "POST", "/api/phrases/upsert", r#"{"code":"/hi","content":"你好","comment":"greet"}"#)).unwrap();
            assert_eq!(s1.custom_phrase_count, s0.custom_phrase_count + 1);
            let pid = s1.custom_phrases.iter().find(|p| p.code == "/hi").unwrap().id;
            let s2: UserStoreSummary = serde_json::from_str(&bridge_call(engine, "POST", "/api/phrases/delete", &format!(r#"{{"id":{pid}}}"#))).unwrap();
            assert_eq!(s2.custom_phrase_count, s0.custom_phrase_count);

            let mut snap: UserSyncSnapshot = serde_json::from_str(&bridge_call(engine, "GET", "/api/sync/export", "")).unwrap();
            snap.habits.push(tiger_types::UserSyncHabit {
                raw_code: "zh".into(), context_prev: String::new(), surface: "虎".into(),
                pos_hits: 2, locked_hits: 1, neg_hits: 0, updated_at: 2000, effective_weight: None,
            });
            let report: UserSyncImportReport = serde_json::from_str(&bridge_call(engine, "POST", "/api/sync/import", &serde_json::to_string(&snap).unwrap())).unwrap();
            assert_eq!(report.habits_merged, 1);

            assert!(bridge_call(engine, "POST", "/api/habits/forget", r#"{"query":"   "}"#).contains("\"error\""));
            let forgot: serde_json::Value = serde_json::from_str(&bridge_call(engine, "POST", "/api/habits/forget", r#"{"query":"虎"}"#)).unwrap();
            assert!(forgot["deleted"].as_u64().unwrap() >= 1 && forgot["summary"]["habit_count"] == serde_json::json!(0));

            let cleared: UserStoreSummary = serde_json::from_str(&bridge_call(engine, "POST", "/api/habits/clear", "")).unwrap();
            assert_eq!(cleared.habit_count, 0);
            assert!(bridge_call(engine, "GET", "/api/unknown", "").contains("\"error\""));
            let m_post = CString::new("POST").unwrap();
            let p_cfg = CString::new("/api/config").unwrap();
            let bad_utf8: [c_char; 3] = [0xFFu8 as c_char, 0xFEu8 as c_char, 0];
            let utf8_err = take_json(tiger_bridge_request_json(engine, m_post.as_ptr(), p_cfg.as_ptr(), bad_utf8.as_ptr()));
            assert_eq!(utf8_err, r#"{"error":"invalid UTF-8 body"}"#);
            tiger_engine_free(engine);
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_full_ffi_lifecycle_against_real_data() {
        let data_dir = real_data_dir();
        assert!(data_dir.is_dir());
        let user_dir = std::env::temp_dir().join(format!("tiger-ffi-real-user-{}", std::process::id()));
        let _ = fs::remove_dir_all(&user_dir);
        fs::create_dir_all(&user_dir).unwrap();
        let (data_c, user_c) = (CString::new(data_dir.to_str().unwrap()).unwrap(), CString::new(user_dir.to_str().unwrap()).unwrap());

        unsafe {
            let engine = tiger_engine_new_with_user_dir(data_c.as_ptr(), user_c.as_ptr());
            assert!(!engine.is_null());
            let stats: EngineStats = serde_json::from_str(&take_json(tiger_get_stats_json(engine))).unwrap();
            assert!(stats.tiger_char_count > 50_000 && stats.en_word_count > 0);

            let (sid1, sid2) = (tiger_session_create(engine), tiger_session_create(engine));
            assert!(sid1 != 0 && sid2 != 0 && sid1 != sid2);

            let mut last_snap: Option<SessionSnapshot> = None;
            for ch in ['w', 'f', 'j', 'g'] {
                let act = CString::new(serde_json::to_string(&KeyAction::Char { ch }).unwrap()).unwrap();
                last_snap = Some(serde_json::from_str(&take_json(tiger_process_key_json(engine, sid1, act.as_ptr(), false))).unwrap());
            }
            let typed = last_snap.unwrap();
            assert_eq!((typed.candidates[0].text.as_str(), typed.active_key_count), ("写个", 4));

            let bad_json = CString::new("{not valid json").unwrap();
            assert!(tiger_process_key_json(engine, sid1, bad_json.as_ptr(), false).is_null());
            let space_c = CString::new(serde_json::to_string(&KeyAction::Space).unwrap()).unwrap();
            assert!(tiger_process_key_json(engine, 999_999, space_c.as_ptr(), false).is_null());

            let secret_c = CString::new(serde_json::to_string(&KeyAction::Char { ch: 'x' }).unwrap()).unwrap();
            let secure: SessionSnapshot = serde_json::from_str(&take_json(tiger_process_key_json(engine, sid1, secret_c.as_ptr(), true))).unwrap();
            assert!(secure.mode == InputMode::Idle && secure.active_key_count == 0 && secure.candidates.is_empty() && secure.committed.is_none());

            let commit: SessionSnapshot = serde_json::from_str(&take_json(tiger_process_key_json(engine, sid1, space_c.as_ptr(), false))).unwrap();
            assert_eq!((commit.committed.as_deref(), commit.mode), (Some("写个"), InputMode::Idle));

            let ctx = CString::new("前面已经输入的中文内容").unwrap();
            assert!(tiger_sync_context(engine, sid1, ctx.as_ptr()));
            assert!(!tiger_sync_context(engine, 999_999, ctx.as_ptr()) && !tiger_sync_context(engine, sid1, ptr::null()));

            assert!(tiger_session_destroy(engine, sid1) && !tiger_session_destroy(engine, sid1) && tiger_session_destroy(engine, sid2));
            tiger_engine_free(engine);
        }
        let _ = fs::remove_dir_all(&user_dir);
    }

    fn build_synthetic_tgrnn01_bytes(extra_chars: &[char], lm_bias_overrides: &[(usize, f32)]) -> Vec<u8> {
        const SPECIALS: [&str; 6] = ["<pad>", "<unk>", "<bos>", "<eos>", "<en>", "<num>"];
        let (d_model, kv_dim, d_ff, vocab_size) = (16usize, 8usize, 24usize, SPECIALS.len() + extra_chars.len());
        let align4 = |b: &mut Vec<u8>| while !b.len().is_multiple_of(4) { b.push(0); };
        let push_f32 = |b: &mut Vec<u8>, vs: &[f32]| { align4(b); for &v in vs { b.extend_from_slice(&v.to_le_bytes()); } };
        let push_q = |b: &mut Vec<u8>, r: usize, c: usize| { push_f32(b, &vec![0.0; r]); b.extend(std::iter::repeat_n(0u8, r * c)); };

        let mut buf = vec![0u8; 256];
        let vocab_offset = buf.len() as u64;
        for &tok in &SPECIALS { buf.extend_from_slice(&(tok.len() as u16).to_le_bytes()); buf.extend_from_slice(tok.as_bytes()); }
        for &ch in extra_chars {
            let mut tmp = [0u8; 4];
            let s = ch.encode_utf8(&mut tmp).as_bytes();
            buf.extend_from_slice(&(s.len() as u16).to_le_bytes());
            buf.extend_from_slice(s);
        }
        let vocab_bytes = (buf.len() as u64) - vocab_offset;
        align4(&mut buf);
        let weights_offset = buf.len() as u64;
        push_q(&mut buf, vocab_size, d_model);
        push_f32(&mut buf, &vec![1.0; d_model]);
        for &(r, c) in &[(d_model, d_model), (kv_dim, d_model), (kv_dim, d_model), (d_model, d_model)] { push_q(&mut buf, r, c); }
        push_f32(&mut buf, &vec![1.0; d_model]);
        for &(r, c) in &[(d_ff, d_model), (d_ff, d_model), (d_model, d_ff)] { push_q(&mut buf, r, c); }
        push_f32(&mut buf, &vec![1.0; d_model]);
        push_q(&mut buf, vocab_size, d_model);
        let mut lm_bias = vec![-2.0f32; vocab_size];
        for &(id, val) in lm_bias_overrides { if id < vocab_size { lm_bias[id] = val; } }
        push_f32(&mut buf, &lm_bias);
        push_f32(&mut buf, &vec![0.0; d_model]);
        push_f32(&mut buf, &[0.25]);

        let (weights_bytes, total) = ((buf.len() as u64) - weights_offset, buf.len() as u64);
        buf[0..8].copy_from_slice(b"TGRNN01\0");
        for (o, v) in [(8, 1u32), (12, 256), (24, vocab_size as u32), (28, 16), (32, 1), (36, 4), (40, 2), (44, 24), (48, 32), (60, 8)] {
            buf[o..o + 4].copy_from_slice(&v.to_le_bytes());
        }
        buf[16..24].copy_from_slice(&total.to_le_bytes());
        for (o, v) in [(52, 10_000.0f32), (56, 1e-5), (64, 1.0), (68, 0.0), (72, 20.0), (76, 0.25), (80, 0.10), (84, 2.0)] {
            buf[o..o + 4].copy_from_slice(&v.to_le_bytes());
        }
        for (o, v) in [(88, vocab_offset), (96, vocab_bytes), (104, weights_offset), (112, weights_bytes)] {
            buf[o..o + 8].copy_from_slice(&v.to_le_bytes());
        }
        buf
    }

    #[test]
    fn test_ffi_two_phase_fast_poll_refined_space_commit_and_clean_free() {
        #[derive(serde::Deserialize)]
        struct PollResp { ready: bool, snapshot: Option<SessionSnapshot> }

        let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
        let temp_dir = std::env::temp_dir().join(format!("tiger_ffi_async_{}_{nonce}", std::process::id()));
        fs::create_dir_all(&temp_dir).unwrap();
        fs::write(temp_dir.join("tigress.dict.yaml"), "...\n人\t2289348\tjr\n仅\t92355\tjr\n写\t109315\twf\n").unwrap();
        fs::write(temp_dir.join("en_lexicon.tsv"), "rust\trust\t-7.6\t1\n").unwrap();
        fs::write(temp_dir.join("zh_lm.tsv"), "U\t人\t-4.7\nU\t仅\t-6.0\nU\t写\t-7.3\nB\t写人\t-2.0\nB\t写仅\t-2.4\n").unwrap();
        fs::write(temp_dir.join("tiger-micro-4l.tgrnn"), build_synthetic_tgrnn01_bytes(&['写', '人', '仅'], &[(6, 0.0), (7, 0.0), (8, 8.0)])).unwrap();

        let dir_c = CString::new(temp_dir.to_str().unwrap()).unwrap();
        unsafe {
            let engine = tiger_engine_new_with_user_dir(dir_c.as_ptr(), ptr::null());
            assert!(!engine.is_null());
            assert!(serde_json::from_str::<EngineStats>(&take_json(tiger_get_stats_json(engine))).unwrap().has_neural);

            let cfg = DecodeConfig { enable_user_learning: false, ..DecodeConfig::default() };
            let _ = bridge_call(engine, "POST", "/api/config", &serde_json::to_string(&cfg).unwrap());
            let sid = tiger_session_create(engine);
            assert_ne!(sid, 0);

            let mut last_snap: Option<SessionSnapshot> = None;
            for ch in ['w', 'f', 'j', 'r'] {
                let act_c = CString::new(serde_json::to_string(&KeyAction::Char { ch }).unwrap()).unwrap();
                let snap: SessionSnapshot = serde_json::from_str(&take_json(tiger_process_key_fast_json(engine, sid, act_c.as_ptr(), false))).unwrap();
                assert!(snap.neural_pending);
                last_snap = Some(snap);
            }
            let fast = last_snap.unwrap();
            assert_eq!(fast.candidates[0].text, "写人");

            let deadline = Instant::now() + Duration::from_secs(3);
            let refined = loop {
                let parsed: PollResp = serde_json::from_str(&take_json(tiger_poll_refined_json(engine, sid, fast.revision))).unwrap();
                if parsed.ready { break parsed.snapshot.unwrap(); }
                assert!(parsed.snapshot.is_none() && Instant::now() < deadline);
                thread::sleep(Duration::from_millis(1));
            };
            assert_eq!((refined.revision, refined.neural_pending, refined.candidates[0].text.as_str()), (fast.revision, false, "写仅"));

            let poll_again: PollResp = serde_json::from_str(&take_json(tiger_poll_refined_json(engine, sid, 0))).unwrap();
            assert!(!poll_again.ready && poll_again.snapshot.is_none());

            let esc_c = CString::new(serde_json::to_string(&KeyAction::Escape).unwrap()).unwrap();
            let _ = take_json(tiger_process_key_fast_json(engine, sid, esc_c.as_ptr(), false));
            for ch in ['j', 'r'] {
                let act_c = CString::new(serde_json::to_string(&KeyAction::Char { ch }).unwrap()).unwrap();
                let _ = take_json(tiger_process_key_fast_json(engine, sid, act_c.as_ptr(), false));
            }
            let space_c = CString::new(serde_json::to_string(&KeyAction::Space).unwrap()).unwrap();
            let commit: SessionSnapshot = serde_json::from_str(&take_json(tiger_process_key_fast_json(engine, sid, space_c.as_ptr(), false))).unwrap();
            assert!(!commit.neural_pending && commit.committed.as_deref() == Some("仅"));

            let j_c = CString::new(serde_json::to_string(&KeyAction::Char { ch: 'j' }).unwrap()).unwrap();
            let _ = take_json(tiger_process_key_fast_json(engine, sid, j_c.as_ptr(), false));
            tiger_engine_free(engine);
        }
        let _ = fs::remove_dir_all(&temp_dir);
    }
}
