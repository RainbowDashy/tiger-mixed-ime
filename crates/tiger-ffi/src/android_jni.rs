//! Android JNI bindings (`com.tigerime.android.bridge.TigerNative`) backed by `AsyncEngineHost`.
//!
//! All JNI entry points catch Rust panics, validate handles/strings, and marshal UTF-8 JSON
//! cleanly without leaking local/global references or leaving pending JVM exceptions.

use std::panic::{self, AssertUnwindSafe};
use std::path::PathBuf;
use std::ptr;
use std::sync::Arc;

use jni::objects::{JClass, JObject, JString, JValue};
use jni::sys::{jboolean, jint, jlong, jstring, JNI_FALSE, JNI_TRUE};
use jni::JNIEnv;
use tiger_types::{DecodeConfig, KeyAction};

use crate::{dispatch_bridge_request, PollRefinedJson, TigerEngineHandle};

#[inline]
fn catch_jni<T>(default: T, f: impl FnOnce() -> T) -> T {
    panic::catch_unwind(AssertUnwindSafe(f)).unwrap_or(default)
}

#[inline]
unsafe fn handle_ref<'a>(handle: jlong) -> Option<&'a TigerEngineHandle> {
    if handle == 0 {
        None
    } else {
        (handle as *mut TigerEngineHandle).as_ref()
    }
}

#[inline]
fn get_jstring(env: &mut JNIEnv<'_>, s: &JString<'_>) -> Option<String> {
    if s.is_null() {
        return None;
    }
    match env.get_string(s) {
        Ok(js) => Some(js.into()),
        Err(_) => {
            let _ = env.exception_clear();
            None
        }
    }
}

#[inline]
fn make_jstring(env: &mut JNIEnv<'_>, s: &str) -> jstring {
    match env.new_string(s) {
        Ok(js) => js.into_raw(),
        Err(_) => {
            let _ = env.exception_clear();
            ptr::null_mut()
        }
    }
}

#[inline]
fn to_json_jstring<T: serde::Serialize>(env: &mut JNIEnv<'_>, value: &T) -> jstring {
    match serde_json::to_string(value) {
        Ok(json) => make_jstring(env, &json),
        Err(_) => ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_tigerime_android_bridge_TigerNative_nativeInit(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    data_dir: JString<'_>,
    user_dir: JString<'_>,
) -> jlong {
    catch_jni(0, || {
        let Some(data_str) = get_jstring(&mut env, &data_dir) else {
            return 0;
        };
        if data_str.trim().is_empty() {
            return 0;
        }
        let user_opt = get_jstring(&mut env, &user_dir).and_then(|u| {
            if u.trim().is_empty() {
                None
            } else {
                Some(PathBuf::from(u))
            }
        });
        match tiger_core::AsyncEngineHost::from_dirs(PathBuf::from(data_str), user_opt) {
            Ok(host) => Box::into_raw(Box::new(TigerEngineHandle { host })) as jlong,
            Err(_) => 0,
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_tigerime_android_bridge_TigerNative_nativeFree(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
) {
    catch_jni((), || {
        if handle != 0 {
            let ptr = handle as *mut TigerEngineHandle;
            (*ptr).host.set_refined_callback(None);
            drop(Box::from_raw(ptr));
        }
    });
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_tigerime_android_bridge_TigerNative_nativeSetRefinedListener(
    env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    listener: JObject<'_>,
) {
    catch_jni((), || {
        let Some(engine) = handle_ref(handle) else {
            return;
        };
        if listener.is_null() {
            engine.host.set_refined_callback(None);
            return;
        }
        let Ok(jvm) = env.get_java_vm() else {
            let _ = env.exception_clear();
            return;
        };
        let Ok(global_listener) = env.new_global_ref(&listener) else {
            let _ = env.exception_clear();
            return;
        };

        engine
            .host
            .set_refined_callback(Some(Arc::new(move |session_id, revision| {
                // Scoped `attach_current_thread` automatically calls `DetachCurrentThread` on drop,
                // preventing Android ART aborts when `tiger-neural-worker` exits on teardown.
                if let Ok(mut guard) = jvm.attach_current_thread() {
                    let args = [
                        JValue::Long(session_id as jlong),
                        JValue::Long(revision as jlong),
                    ];
                    if guard
                        .call_method(&global_listener, "onRefinedReady", "(JJ)V", &args)
                        .is_err()
                    {
                        let _ = guard.exception_clear();
                    }
                }
            })));
    });
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_tigerime_android_bridge_TigerNative_nativeCreateSession(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    app_id: JString<'_>,
) -> jlong {
    catch_jni(0, || {
        let Some(engine) = handle_ref(handle) else {
            return 0;
        };
        let app_opt = get_jstring(&mut env, &app_id).and_then(|s| {
            if s.trim().is_empty() {
                None
            } else {
                Some(s)
            }
        });
        engine.host.create_session_default(app_opt) as jlong
    })
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_tigerime_android_bridge_TigerNative_nativeDestroySession(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    session_id: jlong,
) -> jboolean {
    catch_jni(JNI_FALSE, || {
        let Some(engine) = handle_ref(handle) else {
            return JNI_FALSE;
        };
        if session_id <= 0 {
            return JNI_FALSE;
        }
        if engine.host.destroy_session(session_id as u64) {
            JNI_TRUE
        } else {
            JNI_FALSE
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_tigerime_android_bridge_TigerNative_nativeProcessKeyJson(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    session_id: jlong,
    action_json: JString<'_>,
    secure_input: jboolean,
) -> jstring {
    catch_jni(ptr::null_mut(), || {
        let Some(engine) = handle_ref(handle) else {
            return ptr::null_mut();
        };
        if session_id <= 0 {
            return ptr::null_mut();
        }
        let Some(json_str) = get_jstring(&mut env, &action_json) else {
            return ptr::null_mut();
        };
        let Ok(action) = serde_json::from_str::<KeyAction>(&json_str) else {
            return ptr::null_mut();
        };
        match engine
            .host
            .process_key(session_id as u64, action, secure_input != JNI_FALSE)
        {
            Some(snapshot) => to_json_jstring(&mut env, &snapshot),
            None => ptr::null_mut(),
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_tigerime_android_bridge_TigerNative_nativeProcessKeyFastJson(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    session_id: jlong,
    action_json: JString<'_>,
    secure_input: jboolean,
) -> jstring {
    catch_jni(ptr::null_mut(), || {
        let Some(engine) = handle_ref(handle) else {
            return ptr::null_mut();
        };
        if session_id <= 0 {
            return ptr::null_mut();
        }
        let Some(json_str) = get_jstring(&mut env, &action_json) else {
            return ptr::null_mut();
        };
        let Ok(action) = serde_json::from_str::<KeyAction>(&json_str) else {
            return ptr::null_mut();
        };
        match engine
            .host
            .process_key_fast(session_id as u64, action, secure_input != JNI_FALSE)
        {
            Some(snapshot) => to_json_jstring(&mut env, &snapshot),
            None => ptr::null_mut(),
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_tigerime_android_bridge_TigerNative_nativePollRefinedJson(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    session_id: jlong,
    after_revision: jlong,
) -> jstring {
    catch_jni(ptr::null_mut(), || {
        let Some(engine) = handle_ref(handle) else {
            return ptr::null_mut();
        };
        if session_id <= 0 {
            return ptr::null_mut();
        }
        let rev = after_revision.max(0) as u64;
        let snapshot = engine.host.poll_refined(session_id as u64, rev);
        to_json_jstring(
            &mut env,
            &PollRefinedJson {
                ready: snapshot.is_some(),
                snapshot,
            },
        )
    })
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_tigerime_android_bridge_TigerNative_nativeSyncContext(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    session_id: jlong,
    surrounding_left: JString<'_>,
) -> jboolean {
    catch_jni(JNI_FALSE, || {
        let Some(engine) = handle_ref(handle) else {
            return JNI_FALSE;
        };
        if session_id <= 0 {
            return JNI_FALSE;
        }
        let Some(left) = get_jstring(&mut env, &surrounding_left) else {
            return JNI_FALSE;
        };
        if engine.host.sync_context(session_id as u64, &left) {
            JNI_TRUE
        } else {
            JNI_FALSE
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_tigerime_android_bridge_TigerNative_nativeIngestLiveContext(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    text: JString<'_>,
) -> jint {
    catch_jni(0, || {
        let Some(engine) = handle_ref(handle) else {
            return 0;
        };
        let Some(text_str) = get_jstring(&mut env, &text) else {
            return 0;
        };
        engine.host.ingest_live_context_text(&text_str) as jint
    })
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_tigerime_android_bridge_TigerNative_nativeClearLiveContext(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
) {
    catch_jni((), || {
        if let Some(engine) = handle_ref(handle) {
            engine.host.clear_live_context();
        }
    });
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_tigerime_android_bridge_TigerNative_nativeGetSessionConfigJson(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    session_id: jlong,
) -> jstring {
    catch_jni(ptr::null_mut(), || {
        let Some(engine) = handle_ref(handle) else {
            return ptr::null_mut();
        };
        if session_id <= 0 {
            return ptr::null_mut();
        }
        match engine.host.get_config(session_id as u64) {
            Some(cfg) => to_json_jstring(&mut env, &cfg),
            None => ptr::null_mut(),
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_tigerime_android_bridge_TigerNative_nativeSetSessionConfigJson(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    session_id: jlong,
    config_json: JString<'_>,
) -> jstring {
    catch_jni(ptr::null_mut(), || {
        let Some(engine) = handle_ref(handle) else {
            return ptr::null_mut();
        };
        if session_id <= 0 {
            return ptr::null_mut();
        }
        let Some(cfg_str) = get_jstring(&mut env, &config_json) else {
            return ptr::null_mut();
        };
        let Ok(cfg) = serde_json::from_str::<DecodeConfig>(&cfg_str) else {
            return ptr::null_mut();
        };
        match engine.host.set_config(session_id as u64, cfg) {
            Some(snap) => to_json_jstring(&mut env, &snap),
            None => ptr::null_mut(),
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_tigerime_android_bridge_TigerNative_nativeBridgeRequestJson(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    method: JString<'_>,
    path: JString<'_>,
    body_json: JString<'_>,
) -> jstring {
    catch_jni(ptr::null_mut(), || {
        let Some(engine) = handle_ref(handle) else {
            return make_jstring(&mut env, r#"{"error":"engine not initialized"}"#);
        };
        let method_str = get_jstring(&mut env, &method).unwrap_or_default();
        let path_str = get_jstring(&mut env, &path).unwrap_or_default();
        let body_str = get_jstring(&mut env, &body_json).unwrap_or_default();
        let resp = dispatch_bridge_request(&engine.host, &method_str, &path_str, &body_str);
        make_jstring(&mut env, &resp)
    })
}
