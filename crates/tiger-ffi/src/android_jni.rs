//! Android JNI bindings (`com.tigerime.android.bridge.TigerNative`) backed by `AsyncEngineHost`.

use std::panic::{self, AssertUnwindSafe};
use std::path::PathBuf;
use std::ptr;
use std::sync::Arc;

use jni::objects::{JClass, JObject, JString, JValue};
use jni::sys::{jboolean, jlong, jstring, JNI_FALSE, JNI_TRUE};
use jni::JNIEnv;
use tiger_core::AsyncEngineHost;
use tiger_types::{DecodeConfig, KeyAction, PollRefinedResponse};

use crate::{dispatch_bridge_request, TigerEngineHandle};

fn catch_jni<T>(default: T, f: impl FnOnce() -> T) -> T {
    panic::catch_unwind(AssertUnwindSafe(f)).unwrap_or(default)
}

unsafe fn host_ref<'a>(handle: jlong) -> Option<&'a AsyncEngineHost> {
    (handle != 0).then(|| (handle as *mut TigerEngineHandle).as_ref().map(|h| &h.host)).flatten()
}

unsafe fn host_session<'a>(handle: jlong, session_id: jlong) -> Option<(&'a AsyncEngineHost, u64)> {
    (session_id > 0).then(|| host_ref(handle).map(|h| (h, session_id as u64))).flatten()
}

fn get_jstring(env: &mut JNIEnv<'_>, s: &JString<'_>) -> Option<String> {
    if s.is_null() {
        return None;
    }
    env.get_string(s).map(Into::into).map_err(|_| { let _ = env.exception_clear(); }).ok()
}

fn make_jstring(env: &mut JNIEnv<'_>, s: &str) -> jstring {
    env.new_string(s).map(|js| js.into_raw()).unwrap_or_else(|_| {
        let _ = env.exception_clear();
        ptr::null_mut()
    })
}

fn to_json_jstring<T: serde::Serialize>(env: &mut JNIEnv<'_>, value: &T) -> jstring {
    serde_json::to_string(value).map_or(ptr::null_mut(), |json| make_jstring(env, &json))
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_tigerime_android_bridge_TigerNative_nativeInit(
    mut env: JNIEnv<'_>, _class: JClass<'_>, data_dir: JString<'_>, user_dir: JString<'_>,
) -> jlong {
    catch_jni(0, || {
        let Some(data_str) = get_jstring(&mut env, &data_dir).filter(|s| !s.trim().is_empty()) else { return 0 };
        let user_opt = get_jstring(&mut env, &user_dir).filter(|u| !u.trim().is_empty()).map(PathBuf::from);
        AsyncEngineHost::from_dirs(PathBuf::from(data_str), user_opt)
            .map_or(0, |host| Box::into_raw(Box::new(TigerEngineHandle { host })) as jlong)
    })
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_tigerime_android_bridge_TigerNative_nativeFree(
    _env: JNIEnv<'_>, _class: JClass<'_>, handle: jlong,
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
    env: JNIEnv<'_>, _class: JClass<'_>, handle: jlong, listener: JObject<'_>,
) {
    catch_jni((), || {
        let Some(host) = host_ref(handle) else { return };
        if listener.is_null() {
            host.set_refined_callback(None);
            return;
        }
        let (Ok(jvm), Ok(global_listener)) = (env.get_java_vm(), env.new_global_ref(&listener)) else {
            let _ = env.exception_clear();
            return;
        };
        host.set_refined_callback(Some(Arc::new(move |session_id, revision| {
            if let Ok(mut guard) = jvm.attach_current_thread_permanently() {
                let args = [JValue::Long(session_id as jlong), JValue::Long(revision as jlong)];
                if guard.call_method(&global_listener, "onRefinedReady", "(JJ)V", &args).is_err() {
                    let _ = guard.exception_clear();
                }
            }
        })));
    });
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_tigerime_android_bridge_TigerNative_nativeCreateSession(
    _env: JNIEnv<'_>, _class: JClass<'_>, handle: jlong,
) -> jlong {
    catch_jni(0, || host_ref(handle).map_or(0, |h| h.create_session_default() as jlong))
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_tigerime_android_bridge_TigerNative_nativeDestroySession(
    _env: JNIEnv<'_>, _class: JClass<'_>, handle: jlong, session_id: jlong,
) -> jboolean {
    catch_jni(JNI_FALSE, || {
        if host_session(handle, session_id).is_some_and(|(h, sid)| h.destroy_session(sid)) { JNI_TRUE } else { JNI_FALSE }
    })
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_tigerime_android_bridge_TigerNative_nativeProcessKeyFastJson(
    mut env: JNIEnv<'_>, _class: JClass<'_>, handle: jlong, session_id: jlong, action_json: JString<'_>, secure_input: jboolean,
) -> jstring {
    catch_jni(None, || {
        let (host, sid) = host_session(handle, session_id)?;
        let action: KeyAction = serde_json::from_str(&get_jstring(&mut env, &action_json)?).ok()?;
        host.process_key_fast(sid, action, secure_input != JNI_FALSE).map(|s| to_json_jstring(&mut env, &s))
    })
    .unwrap_or(ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_tigerime_android_bridge_TigerNative_nativePollRefinedJson(
    mut env: JNIEnv<'_>, _class: JClass<'_>, handle: jlong, session_id: jlong, after_revision: jlong,
) -> jstring {
    catch_jni(None, || {
        let (host, sid) = host_session(handle, session_id)?;
        let snapshot = host.poll_refined(sid, after_revision.max(0) as u64);
        Some(to_json_jstring(&mut env, &PollRefinedResponse { ready: snapshot.is_some(), snapshot }))
    })
    .unwrap_or(ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_tigerime_android_bridge_TigerNative_nativeSyncContext(
    mut env: JNIEnv<'_>, _class: JClass<'_>, handle: jlong, session_id: jlong, surrounding_left: JString<'_>,
) -> jboolean {
    catch_jni(JNI_FALSE, || {
        let (Some((host, sid)), Some(left)) = (host_session(handle, session_id), get_jstring(&mut env, &surrounding_left)) else {
            return JNI_FALSE;
        };
        if host.sync_context(sid, &left) { JNI_TRUE } else { JNI_FALSE }
    })
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_tigerime_android_bridge_TigerNative_nativeGetSessionConfigJson(
    mut env: JNIEnv<'_>, _class: JClass<'_>, handle: jlong, session_id: jlong,
) -> jstring {
    catch_jni(None, || {
        let (host, sid) = host_session(handle, session_id)?;
        host.get_config(sid).map(|cfg| to_json_jstring(&mut env, &cfg))
    })
    .unwrap_or(ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_tigerime_android_bridge_TigerNative_nativeSetSessionConfigJson(
    mut env: JNIEnv<'_>, _class: JClass<'_>, handle: jlong, session_id: jlong, config_json: JString<'_>,
) -> jstring {
    catch_jni(None, || {
        let (host, sid) = host_session(handle, session_id)?;
        let cfg: DecodeConfig = serde_json::from_str(&get_jstring(&mut env, &config_json)?).ok()?;
        host.set_config(sid, cfg).map(|snap| to_json_jstring(&mut env, &snap))
    })
    .unwrap_or(ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_tigerime_android_bridge_TigerNative_nativeBridgeRequestJson(
    mut env: JNIEnv<'_>, _class: JClass<'_>, handle: jlong, method: JString<'_>, path: JString<'_>, body_json: JString<'_>,
) -> jstring {
    catch_jni(ptr::null_mut(), || {
        let Some(host) = host_ref(handle) else {
            return make_jstring(&mut env, r#"{"error":"engine not initialized"}"#);
        };
        let (m, p) = (get_jstring(&mut env, &method).unwrap_or_default(), get_jstring(&mut env, &path).unwrap_or_default());
        let b = get_jstring(&mut env, &body_json).unwrap_or_default();
        make_jstring(&mut env, &dispatch_bridge_request(host, &m, &p, &b))
    })
}
