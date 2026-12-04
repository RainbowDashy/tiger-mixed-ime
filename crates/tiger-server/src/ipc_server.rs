use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use tiger_core::{Engine, SessionPool};
use tiger_ipc::{IpcRequest, IpcResponse, IpcServer, PROTOCOL_VERSION};

fn lock_pool(pool: &Mutex<SessionPool>) -> std::sync::MutexGuard<'_, SessionPool> {
    match pool.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Dispatch a single IPC request against the shared `Engine` and `SessionPool`.
pub fn dispatch_ipc_request(
    engine: &Engine,
    pool: &Mutex<SessionPool>,
    req: IpcRequest,
) -> IpcResponse {
    match req {
        IpcRequest::Ping => {
            let active_sessions = lock_pool(pool).active_session_count();
            IpcResponse::Pong {
                protocol_version: PROTOCOL_VERSION,
                has_fivegram: engine.has_fivegram(),
                active_sessions,
            }
        }
        IpcRequest::CreateSession { app_id, config } => {
            let session_id = lock_pool(pool).create_session(app_id, config.unwrap_or_default());
            IpcResponse::SessionCreated { session_id }
        }
        IpcRequest::DestroySession { session_id } => {
            if lock_pool(pool).destroy_session(session_id) {
                IpcResponse::Ok
            } else {
                IpcResponse::Error {
                    message: format!("Unknown session_id: {session_id}"),
                }
            }
        }
        IpcRequest::ProcessKey {
            session_id,
            action,
            secure_input,
        } => match lock_pool(pool).process_key(engine, session_id, action, secure_input) {
            Some(snapshot) => IpcResponse::Snapshot { snapshot },
            None => IpcResponse::Error {
                message: format!("Unknown session_id: {session_id}"),
            },
        },
        IpcRequest::SyncContext {
            session_id,
            surrounding_left,
        } => {
            if lock_pool(pool).sync_context(session_id, &surrounding_left) {
                IpcResponse::Ok
            } else {
                IpcResponse::Error {
                    message: format!("Unknown session_id: {session_id}"),
                }
            }
        }
        IpcRequest::IngestLiveContext { text } => {
            let count = lock_pool(pool).ingest_live_context_text(&text);
            IpcResponse::LiveContextIngested { count }
        }
        IpcRequest::ClearLiveContext => {
            lock_pool(pool).clear_live_context();
            IpcResponse::Ok
        }
        IpcRequest::GetConfig { session_id } => {
            let guard = lock_pool(pool);
            match guard.get_session(session_id) {
                Some(session) => IpcResponse::Config {
                    config: session.config().clone(),
                },
                None => IpcResponse::Error {
                    message: format!("Unknown session_id: {session_id}"),
                },
            }
        }
        IpcRequest::SetConfig { session_id, config } => {
            let mut guard = lock_pool(pool);
            match guard.get_session_mut(session_id) {
                Some(session) => IpcResponse::Snapshot {
                    snapshot: session.set_config(engine, config),
                },
                None => IpcResponse::Error {
                    message: format!("Unknown session_id: {session_id}"),
                },
            }
        }
        IpcRequest::ExportSync => IpcResponse::SyncSnapshot {
            snapshot: engine.export_sync_snapshot(),
        },
        IpcRequest::ImportSync { snapshot } => match engine.import_sync_snapshot(&snapshot) {
            Ok(report) => IpcResponse::SyncImported { report },
            Err(message) => IpcResponse::Error { message },
        },
    }
}

/// Bind an `IpcServer` on `endpoint` and spawn a background listener thread that serves
/// requests until the process exits or the listener encounters a fatal error.
pub fn spawn_ipc_listener(
    endpoint: String,
    engine: Arc<Engine>,
    pool: Arc<Mutex<SessionPool>>,
) -> Result<JoinHandle<()>, String> {
    let server = IpcServer::bind(&endpoint)?;
    thread::Builder::new()
        .name("tiger-ipc-listener".to_string())
        .spawn(move || {
            if let Err(err) =
                server.serve_forever(move |req| dispatch_ipc_request(&engine, &pool, req))
            {
                eprintln!("[tiger-server] IPC listener on {endpoint} stopped: {err}");
            }
        })
        .map_err(|e| format!("Failed to spawn IPC listener thread: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tiger_types::{DecodeConfig, KeyAction};

    fn build_test_engine() -> Engine {
        let mini_yaml = "\
name: tigress
version: \"2026.08.14\"
sort: by_weight
columns:
  - text
  - weight
  - code
  - stem
...
我\t2302420\tt\ttu
我\t256\ttupg
虎\t150000\tzh
虎\t256\tzhhv
码\t19839\tmn
码\t256\tmnm
";
        let mini_en = "rust\tRust\t-7.6\t1\ngo\tgo\t-5.8\t1\n";
        let mini_lm = "U\t我\t-4.7\nU\t虎\t-6.5\nU\t码\t-7.0\nB\t虎码\t-0.9\nW\t虎码\t2.0\n";
        Engine::from_parts(mini_yaml, mini_en, mini_lm).expect("in-memory engine")
    }

    #[test]
    fn dispatch_ipc_full_lifecycle() {
        let engine = build_test_engine();
        let pool = Mutex::new(SessionPool::new());

        // 1. Ping (initial)
        match dispatch_ipc_request(&engine, &pool, IpcRequest::Ping) {
            IpcResponse::Pong {
                protocol_version,
                has_fivegram,
                active_sessions,
            } => {
                assert_eq!(protocol_version, PROTOCOL_VERSION);
                assert!(!has_fivegram);
                assert_eq!(active_sessions, 0);
            }
            other => panic!("Expected Pong, got {other:?}"),
        }

        // 2. CreateSession
        let session_id = match dispatch_ipc_request(
            &engine,
            &pool,
            IpcRequest::CreateSession {
                app_id: Some("com.test.editor".to_string()),
                config: None,
            },
        ) {
            IpcResponse::SessionCreated { session_id } => session_id,
            other => panic!("Expected SessionCreated, got {other:?}"),
        };

        // Ping reflects active session
        match dispatch_ipc_request(&engine, &pool, IpcRequest::Ping) {
            IpcResponse::Pong {
                active_sessions, ..
            } => assert_eq!(active_sessions, 1),
            other => panic!("Expected Pong, got {other:?}"),
        }

        // 3. GetConfig & SetConfig
        let mut cfg = match dispatch_ipc_request(
            &engine,
            &pool,
            IpcRequest::GetConfig { session_id },
        ) {
            IpcResponse::Config { config } => config,
            other => panic!("Expected Config, got {other:?}"),
        };
        cfg.beam_width = 24;
        match dispatch_ipc_request(
            &engine,
            &pool,
            IpcRequest::SetConfig {
                session_id,
                config: cfg.clone(),
            },
        ) {
            IpcResponse::Snapshot { snapshot } => assert_eq!(snapshot.config.beam_width, 24),
            other => panic!("Expected Snapshot from SetConfig, got {other:?}"),
        }

        // 4. SyncContext
        match dispatch_ipc_request(
            &engine,
            &pool,
            IpcRequest::SyncContext {
                session_id,
                surrounding_left: "你好世界".to_string(),
            },
        ) {
            IpcResponse::Ok => {}
            other => panic!("Expected Ok from SyncContext, got {other:?}"),
        }

        // 5. IngestLiveContext & ClearLiveContext
        match dispatch_ipc_request(
            &engine,
            &pool,
            IpcRequest::IngestLiveContext {
                text: "虎码引擎 RustCompiler".to_string(),
            },
        ) {
            IpcResponse::LiveContextIngested { count } => assert!(count >= 2),
            other => panic!("Expected LiveContextIngested, got {other:?}"),
        }
        assert!(lock_pool(&pool).live_entity_count() >= 2);

        match dispatch_ipc_request(&engine, &pool, IpcRequest::ClearLiveContext) {
            IpcResponse::Ok => {}
            other => panic!("Expected Ok from ClearLiveContext, got {other:?}"),
        }
        assert_eq!(lock_pool(&pool).live_entity_count(), 0);

        // 6. ProcessKey (normal)
        match dispatch_ipc_request(
            &engine,
            &pool,
            IpcRequest::ProcessKey {
                session_id,
                action: KeyAction::Char { ch: 't' },
                secure_input: false,
            },
        ) {
            IpcResponse::Snapshot { snapshot } => {
                assert_eq!(snapshot.raw_display, "t");
                assert!(!snapshot.candidates.is_empty());
            }
            other => panic!("Expected Snapshot from normal ProcessKey, got {other:?}"),
        }

        // 7. ProcessKey (secure_input passthrough: no state mutated or recorded)
        match dispatch_ipc_request(
            &engine,
            &pool,
            IpcRequest::ProcessKey {
                session_id,
                action: KeyAction::Char { ch: 'x' },
                secure_input: true,
            },
        ) {
            IpcResponse::Snapshot { snapshot } => {
                assert!(snapshot.raw_display.is_empty());
                assert!(snapshot.committed.is_none());
                assert!(snapshot.candidates.is_empty());
                assert!(snapshot.last_event_note.contains("Secure input"));
            }
            other => panic!("Expected Snapshot from secure ProcessKey, got {other:?}"),
        }

        // 8. ExportSync & ImportSync
        let exported = match dispatch_ipc_request(&engine, &pool, IpcRequest::ExportSync) {
            IpcResponse::SyncSnapshot { snapshot } => snapshot,
            other => panic!("Expected SyncSnapshot, got {other:?}"),
        };
        match dispatch_ipc_request(
            &engine,
            &pool,
            IpcRequest::ImportSync { snapshot: exported },
        ) {
            IpcResponse::SyncImported { report } => {
                assert_eq!(report.habits_merged, 0);
            }
            other => panic!("Expected SyncImported, got {other:?}"),
        }

        // 9. DestroySession
        match dispatch_ipc_request(
            &engine,
            &pool,
            IpcRequest::DestroySession { session_id },
        ) {
            IpcResponse::Ok => {}
            other => panic!("Expected Ok from DestroySession, got {other:?}"),
        }

        // 10. Unknown session errors
        let missing_id = 999_999;
        assert!(matches!(
            dispatch_ipc_request(
                &engine,
                &pool,
                IpcRequest::ProcessKey {
                    session_id: missing_id,
                    action: KeyAction::Space,
                    secure_input: false,
                },
            ),
            IpcResponse::Error { .. }
        ));
        assert!(matches!(
            dispatch_ipc_request(
                &engine,
                &pool,
                IpcRequest::SyncContext {
                    session_id: missing_id,
                    surrounding_left: "abc".to_string(),
                },
            ),
            IpcResponse::Error { .. }
        ));
        assert!(matches!(
            dispatch_ipc_request(
                &engine,
                &pool,
                IpcRequest::GetConfig {
                    session_id: missing_id,
                },
            ),
            IpcResponse::Error { .. }
        ));
        assert!(matches!(
            dispatch_ipc_request(
                &engine,
                &pool,
                IpcRequest::SetConfig {
                    session_id: missing_id,
                    config: DecodeConfig::default(),
                },
            ),
            IpcResponse::Error { .. }
        ));
        assert!(matches!(
            dispatch_ipc_request(
                &engine,
                &pool,
                IpcRequest::DestroySession {
                    session_id: missing_id,
                },
            ),
            IpcResponse::Error { .. }
        ));
    }
}
