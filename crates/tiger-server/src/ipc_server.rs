use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use tiger_core::{AsyncEngineHost, Engine, SessionPool};
use tiger_ipc::{IpcRequest, IpcResponse, IpcServer, PROTOCOL_VERSION};

#[allow(dead_code)]
fn lock_pool(pool: &Mutex<SessionPool>) -> std::sync::MutexGuard<'_, SessionPool> {
    match pool.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Dispatch a single IPC request against the shared `Engine` and `SessionPool`.
#[allow(dead_code)]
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
        }
        | IpcRequest::ProcessKeyFast {
            session_id,
            action,
            secure_input,
        } => match lock_pool(pool).process_key(engine, session_id, action, secure_input) {
            Some(snapshot) => IpcResponse::Snapshot { snapshot },
            None => IpcResponse::Error {
                message: format!("Unknown session_id: {session_id}"),
            },
        },
        IpcRequest::PollRefined { session_id, .. } => {
            if lock_pool(pool).get_session(session_id).is_some() {
                IpcResponse::RefinedSnapshot { snapshot: None }
            } else {
                IpcResponse::Error {
                    message: format!("Unknown session_id: {session_id}"),
                }
            }
        }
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

/// Dispatch a single IPC request against the shared preemptible two-phase `AsyncEngineHost`.
pub fn dispatch_async_ipc_request(host: &AsyncEngineHost, req: IpcRequest) -> IpcResponse {
    match req {
        IpcRequest::Ping => IpcResponse::Pong {
            protocol_version: PROTOCOL_VERSION,
            has_fivegram: host.engine().has_fivegram(),
            active_sessions: host.active_session_count(),
        },
        IpcRequest::CreateSession { app_id, config } => {
            let cfg = config.unwrap_or_else(|| host.default_config());
            let session_id = host.create_session(app_id, cfg);
            IpcResponse::SessionCreated { session_id }
        }
        IpcRequest::DestroySession { session_id } => {
            if host.destroy_session(session_id) {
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
        } => match host.process_key(session_id, action, secure_input) {
            Some(snapshot) => IpcResponse::Snapshot { snapshot },
            None => IpcResponse::Error {
                message: format!("Unknown session_id: {session_id}"),
            },
        },
        IpcRequest::ProcessKeyFast {
            session_id,
            action,
            secure_input,
        } => match host.process_key_fast(session_id, action, secure_input) {
            Some(snapshot) => IpcResponse::Snapshot { snapshot },
            None => IpcResponse::Error {
                message: format!("Unknown session_id: {session_id}"),
            },
        },
        IpcRequest::PollRefined {
            session_id,
            after_revision,
        } => {
            if let Some(snapshot) = host.poll_refined(session_id, after_revision) {
                IpcResponse::RefinedSnapshot {
                    snapshot: Some(snapshot),
                }
            } else if host.has_session(session_id) {
                IpcResponse::RefinedSnapshot { snapshot: None }
            } else {
                IpcResponse::Error {
                    message: format!("Unknown session_id: {session_id}"),
                }
            }
        }
        IpcRequest::SyncContext {
            session_id,
            surrounding_left,
        } => {
            if host.sync_context(session_id, &surrounding_left) {
                IpcResponse::Ok
            } else {
                IpcResponse::Error {
                    message: format!("Unknown session_id: {session_id}"),
                }
            }
        }
        IpcRequest::IngestLiveContext { text } => {
            let count = host.ingest_live_context_text(&text);
            IpcResponse::LiveContextIngested { count }
        }
        IpcRequest::ClearLiveContext => {
            host.clear_live_context();
            IpcResponse::Ok
        }
        IpcRequest::GetConfig { session_id } => match host.get_config(session_id) {
            Some(config) => IpcResponse::Config { config },
            None => IpcResponse::Error {
                message: format!("Unknown session_id: {session_id}"),
            },
        },
        IpcRequest::SetConfig { session_id, config } => match host.set_config(session_id, config) {
            Some(snapshot) => IpcResponse::Snapshot { snapshot },
            None => IpcResponse::Error {
                message: format!("Unknown session_id: {session_id}"),
            },
        },
        IpcRequest::ExportSync => IpcResponse::SyncSnapshot {
            snapshot: host.engine().export_sync_snapshot(),
        },
        IpcRequest::ImportSync { snapshot } => match host.engine().import_sync_snapshot(&snapshot) {
            Ok(report) => IpcResponse::SyncImported { report },
            Err(message) => IpcResponse::Error { message },
        },
    }
}

/// Bind an `IpcServer` on `endpoint` and spawn a background listener thread that serves
/// requests against `AsyncEngineHost` until the process exits or the listener encounters a fatal error.
pub fn spawn_ipc_listener(
    endpoint: String,
    host: Arc<AsyncEngineHost>,
) -> Result<JoinHandle<()>, String> {
    let server = IpcServer::bind(&endpoint)?;
    thread::Builder::new()
        .name("tiger-ipc-listener".to_string())
        .spawn(move || {
            if let Err(err) =
                server.serve_forever(move |req| dispatch_async_ipc_request(&host, req))
            {
                eprintln!("[tiger-mixed-ime-daemon] IPC listener on {endpoint} stopped: {err}");
            }
        })
        .map_err(|e| format!("Failed to spawn IPC listener thread: {e}"))
}

#[cfg(test)]
pub(crate) fn build_test_tgrnn01_bytes(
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
    buf[64..68].copy_from_slice(&1.0f32.to_le_bytes()); // alpha_3g
    buf[68..72].copy_from_slice(&0.0f32.to_le_bytes()); // eos_w_3g
    buf[72..76].copy_from_slice(&20.0f32.to_le_bytes()); // gate_tau_3g
    buf[76..80].copy_from_slice(&0.25f32.to_le_bytes());
    buf[80..84].copy_from_slice(&0.10f32.to_le_bytes());
    buf[84..88].copy_from_slice(&2.0f32.to_le_bytes());
    buf[88..96].copy_from_slice(&vocab_offset.to_le_bytes());
    buf[96..104].copy_from_slice(&vocab_bytes.to_le_bytes());
    buf[104..112].copy_from_slice(&weights_offset.to_le_bytes());
    buf[112..120].copy_from_slice(&weights_bytes.to_le_bytes());
    buf
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};
    use tiger_core::neural::TinyTransformerLm;
    use tiger_types::{AppProfile, DecodeConfig, KeyAction};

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

    #[test]
    fn dispatch_async_ipc_two_phase_burst_poll_and_space_commit() {
        let mini_yaml = "\
...\n\
人\t2289348\tjr\n\
仅\t92355\tjr\n\
写\t109315\twf\n\
";
        let mini_en = "rust\tRust\t-7.6\t1\n";
        let mini_lm = "U\t人\t-4.7\nU\t仅\t-6.0\nU\t写\t-7.3\nB\t写人\t-2.0\nB\t写仅\t-2.4\n";
        let mut engine = Engine::from_parts(mini_yaml, mini_en, mini_lm).expect("mini engine");
        let nn_bytes = build_test_tgrnn01_bytes(&['写', '人', '仅'], &[(6, 0.0), (7, 0.0), (8, 8.0)]);
        engine.set_neural(TinyTransformerLm::from_bytes(nn_bytes).expect("synthetic nn"));

        let host = AsyncEngineHost::new(Arc::new(engine));
        let mut cfg = DecodeConfig::default();
        cfg.app_profile = AppProfile::General;
        cfg.enable_user_learning = false;

        let session_id = match dispatch_async_ipc_request(
            &host,
            IpcRequest::CreateSession {
                app_id: Some("com.test.ipc".to_string()),
                config: Some(cfg),
            },
        ) {
            IpcResponse::SessionCreated { session_id } => session_id,
            other => panic!("Expected SessionCreated, got {other:?}"),
        };

        // 1. Rapid burst via ProcessKeyFast (`wfjr`) returns immediate Stage-1 (`写人`, neural_pending=true).
        let mut last_snap = None;
        for ch in ['w', 'f', 'j', 'r'] {
            match dispatch_async_ipc_request(
                &host,
                IpcRequest::ProcessKeyFast {
                    session_id,
                    action: KeyAction::Char { ch },
                    secure_input: false,
                },
            ) {
                IpcResponse::Snapshot { snapshot } => {
                    assert!(snapshot.neural_pending);
                    last_snap = Some(snapshot);
                }
                other => panic!("Expected Snapshot from ProcessKeyFast, got {other:?}"),
            }
        }
        let fast = last_snap.unwrap();
        assert_eq!(fast.candidates[0].text, "写人");

        // 2. PollRefined delivers the Stage-2-reranked snapshot (`写仅`, neural_pending=false).
        let deadline = Instant::now() + Duration::from_secs(3);
        let refined = loop {
            match dispatch_async_ipc_request(
                &host,
                IpcRequest::PollRefined {
                    session_id,
                    after_revision: fast.revision,
                },
            ) {
                IpcResponse::RefinedSnapshot { snapshot: Some(s) } => break s,
                IpcResponse::RefinedSnapshot { snapshot: None } => {
                    assert!(Instant::now() < deadline, "timed out waiting for PollRefined");
                    thread::sleep(Duration::from_millis(1));
                }
                other => panic!("Expected RefinedSnapshot, got {other:?}"),
            }
        };
        assert_eq!(refined.revision, fast.revision);
        assert!(!refined.neural_pending);
        assert_eq!(refined.candidates[0].text, "写仅");

        // 3. Space commit immediately after ProcessKeyFast (`jr`) commits Stage-2 ("仅")!
        let _ = dispatch_async_ipc_request(
            &host,
            IpcRequest::ProcessKeyFast {
                session_id,
                action: KeyAction::Escape,
                secure_input: false,
            },
        );
        for ch in ['j', 'r'] {
            let _ = dispatch_async_ipc_request(
                &host,
                IpcRequest::ProcessKeyFast {
                    session_id,
                    action: KeyAction::Char { ch },
                    secure_input: false,
                },
            );
        }
        match dispatch_async_ipc_request(
            &host,
            IpcRequest::ProcessKeyFast {
                session_id,
                action: KeyAction::Space,
                secure_input: false,
            },
        ) {
            IpcResponse::Snapshot { snapshot } => {
                assert!(!snapshot.neural_pending);
                assert_eq!(snapshot.committed.as_deref(), Some("仅"));
            }
            other => panic!("Expected Snapshot on Space commit, got {other:?}"),
        }

        // 4. Unknown session returns Error for ProcessKeyFast and PollRefined.
        assert!(matches!(
            dispatch_async_ipc_request(
                &host,
                IpcRequest::ProcessKeyFast {
                    session_id: 999_999,
                    action: KeyAction::Space,
                    secure_input: false,
                },
            ),
            IpcResponse::Error { .. }
        ));
        assert!(matches!(
            dispatch_async_ipc_request(
                &host,
                IpcRequest::PollRefined {
                    session_id: 999_999,
                    after_revision: 0,
                },
            ),
            IpcResponse::Error { .. }
        ));

        drop(host);
    }
}
