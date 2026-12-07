use std::sync::Arc;
use std::thread::{self, JoinHandle};

use tiger_core::AsyncEngineHost;
use tiger_ipc::{IpcRequest, IpcResponse, IpcServer, PROTOCOL_VERSION};

/// Dispatch a single IPC request against the shared preemptible two-phase `AsyncEngineHost`.
pub fn dispatch_async_ipc_request(host: &AsyncEngineHost, req: IpcRequest) -> IpcResponse {
    let unknown = |id: u64| IpcResponse::Error { message: format!("Unknown session_id: {id}") };
    match req {
        IpcRequest::Ping => IpcResponse::Pong {
            protocol_version: PROTOCOL_VERSION,
            has_fivegram: host.engine().has_fivegram(),
            active_sessions: host.active_session_count(),
        },
        IpcRequest::CreateSession { config } => IpcResponse::SessionCreated {
            session_id: host.create_session(config.unwrap_or_else(|| host.default_config())),
        },
        IpcRequest::DestroySession { session_id } => {
            if host.destroy_session(session_id) { IpcResponse::Ok } else { unknown(session_id) }
        }
        IpcRequest::ProcessKey { session_id, action, secure_input } => host
            .process_key(session_id, action, secure_input)
            .map_or_else(|| unknown(session_id), |snapshot| IpcResponse::Snapshot { snapshot }),
        IpcRequest::ProcessKeyFast { session_id, action, secure_input } => host
            .process_key_fast(session_id, action, secure_input)
            .map_or_else(|| unknown(session_id), |snapshot| IpcResponse::Snapshot { snapshot }),
        IpcRequest::PollRefined { session_id, after_revision } => match host.poll_refined(session_id, after_revision) {
            Some(s) => IpcResponse::RefinedSnapshot { snapshot: Some(s) },
            None if host.has_session(session_id) => IpcResponse::RefinedSnapshot { snapshot: None },
            None => unknown(session_id),
        },
        IpcRequest::SyncContext { session_id, surrounding_left } => {
            if host.sync_context(session_id, &surrounding_left) { IpcResponse::Ok } else { unknown(session_id) }
        }
    }
}

pub fn spawn_ipc_listener(endpoint: String, host: Arc<AsyncEngineHost>) -> Result<JoinHandle<()>, String> {
    let server = IpcServer::bind(&endpoint)?;
    thread::Builder::new()
        .name("tiger-ipc-listener".to_string())
        .spawn(move || {
            if let Err(err) = server.serve_forever(move |req| dispatch_async_ipc_request(&host, req)) {
                eprintln!("[tiger-mixed-ime-daemon] IPC listener on {endpoint} stopped: {err}");
            }
        })
        .map_err(|e| format!("Failed to spawn IPC listener thread: {e}"))
}

pub fn start_optional_ipc(
    tag: &str,
    no_ipc: bool,
    endpoint: Option<String>,
    fatal_on_bind_err: bool,
    host: Arc<AsyncEngineHost>,
) -> Option<JoinHandle<()>> {
    if no_ipc {
        println!("[{tag}] IPC listener disabled (--no-ipc)");
        return None;
    }
    let ep = endpoint.unwrap_or_else(tiger_ipc::default_ipc_endpoint);
    match spawn_ipc_listener(ep.clone(), host) {
        Ok(handle) => {
            println!("[{tag}] IPC daemon listening on {ep}");
            Some(handle)
        }
        Err(err) => {
            eprintln!("[{tag}] Failed to bind IPC listener on {ep}: {err}");
            if fatal_on_bind_err { std::process::exit(1); }
            None
        }
    }
}

#[cfg(test)]
pub fn build_test_tgrnn01_bytes(extra_chars: &[char], lm_bias_overrides: &[(usize, f32)]) -> Vec<u8> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};
    use tiger_core::neural::TinyTransformerLm;
    use tiger_core::Engine;
    use tiger_types::{DecodeConfig, KeyAction};

    #[test]
    fn dispatch_async_ipc_lifecycle_burst_poll_secure_and_space_commit() {
        let mut engine = Engine::from_parts(
            "...\n人\t2289348\tjr\n仅\t92355\tjr\n写\t109315\twf\n",
            "rust\tRust\t-7.6\t1\n",
            "U\t人\t-4.7\nU\t仅\t-6.0\nU\t写\t-7.3\nB\t写人\t-2.0\nB\t写仅\t-2.4\n",
        )
        .expect("mini engine");
        engine.set_neural(TinyTransformerLm::from_bytes(build_test_tgrnn01_bytes(&['写', '人', '仅'], &[(6, 0.0), (7, 0.0), (8, 8.0)])).unwrap());

        let host = AsyncEngineHost::new(Arc::new(engine));
        assert!(matches!(dispatch_async_ipc_request(&host, IpcRequest::Ping), IpcResponse::Pong { active_sessions: 0, .. }));

        let cfg = DecodeConfig { enable_user_learning: false, ..DecodeConfig::default() };
        let IpcResponse::SessionCreated { session_id } = dispatch_async_ipc_request(&host, IpcRequest::CreateSession { config: Some(cfg) }) else {
            panic!("Expected SessionCreated");
        };
        assert!(matches!(dispatch_async_ipc_request(&host, IpcRequest::Ping), IpcResponse::Pong { active_sessions: 1, .. }));
        assert!(matches!(dispatch_async_ipc_request(&host, IpcRequest::SyncContext { session_id, surrounding_left: "你好".into() }), IpcResponse::Ok));

        let IpcResponse::Snapshot { snapshot: sec } = dispatch_async_ipc_request(&host, IpcRequest::ProcessKey { session_id, action: KeyAction::Char { ch: 'x' }, secure_input: true }) else {
            panic!("Expected secure Snapshot");
        };
        assert!(sec.raw_display.is_empty() && sec.committed.is_none() && sec.last_event_note.contains("Secure input"));

        let mut last_snap = None;
        for ch in ['w', 'f', 'j', 'r'] {
            let IpcResponse::Snapshot { snapshot } = dispatch_async_ipc_request(&host, IpcRequest::ProcessKeyFast { session_id, action: KeyAction::Char { ch }, secure_input: false }) else {
                panic!("Expected Snapshot");
            };
            assert!(snapshot.neural_pending);
            last_snap = Some(snapshot);
        }
        let fast = last_snap.unwrap();
        assert_eq!(fast.candidates[0].text, "写人");

        let deadline = Instant::now() + Duration::from_secs(3);
        let refined = loop {
            match dispatch_async_ipc_request(&host, IpcRequest::PollRefined { session_id, after_revision: fast.revision }) {
                IpcResponse::RefinedSnapshot { snapshot: Some(s) } => break s,
                IpcResponse::RefinedSnapshot { snapshot: None } => {
                    assert!(Instant::now() < deadline);
                    thread::sleep(Duration::from_millis(1));
                }
                other => panic!("Unexpected {other:?}"),
            }
        };
        assert_eq!((refined.revision, refined.neural_pending, refined.candidates[0].text.as_str()), (fast.revision, false, "写仅"));

        let _ = dispatch_async_ipc_request(&host, IpcRequest::ProcessKeyFast { session_id, action: KeyAction::Escape, secure_input: false });
        for ch in ['j', 'r'] {
            let _ = dispatch_async_ipc_request(&host, IpcRequest::ProcessKeyFast { session_id, action: KeyAction::Char { ch }, secure_input: false });
        }
        let IpcResponse::Snapshot { snapshot: commit } = dispatch_async_ipc_request(&host, IpcRequest::ProcessKeyFast { session_id, action: KeyAction::Space, secure_input: false }) else {
            panic!("Expected Snapshot on Space commit");
        };
        assert!(!commit.neural_pending && commit.committed.as_deref() == Some("仅"));

        assert!(matches!(dispatch_async_ipc_request(&host, IpcRequest::DestroySession { session_id }), IpcResponse::Ok));
        for bad_req in [
            IpcRequest::DestroySession { session_id: 999_999 },
            IpcRequest::ProcessKey { session_id: 999_999, action: KeyAction::Space, secure_input: false },
            IpcRequest::ProcessKeyFast { session_id: 999_999, action: KeyAction::Space, secure_input: false },
            IpcRequest::PollRefined { session_id: 999_999, after_revision: 0 },
            IpcRequest::SyncContext { session_id: 999_999, surrounding_left: "a".into() },
        ] {
            assert!(matches!(dispatch_async_ipc_request(&host, bad_req), IpcResponse::Error { .. }));
        }
    }
}
