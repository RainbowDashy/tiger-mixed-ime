use super::*;
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};
use wind_ipc::protocol::{
    CMD_ACK, CMD_CANDIDATE_SELECT, CMD_FRONT_CONTEXT, CMD_HOST_RENDER_FAILED, CMD_PANEL_POINTER,
    CMD_UIELEMENT_PAGE, CMD_UIELEMENT_QUERY, IpcHeader,
};
#[cfg(windows)]
use wind_ipc::protocol::{
    CMD_CANDIDATE_SCROLL, CMD_HOST_RENDER_REQUEST, CMD_HOST_RENDER_SETUP, CMD_KEY_EVENT,
    HOST_WINDOW_KIND_COUNT,
};

#[derive(Default)]
struct RecordingHandler {
    last_failed_reason: AtomicU32,
    last_select: AtomicI32,
    last_scroll: AtomicI32,
    state_reports: std::sync::Mutex<Vec<(u32, bool, u8, u64)>>,
}

impl MessageHandler for RecordingHandler {
    fn handle_key_event(&self, _d: &KeyEventData) -> KeyAction {
        KeyAction::PassThrough
    }
    fn handle_focus_gained(&self, _data: &FocusData) -> Option<StatusUpdateData> {
        None
    }
    fn handle_focus_lost(&self, _client_token: u64, _reason: FocusLostReason) {}
    fn handle_ime_activated(&self, _client_token: u64) -> Option<StatusUpdateData> {
        None
    }
    fn handle_ime_deactivated(&self, _client_token: u64) {}
    fn handle_mode_notify(&self, _flags: u32) {}
    fn handle_toggle_mode(&self) -> (Option<StatusUpdateData>, String) {
        (None, String::new())
    }
    fn handle_system_mode_switch(
        &self,
        _chinese_mode: bool,
        _source: wind_ipc::protocol::ModeSwitchSource,
        _ctrl_held: bool,
    ) -> (Option<StatusUpdateData>, String) {
        (None, String::new())
    }
    fn handle_menu_command(&self, _command: &str) -> Option<StatusUpdateData> {
        None
    }
    fn handle_composition_terminated(&self) {}
    fn handle_caret_update(&self, _data: &CaretData) {}
    fn handle_focus_gained_caret(&self, _data: &CaretData) {}
    fn handle_caret_probe(&self, _data: &CaretData) {}
    fn handle_caret_pending(&self) {}
    fn handle_selection_changed(&self, _prev_char: u16) {}
    fn handle_commit_request(&self, _data: &CommitRequestData) -> Option<CommitResultData> {
        None
    }
    fn handle_host_render_failed(&self, reason: u32) {
        self.last_failed_reason.store(reason, Ordering::SeqCst);
    }
    fn handle_candidate_select(&self, page_local_index: i32) {
        self.last_select.store(page_local_index, Ordering::SeqCst);
    }
    fn handle_candidate_scroll(&self, delta: i32) {
        self.last_scroll.store(delta, Ordering::SeqCst);
    }
    fn handle_input_state_report(
        &self,
        pid: u32,
        disabled: bool,
        reason: u8,
        input_scope_mask: u64,
    ) {
        self.state_reports
            .lock()
            .unwrap()
            .push((pid, disabled, reason, input_scope_mask));
    }
}

fn dispatch_for_test(
    handler: &Arc<dyn MessageHandler>,
    cmd: u16,
    is_async: bool,
    payload: &[u8],
    ctx: ClientCtx,
) -> Option<Vec<u8>> {
    #[cfg(windows)]
    {
        dispatch_command(handler, cmd, is_async, payload, ctx, None)
    }
    #[cfg(not(windows))]
    {
        dispatch_command(handler, cmd, is_async, payload, ctx)
    }
}

/// 已清退的同步阻塞 RPC 必须就地应答空页/ACK，绝不返回 None 令宿主死等超时。
#[test]
fn retired_sync_rpcs_reply_immediately() {
    let handler: Arc<dyn MessageHandler> = Arc::new(RecordingHandler::default());
    let ctx = ClientCtx { conn_id: 0, pid: 0 };

    let page = dispatch_for_test(&handler, CMD_UIELEMENT_QUERY, false, &[], ctx)
        .expect("CMD_UIELEMENT_QUERY must return empty page");
    assert_eq!(u16::from_le_bytes([page[2], page[3]]), CMD_UIELEMENT_PAGE);

    let front = dispatch_for_test(&handler, CMD_FRONT_CONTEXT, false, &[], ctx)
        .expect("CMD_FRONT_CONTEXT must return ACK");
    assert_eq!(u16::from_le_bytes([front[2], front[3]]), CMD_ACK);

    let ptr = dispatch_for_test(&handler, CMD_PANEL_POINTER, false, &[], ctx)
        .expect("sync CMD_PANEL_POINTER must return ACK");
    assert_eq!(u16::from_le_bytes([ptr[2], ptr[3]]), CMD_ACK);
    assert!(dispatch_for_test(&handler, CMD_PANEL_POINTER, true, &[], ctx).is_none());
}

#[test]
fn candidate_select_negative_pager_routed_async_silent() {
    let handler = Arc::new(RecordingHandler::default());
    let dyn_handler: Arc<dyn MessageHandler> = handler.clone();
    let ctx = ClientCtx { conn_id: 0, pid: 0 };

    let resp = dispatch_for_test(
        &dyn_handler,
        CMD_CANDIDATE_SELECT,
        true,
        &(-1i32).to_le_bytes(),
        ctx,
    );
    assert!(resp.is_none());
    assert_eq!(handler.last_select.load(Ordering::SeqCst), -1);

    let resp = dispatch_for_test(
        &dyn_handler,
        CMD_CANDIDATE_SELECT,
        true,
        &(-2i32).to_le_bytes(),
        ctx,
    );
    assert!(resp.is_none());
    assert_eq!(handler.last_select.load(Ordering::SeqCst), -2);
}

#[test]
fn candidate_select_sync_nonnegative_returns_ack() {
    let handler = Arc::new(RecordingHandler::default());
    let dyn_handler: Arc<dyn MessageHandler> = handler.clone();
    let ctx = ClientCtx { conn_id: 0, pid: 0 };

    let resp = dispatch_for_test(
        &dyn_handler,
        CMD_CANDIDATE_SELECT,
        false,
        &3i32.to_le_bytes(),
        ctx,
    )
    .expect("同步 select 应回响应");
    let hdr_arr: [u8; IpcHeader::SIZE] = resp[..IpcHeader::SIZE].try_into().unwrap();
    let cmd = IpcHeader::from_bytes(&hdr_arr).command;
    assert_eq!(cmd, CMD_ACK);
    assert_eq!(handler.last_select.load(Ordering::SeqCst), 3);
}

#[cfg(windows)]
#[test]
fn candidate_scroll_routed_async_silent() {
    let handler = Arc::new(RecordingHandler::default());
    let dyn_handler: Arc<dyn MessageHandler> = handler.clone();
    let ctx = ClientCtx { conn_id: 0, pid: 0 };

    let resp = dispatch_for_test(
        &dyn_handler,
        CMD_CANDIDATE_SCROLL,
        true,
        &(-120i32).to_le_bytes(),
        ctx,
    );
    assert!(resp.is_none());
    assert_eq!(handler.last_scroll.load(Ordering::SeqCst), -120);
}

#[cfg(windows)]
#[test]
fn key_event_notes_focus_for_host_render() {
    let pid = std::process::id();
    let suffix = format!("_srv_keyfocus_{}", pid);
    let mgr = HostRenderManager::new(&suffix, vec!["*".to_string()]);
    let handler: Arc<dyn MessageHandler> = Arc::new(RecordingHandler::default());
    let ctx = ClientCtx { conn_id: 7, pid };

    let _ = dispatch_command(&handler, CMD_KEY_EVENT, false, &[], ctx, Some(&mgr));
    mgr.setup(7, pid, 0).expect("setup 应成功");
    let target = mgr.active_target().expect("键事件应已刷新 active");
    assert_eq!(target.instance_id, 7);
}

#[cfg(windows)]
#[test]
fn host_render_request_returns_setup_payload() {
    let pid = std::process::id();
    let suffix = format!("_srv_setup_{}", pid);
    let mgr = HostRenderManager::new(&suffix, vec!["*".to_string()]);
    let handler: Arc<dyn MessageHandler> = Arc::new(RecordingHandler::default());
    let ctx = ClientCtx { conn_id: 1, pid };

    let resp = dispatch_command(
        &handler,
        CMD_HOST_RENDER_REQUEST,
        false,
        &[],
        ctx,
        Some(&mgr),
    )
    .expect("同步命令应有响应");

    let hdr_arr: [u8; IpcHeader::SIZE] = resp[..IpcHeader::SIZE].try_into().unwrap();
    let header = IpcHeader::from_bytes(&hdr_arr);
    let cmd = header.command;
    assert_eq!(cmd, CMD_HOST_RENDER_SETUP);
    let p = &resp[IpcHeader::SIZE..];
    assert_eq!(u32::from_le_bytes(p[0..4].try_into().unwrap()), 1);
    assert_eq!(
        u32::from_le_bytes(p[4..8].try_into().unwrap()),
        HOST_WINDOW_KIND_COUNT as u32
    );
}

#[cfg(windows)]
#[test]
fn host_render_request_not_whitelisted_returns_ack() {
    let pid = std::process::id();
    let suffix = format!("_srv_reject_{}", pid);
    let mgr = HostRenderManager::new(&suffix, vec!["notepad.exe".to_string()]);
    let handler: Arc<dyn MessageHandler> = Arc::new(RecordingHandler::default());
    let ctx = ClientCtx { conn_id: 1, pid };

    let resp = dispatch_command(
        &handler,
        CMD_HOST_RENDER_REQUEST,
        false,
        &[],
        ctx,
        Some(&mgr),
    )
    .expect("同步命令应有响应");

    let hdr_arr: [u8; IpcHeader::SIZE] = resp[..IpcHeader::SIZE].try_into().unwrap();
    let cmd = IpcHeader::from_bytes(&hdr_arr).command;
    assert_eq!(cmd, CMD_ACK);
}

#[test]
fn host_render_failed_routes_reason_to_handler() {
    let handler = Arc::new(RecordingHandler::default());
    let dyn_handler: Arc<dyn MessageHandler> = handler.clone();
    let ctx = ClientCtx { conn_id: 0, pid: 0 };
    let payload = 42u32.to_le_bytes();

    let resp = dispatch_for_test(&dyn_handler, CMD_HOST_RENDER_FAILED, true, &payload, ctx);
    assert!(resp.is_none());
    assert_eq!(handler.last_failed_reason.load(Ordering::SeqCst), 42);

    let short_resp = dispatch_for_test(&dyn_handler, CMD_HOST_RENDER_FAILED, true, &[1, 2], ctx);
    assert!(short_resp.is_none());
    assert_eq!(handler.last_failed_reason.load(Ordering::SeqCst), 0);
}

#[test]
fn test_bridge_pipe_name_uses_tiger_wind_prefix() {
    let dev = BridgeServer::new(
        BridgeConfig {
            suffix: "_dev".into(),
            request_timeout_ms: 1000,
        },
        Arc::new(RecordingHandler::default()),
    );
    assert!(dev.pipe_name().starts_with(r"\\.\pipe\tiger_wind_dev"));
    let rel = BridgeServer::new(
        BridgeConfig::default(),
        Arc::new(RecordingHandler::default()),
    );
    assert!(rel.pipe_name().starts_with(r"\\.\pipe\tiger_wind"));
}

#[test]
fn batch_events_rejects_deep_nesting_and_delivers_input_state_report() {
    use wind_ipc::protocol::{
        CMD_BATCH_EVENTS, CMD_BATCH_RESPONSE, CMD_INPUT_STATE_REPORT, InputStateReportPayload,
    };

    let handler = Arc::new(RecordingHandler::default());
    let dyn_handler: Arc<dyn MessageHandler> = handler.clone();
    let ctx = ClientCtx { conn_id: 0, pid: 0 };

    let mut nested = vec![0u8; 4];
    for _ in 0..4096 {
        let mut outer = Vec::with_capacity(4 + IpcHeader::SIZE + nested.len());
        outer.extend_from_slice(&1u16.to_le_bytes());
        outer.extend_from_slice(&0u16.to_le_bytes());
        outer.extend_from_slice(
            &IpcHeader::new(CMD_BATCH_EVENTS, nested.len() as u32).to_bytes(),
        );
        outer.extend_from_slice(&nested);
        nested = outer;
    }

    let report = InputStateReportPayload {
        pid: 7788,
        disabled: 1,
        reason: 3,
        input_scope_mask: 1u64 << 31,
    }
    .to_bytes();
    let mut batch = Vec::new();
    batch.extend_from_slice(&u16::MAX.to_le_bytes());
    batch.extend_from_slice(&0u16.to_le_bytes());
    batch.extend_from_slice(
        &IpcHeader::new_async(CMD_INPUT_STATE_REPORT, report.len() as u32).to_bytes(),
    );
    batch.extend_from_slice(&report);
    batch.extend_from_slice(&IpcHeader::new(CMD_BATCH_EVENTS, nested.len() as u32).to_bytes());
    batch.extend_from_slice(&nested);

    let resp = dispatch_for_test(&dyn_handler, CMD_BATCH_EVENTS, false, &batch, ctx)
        .expect("同步 batch 必须回 CMD_BATCH_RESPONSE");
    let hdr: [u8; IpcHeader::SIZE] = resp[..IpcHeader::SIZE].try_into().unwrap();
    let cmd = IpcHeader::from_bytes(&hdr).command;
    assert_eq!(cmd, CMD_BATCH_RESPONSE);
    assert_eq!(
        *handler.state_reports.lock().unwrap(),
        vec![(7788, true, 3, 1u64 << 31)]
    );
}
