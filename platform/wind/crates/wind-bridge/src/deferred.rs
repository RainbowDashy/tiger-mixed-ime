//! 延迟处理器：启动时返回安全默认值，就绪后切换到真实处理器。

use crate::handler::*;
use std::sync::{Arc, RwLock};
use tracing::info;

pub struct DeferredHandler {
    inner: RwLock<Option<Arc<dyn MessageHandler>>>,
}

impl DeferredHandler {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: RwLock::new(None),
        })
    }

    pub fn set_ready(&self, handler: Arc<dyn MessageHandler>) {
        info!("DeferredHandler: switching to real handler");
        *self.inner.write().unwrap() = Some(handler);
    }

    pub fn is_ready(&self) -> bool {
        self.inner.read().unwrap().is_some()
    }

    fn with_handler<F, R>(&self, default: R, f: F) -> R
    where
        F: FnOnce(&dyn MessageHandler) -> R,
    {
        let guard = self.inner.read().unwrap();
        match guard.as_ref() {
            Some(handler) => f(handler.as_ref()),
            None => default,
        }
    }
}

impl MessageHandler for DeferredHandler {
    fn handle_key_event(&self, data: &KeyEventData) -> KeyAction {
        self.with_handler(KeyAction::PassThrough, |h| h.handle_key_event(data))
    }

    fn handle_key_event_policed(&self, data: &KeyEventData) -> KeyAction {
        self.with_handler(KeyAction::PassThrough, |h| h.handle_key_event_policed(data))
    }

    fn preedit_uses_placeholder(&self) -> bool {
        self.with_handler(false, |h| h.preedit_uses_placeholder())
    }

    fn handle_focus_gained(&self, data: &FocusData) -> Option<StatusUpdateData> {
        self.with_handler(None, |h| h.handle_focus_gained(data))
    }

    fn handle_focus_lost(&self, client_token: u64, reason: wind_ipc::protocol::FocusLostReason) {
        self.with_handler((), |h| h.handle_focus_lost(client_token, reason))
    }

    fn handle_show_context_menu(&self, x: i32, y: i32) {
        self.with_handler((), |h| h.handle_show_context_menu(x, y))
    }

    fn query_menu_encoded(&self, simplified: bool) -> Vec<u8> {
        self.with_handler(Vec::new(), |h| h.query_menu_encoded(simplified))
    }

    fn handle_menu_action_id(&self, id: i32) {
        self.with_handler((), |h| h.handle_menu_action_id(id))
    }

    fn handle_candidate_select(&self, page_local_index: i32) {
        self.with_handler((), |h| h.handle_candidate_select(page_local_index))
    }

    fn handle_candidate_scroll(&self, delta: i32) {
        self.with_handler((), |h| h.handle_candidate_scroll(delta))
    }

    fn handle_candidate_hover(&self, page_local_index: i32) {
        self.with_handler((), |h| h.handle_candidate_hover(page_local_index))
    }

    fn handle_ext(&self, kind: &str, body: &[u8]) {
        self.with_handler((), |h| h.handle_ext(kind, body))
    }

    fn handle_menu_pointer(&self, event: u32, button: u32, x: i32, y: i32) {
        self.with_handler((), |h| h.handle_menu_pointer(event, button, x, y))
    }

    fn handle_client_disconnected(&self) {
        self.with_handler((), |h| h.handle_client_disconnected())
    }

    fn handle_ime_activated(&self, client_token: u64) -> Option<StatusUpdateData> {
        self.with_handler(None, |h| h.handle_ime_activated(client_token))
    }

    fn handle_ime_deactivated(&self, client_token: u64) {
        self.with_handler((), |h| h.handle_ime_deactivated(client_token))
    }

    fn handle_mode_notify(&self, flags: u32) {
        self.with_handler((), |h| h.handle_mode_notify(flags))
    }

    fn handle_toggle_mode(&self) -> (Option<StatusUpdateData>, String) {
        self.with_handler((None, String::new()), |h| h.handle_toggle_mode())
    }

    fn handle_system_mode_switch(
        &self,
        chinese_mode: bool,
        source: wind_ipc::protocol::ModeSwitchSource,
        ctrl_held: bool,
    ) -> (Option<StatusUpdateData>, String) {
        self.with_handler((None, String::new()), |h| {
            h.handle_system_mode_switch(chinese_mode, source, ctrl_held)
        })
    }

    fn handle_menu_command(&self, command: &str) -> Option<StatusUpdateData> {
        self.with_handler(None, |h| h.handle_menu_command(command))
    }

    fn handle_composition_terminated(&self) {
        self.with_handler((), |h| h.handle_composition_terminated())
    }

    fn handle_caret_update(&self, data: &CaretData) {
        self.with_handler((), |h| h.handle_caret_update(data))
    }

    fn handle_focus_gained_caret(&self, data: &CaretData) {
        self.with_handler((), |h| h.handle_focus_gained_caret(data))
    }

    fn handle_caret_probe(&self, data: &CaretData) {
        self.with_handler((), |h| h.handle_caret_probe(data))
    }

    fn handle_caret_pending(&self) {
        self.with_handler((), |h| h.handle_caret_pending())
    }

    fn handle_selection_changed(&self, prev_char: u16) {
        self.with_handler((), |h| h.handle_selection_changed(prev_char))
    }

    fn handle_commit_request(&self, data: &CommitRequestData) -> Option<CommitResultData> {
        self.with_handler(None, |h| h.handle_commit_request(data))
    }

    fn handle_host_render_failed(&self, reason: u32) {
        self.with_handler((), |h| h.handle_host_render_failed(reason))
    }

    fn get_current_mode(
        &self,
        client_token: u64,
        window_class: &str,
        window_title: &str,
    ) -> (bool, bool, bool) {
        self.with_handler((true, false, true), |h| {
            h.get_current_mode(client_token, window_class, window_title)
        })
    }

    fn handle_input_state_report(&self, pid: u32, disabled: bool, reason: u8, mask: u64) {
        self.with_handler((), |h| {
            h.handle_input_state_report(pid, disabled, reason, mask)
        })
    }
}

#[cfg(test)]
#[path = "deferred_tests.rs"]
mod tests;
