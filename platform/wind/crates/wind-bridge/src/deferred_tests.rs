use super::*;
use std::sync::Mutex;

#[derive(Default)]
struct Recorder {
    calls: Mutex<Vec<String>>,
}

impl Recorder {
    fn got(&self, name: &str) -> bool {
        self.calls
            .lock()
            .unwrap()
            .iter()
            .any(|c| c == name || c.starts_with(&format!("{name}:")))
    }
}

impl MessageHandler for Recorder {
    fn handle_input_state_report(&self, _pid: u32, _dis: bool, _r: u8, _m: u64) {
        self.calls
            .lock()
            .unwrap()
            .push("input_state_report".to_string());
    }
    fn handle_ext(&self, kind: &str, _body: &[u8]) {
        self.calls.lock().unwrap().push(format!("ext:{kind}"));
    }
    fn handle_menu_pointer(&self, e: u32, b: u32, x: i32, y: i32) {
        self.calls
            .lock()
            .unwrap()
            .push(format!("menu_pointer:{e}:{b}:{x}:{y}"));
    }
    fn handle_client_disconnected(&self) {
        self.calls
            .lock()
            .unwrap()
            .push("client_disconnected".to_string());
    }

    fn handle_key_event(&self, _d: &KeyEventData) -> KeyAction {
        KeyAction::PassThrough
    }
    fn handle_focus_gained(&self, _d: &FocusData) -> Option<StatusUpdateData> {
        None
    }
    fn handle_focus_lost(&self, _t: u64, _r: wind_ipc::protocol::FocusLostReason) {}
    fn handle_ime_activated(&self, _t: u64) -> Option<StatusUpdateData> {
        None
    }
    fn handle_ime_deactivated(&self, _t: u64) {}
    fn handle_mode_notify(&self, _f: u32) {}
    fn handle_toggle_mode(&self) -> (Option<StatusUpdateData>, String) {
        (None, String::new())
    }
    fn handle_system_mode_switch(
        &self,
        _c: bool,
        _s: wind_ipc::protocol::ModeSwitchSource,
        _ctrl: bool,
    ) -> (Option<StatusUpdateData>, String) {
        (None, String::new())
    }
    fn handle_menu_command(&self, _c: &str) -> Option<StatusUpdateData> {
        None
    }
    fn handle_composition_terminated(&self) {}
    fn handle_caret_update(&self, _d: &CaretData) {}
    fn handle_focus_gained_caret(&self, _d: &CaretData) {}
    fn handle_caret_pending(&self) {}
    fn handle_caret_probe(&self, _d: &CaretData) {}
    fn handle_selection_changed(&self, _p: u16) {}
    fn handle_commit_request(&self, _d: &CommitRequestData) -> Option<CommitResultData> {
        None
    }
}

#[test]
fn forwards_side_effect_only_methods() {
    let rec = Arc::new(Recorder::default());
    let deferred = DeferredHandler::new();

    deferred.handle_input_state_report(1, true, 2, 3);
    assert!(rec.calls.lock().unwrap().is_empty(), "未就绪时不应触达内层");

    deferred.set_ready(rec.clone());
    deferred.handle_input_state_report(42, true, 1, 0xFF);
    deferred.handle_ext("menu.open", b"{}");
    deferred.handle_menu_pointer(2, 3, -4, 5);
    deferred.handle_client_disconnected();

    assert!(rec.got("input_state_report"));
    assert!(rec.got("ext:menu.open"));
    assert!(
        rec.calls
            .lock()
            .unwrap()
            .contains(&"menu_pointer:2:3:-4:5".to_string())
    );
    assert!(rec.got("client_disconnected"));
}
