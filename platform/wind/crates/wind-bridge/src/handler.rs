//! MessageHandler trait：处理上游命令的接口。

use wind_ipc::protocol::KeyPayload;

pub use wind_ipc::protocol::FocusLostReason;
pub use wind_ipc::protocol::ModeSwitchSource;

/// 按键事件数据
#[derive(Debug, Clone)]
pub struct KeyEventData {
    pub key_code: u32,
    pub scan_code: u32,
    pub modifiers: u32,
    pub event_type: u8,
    pub toggles: u8,
    pub event_seq: u16,
    pub prev_char: u16,
    pub seq_char: u16,
}

impl From<&KeyPayload> for KeyEventData {
    fn from(p: &KeyPayload) -> Self {
        Self {
            key_code: p.key_code,
            scan_code: p.scan_code,
            modifiers: p.modifiers,
            event_type: p.event_type,
            toggles: p.toggles,
            event_seq: p.event_seq,
            prev_char: p.prev_char,
            seq_char: p.seq_char,
        }
    }
}

/// 状态更新数据
#[derive(Debug, Clone, Default)]
pub struct StatusUpdateData {
    pub chinese_mode: bool,
    pub full_width: bool,
    pub chinese_punct: bool,
    pub toolbar_visible: bool,
    pub caps_lock: bool,
    pub soft_keyboard: bool,
    pub soft_keyboard_keys: bool,
    pub hotkey_session: bool,
    pub icon_label: String,
    pub key_down_hotkeys: Vec<u32>,
    pub key_up_hotkeys: Vec<u32>,
}

/// 提交请求数据（barrier 机制）
#[derive(Debug, Clone)]
pub struct CommitRequestData {
    pub barrier_seq: u16,
    pub trigger_key: u16,
    pub modifiers: u32,
    pub input_buffer: String,
}

/// 提交结果数据（barrier 机制）
#[derive(Debug, Clone)]
pub struct CommitResultData {
    pub barrier_seq: u16,
    pub text: String,
    pub new_composition: String,
    pub mode_changed: bool,
    pub chinese_mode: bool,
}

/// 宿主 composition 的默认占位内容：一个空格。跨语言约定，两侧取值必须一致。
pub const COMPOSITION_PLACEHOLDER: &str = " ";

/// 按键事件结果类型
#[derive(Debug, Clone)]
pub enum KeyAction {
    /// 插入文本
    InsertText {
        text: String,
        new_composition: Option<String>,
        mode_changed: bool,
        chinese_mode: bool,
        has_new_composition: bool,
    },
    /// 更新组合
    UpdateComposition { text: String, caret_pos: u32 },
    /// 清除组合
    ClearComposition,
    /// 透传给系统
    PassThrough,
    /// 状态更新（携带完整状态含 iconLabel）
    StatusUpdate(StatusUpdateData),
    /// 消费但不处理
    Consumed,
}

impl KeyAction {
    /// 非 app_inline（候选窗自行显示 preedit）时，应用侧组合串替换为单个占位字符、光标置前。
    pub fn with_composition_placeholder(self, placeholder: &str) -> KeyAction {
        match self {
            KeyAction::UpdateComposition { text, .. } if !text.is_empty() => {
                KeyAction::UpdateComposition {
                    text: placeholder.to_string(),
                    caret_pos: 0,
                }
            }
            KeyAction::InsertText {
                text,
                new_composition: Some(c),
                mode_changed,
                chinese_mode,
                has_new_composition,
            } if !c.is_empty() => KeyAction::InsertText {
                text,
                new_composition: Some(placeholder.to_string()),
                mode_changed,
                chinese_mode,
                has_new_composition,
            },
            other => other,
        }
    }
}

/// 焦点数据（`Debug` 手写：`window_title` 只输出字符数，不泄露原文）
#[derive(Clone)]
pub struct FocusData {
    pub x: i32,
    pub y: i32,
    pub height: i32,
    pub composition_start_x: i32,
    pub composition_start_y: i32,
    pub client_token: u64,
    pub input_scope_mask: u64,
    pub disabled: bool,
    pub reason: u8,
    pub caret_source: i32,
    pub bundle_id: String,
    pub window_class: String,
    pub window_title: String,
}

impl std::fmt::Debug for FocusData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FocusData")
            .field("x", &self.x)
            .field("y", &self.y)
            .field("height", &self.height)
            .field("composition_start_x", &self.composition_start_x)
            .field("composition_start_y", &self.composition_start_y)
            .field("client_token", &self.client_token)
            .field("input_scope_mask", &self.input_scope_mask)
            .field("disabled", &self.disabled)
            .field("reason", &self.reason)
            .field("caret_source", &self.caret_source)
            .field("bundle_id", &self.bundle_id)
            .field("window_class", &self.window_class)
            .field("window_title_len", &self.window_title.chars().count())
            .finish()
    }
}

/// 光标位置数据
#[derive(Debug, Clone, Copy)]
pub struct CaretData {
    pub x: i32,
    pub y: i32,
    pub height: i32,
    pub composition_start_x: i32,
    pub composition_start_y: i32,
    pub source: i32,
    pub composition_rect: Option<(i32, i32, i32, i32)>,
}

/// MessageHandler trait：协调器实现此接口处理各种事件
pub trait MessageHandler: Send + Sync {
    fn handle_key_event(&self, data: &KeyEventData) -> KeyAction;

    fn preedit_uses_placeholder(&self) -> bool {
        false
    }

    fn handle_key_event_policed(&self, data: &KeyEventData) -> KeyAction {
        let action = self.handle_key_event(data);
        if self.preedit_uses_placeholder() {
            action.with_composition_placeholder(COMPOSITION_PLACEHOLDER)
        } else {
            action
        }
    }

    fn handle_client_disconnected(&self) {}

    fn handle_menu_pointer(&self, _event: u32, _button: u32, _x: i32, _y: i32) {}

    fn handle_focus_gained(&self, data: &FocusData) -> Option<StatusUpdateData>;

    fn handle_focus_lost(&self, client_token: u64, reason: FocusLostReason);

    fn handle_ime_activated(&self, client_token: u64) -> Option<StatusUpdateData>;

    fn handle_ime_deactivated(&self, client_token: u64);

    fn handle_mode_notify(&self, flags: u32);

    fn handle_toggle_mode(&self) -> (Option<StatusUpdateData>, String);

    fn handle_system_mode_switch(
        &self,
        chinese_mode: bool,
        source: ModeSwitchSource,
        ctrl_held: bool,
    ) -> (Option<StatusUpdateData>, String);

    fn handle_menu_command(&self, command: &str) -> Option<StatusUpdateData>;

    fn handle_composition_terminated(&self);

    fn handle_caret_update(&self, data: &CaretData);

    fn handle_focus_gained_caret(&self, data: &CaretData);

    fn handle_caret_pending(&self);

    fn handle_caret_probe(&self, data: &CaretData);

    fn handle_selection_changed(&self, prev_char: u16);

    fn handle_commit_request(&self, data: &CommitRequestData) -> Option<CommitResultData>;

    fn handle_host_render_failed(&self, _reason: u32) {}

    fn handle_show_context_menu(&self, _x: i32, _y: i32) {}

    fn handle_candidate_select(&self, _page_local_index: i32) {}

    fn handle_candidate_scroll(&self, _delta: i32) {}

    fn handle_candidate_hover(&self, _page_local_index: i32) {}

    fn handle_ext(&self, kind: &str, _body: &[u8]) {
        tracing::debug!("未处理的扩展消息 kind={kind}");
    }

    fn query_menu_encoded(&self, _simplified: bool) -> Vec<u8> {
        Vec::new()
    }

    fn handle_menu_action_id(&self, _id: i32) {}

    fn get_current_mode(
        &self,
        _client_token: u64,
        _window_class: &str,
        _window_title: &str,
    ) -> (bool, bool, bool) {
        (true, false, true)
    }

    fn handle_input_state_report(&self, _pid: u32, _disabled: bool, _reason: u8, _mask: u64) {}
}

#[cfg(test)]
#[path = "handler_placeholder_tests.rs"]
mod placeholder_tests;

#[cfg(test)]
mod focus_data_debug_tests {
    use super::FocusData;

    #[test]
    fn debug_output_never_contains_the_window_title() {
        let d = FocusData {
            x: 0,
            y: 0,
            height: 0,
            composition_start_x: 0,
            composition_start_y: 0,
            client_token: 1,
            input_scope_mask: 0,
            disabled: false,
            reason: 0,
            caret_source: 0,
            bundle_id: String::new(),
            window_class: "Chrome_WidgetWin_1".into(),
            window_title: "机密文件 - 网页".into(),
        };
        let s = format!("{d:?}");
        assert!(!s.contains("机密"), "{s}");
        assert!(s.contains("window_title_len: 9"), "{s}");
        assert!(s.contains("Chrome_WidgetWin_1"), "类名照常输出");
    }
}
