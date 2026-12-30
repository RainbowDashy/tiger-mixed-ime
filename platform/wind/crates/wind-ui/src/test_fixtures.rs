//! wind-ui 共享测试夹具（菜单/候选/帧捕获辅助）。

use crate::candidate_window::CandidateItem;
use crate::manager::{MenuCmd, MenuItemSpec, MenuKind};
#[cfg(ext_presenter)]
use crate::manager::{UiCommand, UiEvent};
#[cfg(ext_presenter)]
use std::sync::mpsc::Receiver;
#[cfg(ext_presenter)]
use std::sync::{Arc, Mutex};

pub(crate) fn cand(text: &str) -> CandidateItem {
    CandidateItem { text: text.to_string(), ..Default::default() }
}

pub(crate) fn menu_leaf(label: &str, cmd: MenuCmd) -> MenuItemSpec {
    MenuItemSpec::leaf(label, MenuKind::Command(cmd), true, false)
}

pub(crate) fn sample_menu_items() -> Vec<MenuItemSpec> {
    vec![
        menu_leaf("繁简切换", MenuCmd::ToggleS2t),
        MenuItemSpec::submenu(
            "主题",
            vec![
                menu_leaf("重新加载", MenuCmd::ReloadConfig),
                menu_leaf("打开配置目录", MenuCmd::OpenConfigDir),
            ],
        ),
    ]
}

#[cfg(ext_presenter)]
pub(crate) fn drain_event_debug(rx: &Receiver<UiEvent>) -> Vec<String> {
    rx.try_iter().map(|e| format!("{e:?}")).collect()
}

#[cfg(ext_presenter)]
pub(crate) fn update_candidates_cmd(preedit: &str, cands: &[&str]) -> UiCommand {
    UiCommand::UpdateCandidates {
        preedit: preedit.into(),
        preedit_caret: preedit.len(),
        preedit_host_owned: false,
        preedit_view: None,
        refined_ack: None,
        composing: !preedit.is_empty(),
        mode_label: String::new(),
        candidates: cands.iter().map(|s| cand(s)).collect(),
        selected: 0,
        hover: -1,
        page: 1,
        total_pages: 1,
        caret_x: 100,
        caret_y: 200,
        caret_height: 20,
        caret_valid: true,
        fixed: false,
        fixed_x: 0,
        fixed_y: 0,
    }
}

#[cfg(ext_presenter)]
pub(crate) struct CapSink(pub(crate) Arc<Mutex<Vec<Vec<u8>>>>);

#[cfg(ext_presenter)]
impl CapSink {
    pub(crate) fn new() -> Self {
        Self(Arc::new(Mutex::new(Vec::new())))
    }
    pub(crate) fn take_overlay_headers(&self) -> Vec<(u32, bool, i32, i32, u32, u32)> {
        let u = |f: &[u8], o: usize| u32::from_le_bytes(f[8 + o..12 + o].try_into().unwrap());
        std::mem::take(&mut *self.0.lock().unwrap())
            .iter()
            .map(|f| {
                (
                    u(f, 0),
                    u(f, 16) & wind_ipc::protocol::SharedRenderHeader::FLAG_VISIBLE != 0,
                    u(f, 24) as i32,
                    u(f, 28) as i32,
                    u(f, 8),
                    u(f, 12),
                )
            })
            .collect()
    }
}

#[cfg(ext_presenter)]
impl wind_bridge::HostRenderSink for CapSink {
    fn push_frame(&self, f: &[u8]) {
        self.0.lock().unwrap().push(f.to_vec());
    }
}


