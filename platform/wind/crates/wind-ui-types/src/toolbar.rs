//! 状态栏图标状态数据（macOS `CMD_MODE_STATUS` 推送用）。

/// 状态栏图标状态（由协调器推送）。
#[derive(Debug, Clone, PartialEq)]
pub struct ToolbarState {
    pub chinese_mode: bool,
    /// 有效显示标签：中文模式取方案标签（如 "虎"/"鹤"），英文小写为 "英"，大写锁定为 "A"。
    pub icon_label: String,
    pub caps_lock: bool,
    pub full_width: bool,
    pub chinese_punct: bool,
    /// 简入繁出当前是否启用。
    pub s2t_enabled: bool,
    /// 是否展示简繁状态。
    pub s2t_shown: bool,
    /// 当前打不出中文（密码框 / 系统级禁用）。
    pub input_blocked: bool,
}

impl Default for ToolbarState {
    fn default() -> Self {
        Self {
            chinese_mode: true,
            icon_label: "中".to_string(),
            caps_lock: false,
            full_width: false,
            chinese_punct: true,
            s2t_enabled: false,
            s2t_shown: false,
            input_blocked: false,
        }
    }
}
