//! 菜单协议：候选词条操作、功能主菜单命令与菜单项规格。
//!
//! `MenuKind::to_menu_id`/`from_menu_id` 是稳定 id 空间的双向映射（macOS `.app`
//! 经 `NSMenuItem.tag` 往返）。

/// [`CandidateOp::PinAt`] 的 N 上限（菜单子项「第 1 位」…「第 20 位」）。
pub const PIN_AT_MAX: u8 = 20;

/// [`CandidateOp::PinAt`] 的菜单 id：`PIN_AT_ID_BASE + N`，即 20..=39 对应 N=1..=20。
const PIN_AT_ID_BASE: i32 = 19;

/// 候选词条操作（右键菜单）；复制由 UI 侧直接处理，不在此列。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CandidateOp {
    /// 置顶。
    MoveTop,
    /// 前移。
    MoveUp,
    /// 后移。
    MoveDown,
    /// 删除 / 屏蔽。
    Delete,
    /// 在此编码下隐藏。
    HideHere,
    /// 恢复默认。
    Reset,
    /// 固定到第 N 位（1..=[`PIN_AT_MAX`]）。
    PinAt(u8),
    /// 常用/生僻互切。
    ToggleCommon,
}

/// 功能主菜单命令。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MenuCmd {
    /// 切到英文模式。
    SchemaEnglish,
    /// 选择第 N 个输入方案 / 切换选项。
    SchemaSelect(usize),
    /// 简繁转换开关。
    ToggleS2t,
    /// 选择第 N 个主题。
    ThemeSelect(usize),
    /// 重载配置。
    ReloadConfig,
    /// 打开用户数据目录。
    OpenConfigDir,
    /// 重启服务进程。
    RestartService,
}

/// 菜单项的动作类型（右键候选菜单 + 功能主菜单共用）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MenuKind {
    /// 词条操作（置顶/移动/删除/恢复）。
    Op(CandidateOp),
    /// 复制候选文本。
    Copy,
    /// 功能主菜单命令。
    Command(MenuCmd),
    /// 子菜单父项。
    Submenu,
    /// 分隔线（不可点击）。
    Separator,
    /// 纯展示文本行（不可点击）。
    Label,
}

impl MenuKind {
    /// 稳定菜单 id（macOS `.app` 写进 `NSMenuItem.tag` 往返）。
    pub fn to_menu_id(self) -> i32 {
        match self {
            MenuKind::Separator | MenuKind::Submenu | MenuKind::Label => 0,
            MenuKind::Copy => 1,
            MenuKind::Op(op) => match op {
                CandidateOp::MoveTop => 10,
                CandidateOp::MoveUp => 11,
                CandidateOp::MoveDown => 12,
                CandidateOp::Delete => 13,
                CandidateOp::Reset => 14,
                CandidateOp::ToggleCommon => 15,
                CandidateOp::HideHere => 16,
                CandidateOp::PinAt(n) => PIN_AT_ID_BASE + n as i32,
            },
            MenuKind::Command(cmd) => match cmd {
                MenuCmd::SchemaEnglish => 100,
                MenuCmd::ToggleS2t => 103,
                MenuCmd::ReloadConfig => 105,
                MenuCmd::RestartService => 106,
                MenuCmd::OpenConfigDir => 107,
                MenuCmd::SchemaSelect(i) => 1000 + i as i32,
                MenuCmd::ThemeSelect(i) => 2000 + i as i32,
            },
        }
    }

    /// 由回传的菜单 id 还原动作；未知 id / 不可点击项返回 None。
    pub fn from_menu_id(id: i32) -> Option<MenuKind> {
        let cmd = match id {
            1 => return Some(MenuKind::Copy),
            10 => return Some(MenuKind::Op(CandidateOp::MoveTop)),
            11 => return Some(MenuKind::Op(CandidateOp::MoveUp)),
            12 => return Some(MenuKind::Op(CandidateOp::MoveDown)),
            13 => return Some(MenuKind::Op(CandidateOp::Delete)),
            14 => return Some(MenuKind::Op(CandidateOp::Reset)),
            15 => return Some(MenuKind::Op(CandidateOp::ToggleCommon)),
            16 => return Some(MenuKind::Op(CandidateOp::HideHere)),
            20..=39 => {
                return Some(MenuKind::Op(CandidateOp::PinAt(
                    (id - PIN_AT_ID_BASE) as u8,
                )));
            }
            100 => MenuCmd::SchemaEnglish,
            103 => MenuCmd::ToggleS2t,
            105 => MenuCmd::ReloadConfig,
            106 => MenuCmd::RestartService,
            107 => MenuCmd::OpenConfigDir,
            1000..=1999 => MenuCmd::SchemaSelect((id - 1000) as usize),
            2000..=2999 => MenuCmd::ThemeSelect((id - 2000) as usize),
            _ => return None,
        };
        Some(MenuKind::Command(cmd))
    }
}

/// 菜单相对锚点的展开方向。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MenuPlacement {
    Below,
    Above,
    Side,
}

/// 菜单锚点：屏幕坐标矩形 + 展开方向。
#[derive(Debug, Clone, Copy)]
pub struct MenuAnchor {
    pub x: i32,
    pub y: i32,
    pub right: i32,
    pub bottom: i32,
    pub placement: MenuPlacement,
}

impl MenuAnchor {
    pub fn at_point(x: i32, y: i32) -> Self {
        Self {
            x,
            y,
            right: x,
            bottom: y,
            placement: MenuPlacement::Below,
        }
    }

    pub fn above_rect(x: i32, y: i32, bottom: i32) -> Self {
        Self {
            x,
            y,
            right: x,
            bottom,
            placement: MenuPlacement::Above,
        }
    }

    pub fn beside_rect(x: i32, y: i32, right: i32, bottom: i32) -> Self {
        Self {
            x,
            y,
            right,
            bottom,
            placement: MenuPlacement::Side,
        }
    }
}

/// 外部宿主报上来的菜单指针事件。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MenuPointerEvent {
    Move,
    LeftPress,
    RightPress,
    OtherPress,
}

/// 菜单项规格（由协调器构建）。支持勾选态与子菜单。
#[derive(Debug, Clone, PartialEq)]
pub struct MenuItemSpec {
    pub label: String,
    pub kind: MenuKind,
    pub enabled: bool,
    pub checked: bool,
    pub children: Vec<MenuItemSpec>,
}

impl MenuItemSpec {
    pub fn leaf(label: impl Into<String>, kind: MenuKind, enabled: bool, checked: bool) -> Self {
        Self {
            label: label.into(),
            kind,
            enabled,
            checked,
            children: Vec::new(),
        }
    }

    pub fn separator() -> Self {
        Self {
            label: String::new(),
            kind: MenuKind::Separator,
            enabled: false,
            checked: false,
            children: Vec::new(),
        }
    }

    pub fn label(text: impl Into<String>) -> Self {
        Self {
            label: text.into(),
            kind: MenuKind::Label,
            enabled: false,
            checked: false,
            children: Vec::new(),
        }
    }

    pub fn submenu(label: impl Into<String>, children: Vec<MenuItemSpec>) -> Self {
        Self {
            label: label.into(),
            kind: MenuKind::Submenu,
            enabled: true,
            checked: false,
            children,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn candidate_op_id_roundtrip() {
        for op in [
            CandidateOp::MoveTop,
            CandidateOp::MoveUp,
            CandidateOp::MoveDown,
            CandidateOp::Delete,
            CandidateOp::HideHere,
            CandidateOp::Reset,
            CandidateOp::ToggleCommon,
        ]
        .into_iter()
        .chain((1..=PIN_AT_MAX).map(CandidateOp::PinAt))
        {
            let kind = MenuKind::Op(op);
            assert_eq!(MenuKind::from_menu_id(kind.to_menu_id()), Some(kind));
        }
    }

    #[test]
    fn pin_at_id_range() {
        assert_eq!(MenuKind::Op(CandidateOp::PinAt(1)).to_menu_id(), 20);
        assert_eq!(
            MenuKind::Op(CandidateOp::PinAt(PIN_AT_MAX)).to_menu_id(),
            39
        );
        assert_eq!(MenuKind::from_menu_id(19), None);
        assert_eq!(MenuKind::from_menu_id(40), None);
        assert_eq!(MenuKind::Op(CandidateOp::PinAt(0)).to_menu_id(), 19);
    }

    #[test]
    fn menu_cmd_id_roundtrip() {
        for cmd in [
            MenuCmd::SchemaEnglish,
            MenuCmd::SchemaSelect(0),
            MenuCmd::SchemaSelect(5),
            MenuCmd::ToggleS2t,
            MenuCmd::ThemeSelect(2),
            MenuCmd::ReloadConfig,
            MenuCmd::OpenConfigDir,
            MenuCmd::RestartService,
        ] {
            let kind = MenuKind::Command(cmd);
            assert_eq!(MenuKind::from_menu_id(kind.to_menu_id()), Some(kind));
        }
    }
}
