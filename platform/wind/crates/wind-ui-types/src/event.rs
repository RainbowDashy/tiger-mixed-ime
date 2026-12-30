//! 反向协议：渲染端 → 协调器的 [`UiEvent`]（鼠标交互 / 系统通知）。

use crate::command::RefinedAckToken;
use crate::menu::{CandidateOp, MenuAnchor, MenuKind};

/// UI → 协调器的反向事件（鼠标交互 / 状态回执）。
#[derive(Debug, Clone)]
pub enum UiEvent {
    /// 点击选中当前页内第 N 个候选（0 起）。
    CandidateSelect(usize),
    /// 滚轮翻页：>0 下一页，<0 上一页。
    Page(i32),
    /// 点击翻页箭头。
    PageClick(i32),
    /// 悬停到页内候选下标（-1 表示离开）。
    Hover(i32),
    /// 候选词条操作（页内下标 + 动作）。
    CandidateOp { op: CandidateOp, page_local: usize },
    /// 右键候选请求弹出菜单（页内下标 + 屏幕坐标）。
    RequestCandidateMenu { page_local: usize, x: i32, y: i32 },
    /// 请求功能主菜单（候选窗空白右键）。
    RequestMainMenu(MenuAnchor),
    /// 菜单项激活（携带动作）。
    MenuAction(MenuKind),
    /// 关闭菜单（点击菜单外 / ESC / 右键）。
    MenuClose,
    /// 系统「浅色/深色模式」已切换。
    SystemThemeChanged,
    /// 候选项排列当前是否被反转（`flip_when_above` 生效）。
    CandidateFlipped(bool),
    /// 渲染端已实际绘制并呈现一条携带 `refined_ack` 的 `UpdateCandidates`。
    RefinedRendered(RefinedAckToken),
}
