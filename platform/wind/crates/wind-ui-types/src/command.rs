//! 正向协议：协调器 → 渲染端的 [`UiCommand`] 及翻页器 tag 常量。

use crate::candidate::{CandidateItem, PreeditView};
use crate::menu::{MenuAnchor, MenuItemSpec, MenuPointerEvent};
use crate::toast::{ToastKind, ToastPosition};
use crate::toolbar::ToolbarState;

/// 异步 Stage-2 神经精排帧的渲染回执令牌（协调器 → 渲染端 → 协调器 `UiEvent::RefinedRendered`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RefinedAckToken {
    pub session_id: u64,
    pub revision: u64,
}

/// UI 命令。
#[derive(Debug)]
pub enum UiCommand {
    /// 更新候选列表。
    UpdateCandidates {
        preedit: String,
        /// 编码区插入符位置：`preedit` 内的字节偏移（恒在字符边界）。
        preedit_caret: usize,
        /// 编码区由宿主自绘（`preedit_display = app_inline`）。
        preedit_host_owned: bool,
        /// 结构化预编辑与补码状态；`None` = 普通纯文本预编辑路径。
        preedit_view: Option<Box<PreeditView>>,
        /// 异步 Stage-2 神经精排渲染回执令牌。
        refined_ack: Option<RefinedAckToken>,
        /// 是否在「打字中」。
        composing: bool,
        /// 模式指示文本；空 = 不显示。
        mode_label: String,
        candidates: Vec<CandidateItem>,
        /// 键盘选中项（页内下标）。
        selected: usize,
        /// 鼠标悬停项（页内下标），-1 表示无。
        hover: i32,
        /// 当前页（1 起）。
        page: usize,
        /// 总页数。
        total_pages: usize,
        caret_x: i32,
        caret_y: i32,
        /// 光标高度（用于上翻时定位到光标上方）。
        caret_height: i32,
        /// 光标坐标是否有效。
        caret_valid: bool,
        /// 固定位置模式。
        fixed: bool,
        fixed_x: i32,
        fixed_y: i32,
    },
    /// 隐藏候选窗口。
    HideCandidates,
    /// 一次性通知 toast；duration_ms 后自动隐藏。
    ShowToast {
        text: String,
        position: ToastPosition,
        kind: ToastKind,
        duration_ms: u64,
        accent: Option<[u8; 4]>,
    },
    /// 更新 macOS 顶部状态栏图标状态（`CMD_MODE_STATUS`）。
    UpdateToolbar(ToolbarState),
    /// 清除 macOS 顶部状态栏状态。
    HideToolbar,
    /// 应用主题。
    SetTheme(Box<wind_theme::Resolved>),
    /// 候选布局方向（横排 / 竖排）。
    SetCandidateLayout { vertical: bool },
    /// 预编辑嵌入模式（true = 编码嵌入候选行首）。
    SetPreeditEmbedded(bool),
    /// 候选窗在光标上方时反转候选顺序。
    SetCandidateFlipWhenAbove(bool),
    /// 候选窗在光标上方时交换编码栏与候选栏位置。
    SetCandidateSwapWhenAbove(bool),
    /// 显示菜单（候选右键菜单 / 功能主菜单）。
    ShowCandidateMenu {
        items: Vec<MenuItemSpec>,
        anchor: MenuAnchor,
    },
    /// 转发键给打开的菜单（方向键/回车/ESC/空格）。
    MenuKey(u32),
    /// 隐藏菜单。
    HideMenu,
    /// 外部宿主（Linux addon）报上来的菜单指针事件，屏幕坐标。
    MenuPointer {
        event: MenuPointerEvent,
        x: i32,
        y: i32,
    },
    /// 外部宿主报告的工作区（左, 上, 右, 下，屏幕坐标）。
    SetWorkArea {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    },
    /// 写剪贴板。
    CopyToClipboard(String),
    /// 用资源管理器打开路径。
    OpenPath(String),
    /// 关闭 UI。
    Shutdown,
    /// 注入 host-render 管理器（Windows）。
    #[cfg(windows)]
    SetHostRender(HostRenderArc),
}

/// `HostRenderManager` 不派生 Debug，包一层使 UiCommand 可 derive Debug。
#[cfg(windows)]
pub struct HostRenderArc(pub std::sync::Arc<wind_bridge::host_render_windows::HostRenderManager>);

#[cfg(windows)]
impl std::fmt::Debug for HostRenderArc {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("HostRenderManager")
    }
}

/// 翻页器命中/悬停 tag（远高于候选下标，避免冲突）。
pub const HOVER_PAGE_PREV: i32 = 100_000;
pub const HOVER_PAGE_NEXT: i32 = 100_001;
