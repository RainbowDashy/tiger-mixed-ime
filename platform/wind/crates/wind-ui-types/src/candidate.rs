//! 候选词条数据。

/// 候选正文相对 `#1` 的差异字符区间（Unicode 标量 / UTF-32 下标，半开 `[char_start, char_end)`）。
/// 渲染端必须按 Unicode 标量值映射到显示串字节偏移，严禁按 UTF-16 码元切片（CJK Ext B–G 安全）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DiffCharRange {
    pub char_start: u32,
    pub char_end: u32,
}

/// 预编辑分段的视觉焦点/标注状态（对齐 `docs/AMEND.md` 与 `docs/SHELL_DESKTOP.md`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub enum PreeditSegFocus {
    #[default]
    None,
    /// `SlotEmpty` 方案 A 第 1 疑点：浅色虚线框。
    SoftSuspect,
    /// `LockedFocus` 实心锁格：实心强调色边框 + 浅强调底色。
    LockedSolid,
    /// `CapsuleAux1` / `CapsuleAux2Hold` 补码预览落点：柔和绿/成功态高亮。
    AmendPreview,
    /// 已被 `PinnedPatch` 钉死的字位。
    Pinned,
}

/// 结构化预编辑条中的单个编码段。
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PreeditSegView {
    pub display: String,
    /// 方案 A 稳态区不确定性等级（`> 0` 时绘制极淡点状下划线）。
    pub suspect_level: u8,
    pub focus_kind: PreeditSegFocus,
}

/// 结构化预编辑栏（含字位疑点/焦点装饰、句尾隔空补码胶囊、状态提示与轻量告警）。
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct PreeditView {
    pub segments: Vec<PreeditSegView>,
    /// 句尾补码胶囊文本（如 `"+补码 __"`、`"+补码 s_"`、`"+补码 s·b?"`、`"锁格 +s_"`）。
    pub capsule: Option<String>,
    /// 极简补码状态提示（如 `"选字钉死 · Space 上屏"`、`"已钉死 1 处"`）。
    pub status_hint: Option<String>,
    /// 补码轻量告警（如 `"无可补码字位"`、`"无匹配"`、`"已满 4 码"`）。
    pub warning: Option<String>,
    /// 补码活跃 / 有告警 / 有已钉死补丁时置 true：即使常规态为宿主内嵌编码（`preedit_host_owned`），
    /// 候选窗仍强制展示结构化预编辑条，使虚线框、锁格与胶囊跨三端一致可见。
    pub force_show_in_window: bool,
}

impl PreeditView {
    pub fn is_empty(&self) -> bool {
        self.segments.is_empty()
            && self.capsule.is_none()
            && self.status_hint.is_none()
            && self.warning.is_none()
    }
}

/// 候选词数据。
#[derive(Debug, Clone, Default)]
pub struct CandidateItem {
    pub text: String,
    pub code: String,
    /// 序号标签（如 "1" / "a"）；空则按位置自动用数字编号。
    pub label: String,
    /// 候选注释（编码后缀/短语提示等），非空时在候选词右侧以注释样式内联显示；空则不显示。
    pub comment: String,
    /// 为 true 时完全不渲染序号节点。
    pub no_index: bool,
    /// 第 0 层候选栏 Diff 高亮区间（相对 `#1` 的 Unicode 标量区间）；空 = 无高亮，零开销。
    pub diff_ranges: Vec<DiffCharRange>,
}
