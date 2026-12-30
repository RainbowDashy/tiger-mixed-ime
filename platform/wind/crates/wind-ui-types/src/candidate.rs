//! 候选词条数据。

/// 候选正文相对 `#1` 的差异字符区间（Unicode 标量 / UTF-32 下标，半开 `[char_start, char_end)`）。
/// 渲染端必须按 Unicode 标量值映射到显示串字节偏移，严禁按 UTF-16 码元切片（CJK Ext B–G 安全）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DiffCharRange {
    pub char_start: u32,
    pub char_end: u32,
}

/// 预编辑分段的视觉焦点/标注状态（对齐 2 态 Slot Magnifier：`Normal ↔ SlotFocus`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub enum PreeditSegFocus {
    #[default]
    None,
    /// `SlotFocus` 实心焦格：实心强调色边框 + 浅强调底色，展示 `字·码|`。
    SlotFocus,
    /// `SlotFocus` 原地改码草稿态：暖琥珀色边框 + 浅暖底色，展示 `✎ 码|` 或 `✎ |`。
    EditingRaw,
    /// 已被 `PinnedPatch` 钉死的字位。
    Pinned,
}

/// 结构化预编辑条中的单个编码段。
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PreeditSegView {
    pub display: String,
    /// 对应 `#1` 整句解码结果的汉字/表层文本（供 `SlotFocus` 放大镜展示整句中文上下文）。
    pub surface: String,
    /// 方案 A 稳态区不确定性等级（`> 0` 时绘制极淡点状下划线）。
    pub suspect_level: u8,
    pub focus_kind: PreeditSegFocus,
}

/// 结构化预编辑栏（含字位疑点/焦点装饰、状态胶囊、状态提示与轻量告警）。
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct PreeditView {
    pub segments: Vec<PreeditSegView>,
    /// 为 true 时表示当前处于 `AmendPhase::SlotFocus`，预编辑条切换为整句中文上下文 + 焦格放大镜。
    pub is_slot_focus: bool,
    /// 句尾状态胶囊文本（如 `"改字"`、`"改码"`、`"+s"`）。
    pub capsule: Option<String>,
    /// 极简状态提示（如 `"1-9选字 · ⌫改码 · Space上屏"`、`"敲字母补码 · 再⌫删字 · Esc还原"`、`"→ 改「X」"`）。
    pub status_hint: Option<String>,
    /// 轻量告警（如 `"无可补码字位"`、`"+x 无匹配"`、`"已满 4 码"`）。
    pub warning: Option<String>,
    /// 补码活跃 / 有告警 / 有已钉死补丁 / 有热接力提示时置 true：即使常规态为宿主内嵌编码
    /// （`preedit_host_owned`），候选窗仍强制展示结构化预编辑条，使焦格与提示跨三端一致可见。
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
