# 桌面端原生外壳架构与交互规范（macOS / Windows / Linux）

> [!IMPORTANT]
> 本规范定义 `tiger-mixed-ime` 桌面端三平台共享外壳（macOS `wind_macos`、Windows `wind_tsf`、Linux `wind_linux`）的架构边界、按键路由矩阵、候选栏 Diff 高亮、2 态字位放大镜结构化预编辑 UI、异步神经精排反竞态握手与验收标准。
>
> 核心原则：
> 1. **纯安全 Rust 共享服务层**：`tiger-wind-service`、`wind-ui-types`、`wind-scene`、`wind-ui` 保持 `#![forbid(unsafe_code)]`（`wind-ui` 仅平台壳例外），业务逻辑集中在 `tiger-core` 与 `tiger-wind-service`，三端原生桥保持极薄。
> 2. **线协议零破坏**：`wind-ipc` 二进制线协议（`BinaryProtocol.h`、`DiagSnapshotHead` 布局）保持冻结与二进制向后兼容；所有结构化预编辑、Diff 区间与渲染回执均留在进程内 `wind-ui-types`（`UiCommand` / `UiEvent`）契约中，三端宿主无需变更线协议即可获得一致的视觉与交互升级。
> 3. **渲染路径分工明确**：Windows 与 macOS 共用进程内 `wind-scene` + `wind-ui` 候选渲染管线（支持 5 套静态内置主题与结构化预编辑 / Diff 高亮），Linux (`wind_linux`) 直接回归 Fcitx5 原生 `InputPanel` / `CandidateList` / `Menu` 呈现（通过 `TigerCoordinator::build_native_panel_data` 投影中文上下文与焦格标记，零自定义 Wayland/X11 面板与字体光栅栈）。

相关规范：
- 虎码编码层与方案 A 零冲突键位：[docs/DESIGN.md](DESIGN.md)
- 2 态字位放大镜 Smart Amend FSM：[docs/AMEND.md](AMEND.md)
- 双方案用户学习系统与 `LearningWriteGate`：[docs/LEARNING.md](LEARNING.md)

---

## 1. 桌面三端共享架构

```mermaid
flowchart LR
    subgraph Native["Native Platform Bridges (Thin)"]
        MAC["macOS: wind_macos (IMKit Swift)"]
        WIN["Windows: wind_tsf (TSF COM C++)"]
        LIN["Linux: wind_linux (Fcitx5 C++)"]
    end

    subgraph IPC["Frozen Binary IPC (wind-ipc / wind-bridge)"]
        REQ["Sync Request Channel (KeyEvent / Focus / Caret / Menu)"]
        PUSH["Async Push Channel (UpdateComposition / Commit / SHM Frame)"]
    end

    subgraph Service["tiger-wind-service (Rust)"]
        COORD["TigerCoordinator (key_map + CoordState + Render-Ack)"]
        HOST["tiger-core::AsyncEngineHost (Stage-1 Fast + Stage-2 Worker)"]
    end

    subgraph Render["In-Process UI Pipeline (Windows & macOS: wind-ui-types -> wind-scene -> wind-ui)"]
        TYPES["UiCommand / UiEvent (PreeditView, DiffCharRange, RefinedAckToken)"]
        SCENE["wind-scene (CandidateScene + View Layout/Paint)"]
        PRES["wind-ui (Win32 LayeredWindow / Win32 In-Band SHM / macOS POSIX SHM Forwarder)"]
    end

    Native <--> IPC
    IPC <--> COORD
    COORD <--> HOST
    COORD -->|"UiCommand::UpdateCandidates (Win/macOS)"| TYPES
    TYPES --> SCENE --> PRES
    PRES -->|"UiEvent::RefinedRendered / Select / Hover"| COORD
    PRES -.->|"SHM + Push Frame (macOS / Win In-Band)"| Native
    COORD -.->|"Fcitx5 Native InputPanel / CandidateList / Menu"| LIN
```

### 1.1 各层职责边界

| 层级 | Crate / 目录 | 职责与不变式 |
| :--- | :--- | :--- |
| **核心引擎** | `crates/tiger-core`、`crates/tiger-types` | 词图解码、2 态字位放大镜 FSM（`AmendPhase::{Normal, SlotFocus}`）、`diff_ranges` 计算、`AsyncEngineHost`（`process_key_fast` / `poll_refined_unacked` / `ack_refined`）。零平台耦合。 |
| **桌面协调器** | `platform/wind/crates/tiger-wind-service` | 统一 Windows VK 按键映射（`key_map.rs`）、多客户端会话路由、主/右键菜单、宿主内嵌组合同步（`encode_update_composition`）、结构化 `PreeditView` 与 `DiffCharRange` 投影、Linux `build_native_panel_data` 投影、Stage-2 异步精排渲染回执（`RefinedAckToken`）握手。 |
| **表现层协议** | `platform/wind/crates/wind-ui-types` | 纯数据进程内契约：`CandidateItem.diff_ranges`、`PreeditView` / `PreeditSegView` / `PreeditSegFocus`、`RefinedAckToken`、`UiCommand::UpdateCandidates`、`UiEvent::RefinedRendered`。零 IO、零 serde、零 `wind-ipc` 线协议改动。 |
| **场景排版与光栅化** | `platform/wind/crates/wind-scene` | 候选 Diff 对比度安全着色（`span_runs::candidate_diff_runs`）、结构化预编辑条（`structured_preedit_view`：稳态点状下划线 / `SlotFocus` 整句中文上下文与 `[字·码|]` 强调焦格 / `EditingRaw` 暖琥珀色 `[✎ 码|]` 原码草稿 / `Pinned` 柔和底色 / 锚点居中省略号窗口 / 状态胶囊与提示徽章）。 |
| **窗口呈现器** | `platform/wind/crates/wind-ui` | Windows `ui_thread`（LayeredWindow 与宿主带内 SHM 分流）、macOS `manager_macos.rs`（POSIX SHM + `CMD_HOST_RENDER_FRAME`）；负责在**真正完成渲染与推送后**回发 `UiEvent::RefinedRendered`。（Linux 端由 Fcitx5 原生 `InputPanel` / `CandidateList` 直接呈现，不经过 `wind-ui`。） |
| **平台原生桥** | `wind_tsf` / `wind_macos` / `wind_linux` | 按键采集与 VK/修饰位归一化、光标与宿主组合同步、接收候选位图/命中矩形（Win/macOS）或驱动 Fcitx5 原生候选面板与菜单（Linux）。空缓冲态严禁拦截宿主原生 `Tab` / 方向键 / 空格 / 回车 / Esc。 |

---

## 2. 跨平台按键路由矩阵

所有平台（macOS Carbon `keyCode`、Windows `WPARAM` VK、Linux X11/Wayland `keysym`）在原生桥中统一转换为 Windows VK + `MOD_*` 修饰位，由 `tiger-wind-service::key_map::map_key_down` 执行单一真相源裁决。

### 2.1 三态按键路由真值表

| 按键 | 空缓冲（`Idle`） | 正常预编辑（`Composing · Normal`） | 焦格精修态（`AmendPhase::SlotFocus`，含补码与 `SlotDraft` 改码） |
| :--- | :--- | :--- | :--- |
| **`Tab`** | **`PassThrough`**（严格放行宿主焦点切换/补全） | **`KeyAction::Tab`**（进入 `SlotFocus` 落 `#1` 疑点或句尾可编辑汉字） | **`KeyAction::Tab`**（洁净态跳下一词块；`+aux` 态钉死 `#1` 并跳下一焦格；有效草稿写回并跳下一词块） |
| **`Shift + Tab`** | **`PassThrough`** | **`KeyAction::ShiftTab`**（引擎内 `Normal` 态映射反向翻页 `PagePrev`） | **`KeyAction::ShiftTab`**（反向循环跳至上一词块起点） |
| **`←` (`VK_LEFT`)** | **`PassThrough`** | **`KeyAction::Left`**（进入 `SlotFocus` 聚焦最右 span） | **`KeyAction::Left`**（物理左移 1 字；清除未定辅码或草稿） |
| **`→` (`VK_RIGHT`)** | **`PassThrough`** | **`KeyAction::Right`**（若 `resume_next_span` 已武装则热接力跳入下一字位，否则句尾无操作） | **`KeyAction::Right`**（`+aux` 态钉死 `#1` 并回 `Normal` 武装热接力；有效草稿写回右移；洁净态右移 1 字或句尾退出回 `Normal`） |
| **`Shift + ←` / `Shift + →`** | **`PassThrough`** | **`KeyAction::ShiftLeft`**（进入 `SlotFocus` 落最右词块起点） / **`KeyAction::ShiftRight`**（热接力或无操作） | **`KeyAction::ShiftLeft`**（上一词块起点，左端停 `0`） / **`KeyAction::ShiftRight`**（下一词块起点；末词块提交 `+aux`/有效草稿并退出回 `Normal`） |
| **`↑` / `↓`** | **`PassThrough`** | **`MoveHighlight(-1 / +1)`**（窗口上翻反转时自动反向；跨页自动 `PagePrev`/`PageNext`） | **`MoveHighlight(-1 / +1)`**（仅移动视觉高亮便于浏览，**绝不改变 `Space` 整句上屏语义**） |
| **`Space`** | **`PassThrough`**（保留宿主空格语义） | 若 `selected > 0` 则 `SelectCandidate { index: selected + 1 }`；否则 **`KeyAction::Space`** | **恒为 `KeyAction::Space`**（WYSIWYG 立即**整句上屏**，即使 `selected > 0` 或经 `handle_commit_request` / 失焦提交触发亦不降级为单字选重） |
| **`[` / `]`** | 按标点表透传/直出 | `KeyAction::Char { ch }`（常规顶屏标点） | **`KeyAction::Char { ch: '[' \| ']' }`**（洁净 `SlotFocus` 下执行 1 字母精确切分边界左移/右移；`+aux` 态拒接提示） |
| **`1`–`9`** | **`PassThrough`** | `KeyAction::Char { ch }`（选整句或前段上屏） | `KeyAction::Char { ch }`（CJK 焦格/草稿下 `digit_pins_only = true`：**仅钉死替换单字或执行 `重切·↔` 不上屏**，回 `Normal` 并武装热接力；非 CJK 草稿作为字符录入） |
| **`-` / `=`**（主键盘，非小键盘） | **`PassThrough`** | `DualTrack` / `ReverseLookup` / `QuickSymbol` 走 `PagePrev` / `PageNext`；`VerbatimSpan` / `CapSpan` 走原字符 | **恒为 `PagePrev` / `PageNext`**（纯内存翻页当前字位/重切候选，即使仅 1 页亦静默消费，绝不触发标点顶屏） |
| **`PageUp` / `PageDown`** | **`PassThrough`** | `KeyAction::PagePrev` / `KeyAction::PageNext` | `KeyAction::PagePrev` / `KeyAction::PageNext` |
| **`a`–`z`** | 发起中文混输（`CapsLock` 开时透传） | 正常追加编码 | 洁净/补码焦格：精确过滤 `raw_code + aux`（满 4 码自动钉死回 `Normal`）；`SlotDraft` 改码态：精确录入原码（等长自动写回） |
| **`Backspace`** | `PassThrough`（仅向引擎记上屏后回滚计数） | 删句尾键（或撤销 `last_slot_auto_pin_undo` 最后 1 码辅码） | 依次弹出 `aux` → 进入隔离 `SlotDraft` 逐字母退格（`mx\|` → `m\|` → `\|`）→ 第 3 次 `⌫` 原子删除该 span 干净退回 `Normal` |
| **`Esc`** | **`PassThrough`** | 清空预编辑（或撤销刚闭合自动钉死补丁） | 退出 `SlotFocus` 回到 `Normal`（放弃未定辅码/草稿，保留更早已钉死补丁） |
| **`Enter`** | **`PassThrough`** | `KeyAction::Enter`（原样提交原始 ASCII，零写库） | `KeyAction::Enter`（清空补丁并原样提交原始 ASCII，零写库） |
| **`Home` / `End` / `Delete`** | **`PassThrough`** | `CommitAndPassThrough`（先安全提交再交还宿主） | `CommitAndPassThrough`（按 `Space` 整句语义安全提交再交还宿主） |
| **`Ctrl`/`Cmd`/`Alt` + 键** | **`PassThrough`**（不拦截宿主快捷键） | `CommitAndPassThrough`（先整句安全提交再交还宿主） | `CommitAndPassThrough`（按 `Space` 整句语义安全提交再交还宿主） |
| **裸修饰键 / `F1`–`F24`** | **`PassThrough`** | **`PassThrough`**（绝不清空或提交预编辑） | **`PassThrough`** |

### 2.2 三端原生桥按键对称性约束

1. **Windows (`wind_tsf/src/KeyEventSink.cpp`)**：
   - `OnTestKeyDown` 与 `OnKeyDown` 必须使用**完全对称**的 `hasInputSession` 吃键判据，杜绝 Chrome / Electron / QQ 等在 `OnTestKeyDown(*pfEaten = FALSE)` 后仍调用 `OnKeyDown` 的宿主产生 `test(FALSE) + down(TRUE)` 翻转或吞键。
   - 明确收口：`Backspace`、`Enter`、`Escape`、`CursorKey`（含 `Shift+←/→`）、`Tab`（含 `Shift+Tab`）、`PageKey`、`SelectKey` 在 `OnKeyDown` 中均受 `isInputKey = hasInputSession` 约束；`Space` 受 `hasInputSession || (isChineseMode && ShouldEatIdleSpace(...))` 约束（见 `SessionKeyPolicy.h` 与 `tests/session_key_policy_test.cpp`）。
2. **macOS (`wind_macos`)**：
   - `KeyHandler.swift` 中 `Tab` (`0x30 -> VK_TAB`) 与方向键 (`0x7B..0x7E -> VK_LEFT/RIGHT/DOWN/UP`) 列入 `isKeypadOrControlKeyCode`，跳过非 QWERTY 字符重映射并保留物理 `Shift` 修饰位（同时支持 `Shift+Tab`、`Shift+←`、`Shift+→`）。
   - `InputController.swift` 仅在服务端返回非 `PassThrough` 时返回 `true`；空缓冲收到 `PassThrough` 即交还宿主。
3. **Linux (`wind_linux`)**：
   - `KeyMap.cpp` 将 `ks::Tab` 与 XKB `Shift+Tab` 产出的 `ks::ISO_Left_Tab` 统一映射为 `vk::TAB`，且在 `alignModifiersForKeysym` 中保证 `ks::ISO_Left_Tab` 始终置位 `KEYMOD_SHIFT`（兼容部分不置 `Shift` 状态位的合成事件），确保 `Shift+Tab` 及 `Shift+←/→` 在 X11 / Wayland 均稳定触发对应 `KeyAction`。
   - `WindEngine.cpp` 仅在 `consumed == true` 时调用 `event.filterAndAccept()`，空缓冲严格透传。

---

## 3. 第 0 层：候选栏 Diff 高亮规范

### 3.1 协议投影

- `tiger_types::CandidateView::diff_ranges: Vec<TextDiffRange>`（`char_start..char_end`，Unicode 标量下标，已在 `apply_fast_phrases` 与 `apply_post_filters` 繁转后计算完成）由 `TigerCoordinator::build_candidate_items` 转为 `wind_ui_types::CandidateItem::diff_ranges: Vec<DiffCharRange>`（`u32` 标量区间）。
- `#1` 候选、前段上屏候选与 `SlotFocus` 单字/重切列表的 `diff_ranges` 为空，走零分配快路径。

### 3.2 `wind-scene` 安全着色与对比度规则

1. **UTF-32 标量安全映射（CJK Ext B–G 安全）**：
   - `span_runs::candidate_diff_runs` 按 Unicode 标量（`char`）逐字符映射 `DiffCharRange` 到显示副本 `display_text` 的 UTF-8 字节区间：
     - 同步感知 `visible_whitespace` 对 `\r\n -> ↵` 的双字符折叠；
     - 跳过 `text_styled` 中插入的 `pinyin_hint` 区间，只在正文字符上递增标量计数；
     - 对被宽度预算截断（末尾带 `…`）的候选自动裁剪并忽略省略号本身，绝不产生越界或切分多字节 UTF-8 边界的区间。
2. **主题自适应对比度**：
   - 优先取主题强调色 `accent_bar.bg_color` / 调色板 `accent`（兜底 `[0, 114, 214, 255]`），通过 `candidate_backdrop(views, state)` 合成候选正文背后的真实底色：
     - 若强调色与正文色相同或相对底色 WCAG 对比度 `< 3.0`，自动在亮底回落高对比深琥珀/深蓝（如 `[180, 72, 12, 255]`）、暗底回落高对比亮琥珀/亮青（如 `[255, 196, 92, 255]`），保证深浅主题及 `Normal` / `Selected` / `Hover` 三态均清晰可读。
   - 与 `pinyin_hint_runs` 按不重叠区间合并（`pinyin_hint` 优先保留注释色），在横排与竖排候选窗下均天然生效（macOS CoreText 多行路径通过 `ColorRun::slice` 逐行切片）。

---

## 4. 第 1–3 层：结构化预编辑栏与中文上下文放大镜渲染

### 4.1 `PreeditView` 数据模型（`wind-ui-types`）

```rust
pub enum PreeditSegFocus {
    None,
    /// SlotFocus 实心焦格：实心强调色边框 + 浅强调底色，展示 `字·码|`（纯码/英文展示 `码|`）
    SlotFocus,
    /// SlotFocus 原地改码草稿态：暖琥珀色边框 + 浅暖底色，展示 `✎ 码|` 或 `✎ |`
    EditingRaw,
    /// 已被 PinnedPatch 钉死的字位
    Pinned,
}

pub struct PreeditSegView {
    pub display: String,
    /// 对应 #1 整句解码结果的汉字/表层文本（供 SlotFocus 放大镜展示整句中文上下文）
    pub surface: String,
    /// 方案 A 稳态区不确定性等级（> 0 时绘制极淡暖色点状下划线）
    pub suspect_level: u8,
    pub focus_kind: PreeditSegFocus,
}

pub struct PreeditView {
    pub segments: Vec<PreeditSegView>,
    /// 为 true 时表示处于 AmendPhase::SlotFocus，预编辑条切换为整句中文上下文 + 焦格放大镜
    pub is_slot_focus: bool,
    /// 句尾状态胶囊文本（"改字" / "改码" / "+s"）
    pub capsule: Option<String>,
    /// 极简状态提示（"1-9选字 · ⌫改码 · Space上屏" / "敲字母补码 · 再⌫删字 · Esc还原" / "→ 改「X」"）
    pub status_hint: Option<String>,
    /// 轻量告警（"无可编辑字位" / "+x 无匹配" / "已满 4 码" / "无法移动切分边界" 等）
    pub warning: Option<String>,
    /// SlotFocus 活跃 / 有告警 / pinned_count > 0 / 有热接力提示时置 true，强制在候选窗顶部呈现
    pub force_show_in_window: bool,
}
```

`TigerCoordinator::build_preedit_view` 依据 `SessionSnapshot.amend_ui` 投影 `capsule` 与 `status_hint`：
- `AmendPhase::SlotFocus` + `editing_raw == true`：`capsule = "改码"`，`status_hint = "敲字母补码 · 再⌫删字 · Esc还原"`；
- `AmendPhase::SlotFocus` + `!aux_keys.is_empty()`：`capsule = "+{aux_keys}"`，`status_hint = "1-9选字 · ⌫改码 · Space上屏"`；
- `AmendPhase::SlotFocus`（洁净）：`capsule = "改字"`，`status_hint = "1-9选字 · ⌫改码 · Space上屏"`；
- `AmendPhase::Normal`：`capsule = None`；`status_hint` 按 `(resume_next_surface, pinned_count)` 依次生成 `"→ 改「{next}」 · 已钉死 {n} 处"`、`"→ 改「{next}」"` 或 `"已钉死 {n} 处"`。

### 4.2 三端渲染实现（Win/macOS `wind-scene` + Linux Fcitx5 `build_native_panel_data`）

1. **Windows / macOS（`wind-scene::candidate::structured_preedit_view`）**：
   - **`is_slot_focus == false`（`Normal` 态）**：按段绘制原始编码 `seg.display`，`Pinned` 段加柔和强调底色（`pinned_bg`），`None` 且 `suspect_level > 0` 绘制 `1.5px` 暖琥珀色点状下划线（`dotted_underline`）。
   - **`is_slot_focus == true`（`SlotFocus` 放大镜态）**：整行切换为**整句中文上下文**（非焦格展示 `seg.surface`，空则回落 `seg.display`；`seg_gap` 收紧至 `2px`）：
     - `PreeditSegFocus::SlotFocus`：高亮实心框（`accent` 文字 + `focus_bg` 浅底 + `1.5px` 实心 `accent` 边框），文本为 **`字·码|`**（当 `surface` 为空或与 `display` 相同如英文段时显示 **`码|`**）；
     - `PreeditSegFocus::EditingRaw`：暖琥珀色改码框（`amber_fg` 文字 + `amber_bg` 浅暖底 + `1.5px` 实心 `amber_fg` 边框），文本为 **`✎ 码|`**（空草稿显示 **`✎ |`**）；
     - `PreeditSegFocus::Pinned`：在中文 `surface` 外绘制柔和 `pinned_bg` 底色；
     - **超长句锚点居中省略**：当总宽超出 `seg_budget` 时，以活跃 `SlotFocus` / `EditingRaw` 段为锚点向两侧均衡展开并在裁剪端绘制 `…`，确保焦格与左右上下文始终完整可见。
   - **尾部芯片与提示**：依次渲染胶囊芯片（`EditingRaw` 取琥珀配色，其余取强调配色）、告警芯片（琥珀配色）及 `status_hint`（仅在不挤压正文段预算时展示）。
2. **Linux Fcitx5 原生面板（`TigerCoordinator::build_native_panel_data`）**：
   - 当 `pv.is_slot_focus == true` 时，直接将 Fcitx5 `NativePanelData.preedit` 拼装为整句中文上下文文本：
     - `SlotFocus` 段渲染为 **`[字·码|]`**（或 **`[码|]`**）；
     - `EditingRaw` 段渲染为 **`[✎ 码|]`**（空草稿渲染为 **`[✎ |]`**）；
     - `Pinned` 段渲染为 **`{ctx}✓`**；普通上下文段渲染为 `{ctx}`（空格分隔）。
   - 当 `Normal` 态但 `force_show_in_window == true`（存在已钉死补丁或热接力提示）时，保留原始编码并对 `Pinned` 段加 `✓` 标记（`{display}✓`）。
   - `aux_up` 拼装 `[mode_label]`、`[capsule]` 与 `⚠ {warning}`；`aux_down` 拼装 `status_hint` 与 `{page}/{total_pages}`。
3. **与 `preedit_host_owned`（宿主内嵌组合）的协同**：
   - 常规打字且未开启「显示编码栏」时，宿主内嵌显示组合文本（`preedit_host_owned = true`），候选窗不重复画编码条；
   - 一旦进入 `SlotFocus`、存在 `warning`、`pinned_count > 0` 或 `resume_next_surface` 非空，`PreeditView.force_show_in_window = true`，渲染端自动在候选窗顶部呈现结构化预编辑条，同时宿主侧组合文本照常经 `UpdateComposition`（UTF-16 偏移）同步；退出精修且无补丁/热接力后自动恢复隐藏。
   - 在 `SlotFocus` 下鼠标点选某单字/重切候选（`handle_candidate_select`）触发单字钉死（`committed.is_empty() && has_new_preedit`）时，若宿主组合文本变化，主动经 `push_composition_to_client` 刷新宿主组合串。

---

## 5. 异步神经精排反竞态与两阶段 Render-Ack 协议

### 5.1 适用范围与竞态根因

重构为 2 态 FSM 后，`SlotFocus` 本身在 `< 0.2 ms` 内同步完成、不再涉及异步状态提升；两阶段 Render-Ack 协议专注于保护**常规 `Normal` 态 `AsyncEngineHost` 后台 Stage-2 神经精排（`TGRNN03`）**的所见即所得（WYSIWYG）一致性：
- 后台工作线程在 `on_neural_refined` 完成 Stage-2 精排后，推送 `UiCommand::UpdateCandidates` 到 UI 线程并最终光栅化/SHM 上屏需要数毫秒；
- 若在后台回调中立即调用 `host.poll_refined()` 推进核心的已呈现态，而用户在窗口真正重绘前按下了 `2`/`3`、点击候选或继续键入新字母，核心看到的 Stage-2 列表就会与屏幕上仍显示的 Stage-1 列表产生错位误选。

### 5.2 两阶段 Render-Ack 握手协议

```mermaid
sequenceDiagram
    participant W as AsyncEngineHost Worker
    participant C as TigerCoordinator
    participant UI as wind-ui (LayeredWindow / Forwarder)
    participant H as TigerCore Session

    W->>C: on_neural_refined(sid, rev)
    C->>W: poll_refined_unacked(sid, rev-1)
    Note over H: Display NOT yet acknowledged;<br/>Session keeps Stage-1 displayed_candidates intact
    C->>C: staged_refined = Some((token, refined_snap, resync))<br/>keep Stage-1 last_snapshot & selected until ack
    C->>UI: UiCommand::UpdateCandidates { refined_ack: Some(token), .. }
    alt Newer key / click arrives before UI paints
        C->>C: clear staged_refined = None
        C->>W: process_key_fast(sid, next_key)
        Note over H: key_gen advances; stale ack becomes no-op;<br/>Stage-1 WYSIWYG selection stays consistent
    else UI paints & presents frame
        UI->>UI: render + show() / SHM write + push_frame()
        UI->>C: UiEvent::RefinedRendered(token)
        C->>W: ack_refined(token.session_id, token.revision)
        Note over C,H: Strict lock DAG (CoordState -> sessions -> entry.session)<br/>atomically promotes staged_refined & last_polled_gen
        C->>C: relocate selected by cand.text, clamp hover, resync if needed
    end
```

### 5.3 关键不变量

1. **队列合并安全（Coalescing）**：`wind-ui/src/manager.rs` 合并连续 `UpdateCandidates` 时直接丢弃较旧命令（含其过期 `refined_ack`），只渲染并回执最新命令携带的 `refined_ack`。
2. **仅真呈现才回执**：
   - Windows `manager.rs`：在 `try_host_render_candidates` 成功写帧，或未触发独占全屏拦截且 `candidate_window.show()` 真正上屏后发送 `UiEvent::RefinedRendered(token)`；若被独占全屏抑制或窗口因空内容隐藏，不发送虚假回执。
   - macOS `manager_macos.rs`：`push_frame_out` 返回 `bool`，仅当 `ensure_shm()` 成功写入并向 `HostRenderSink` 推送 `CMD_HOST_RENDER_FRAME` 后才回发 `UiEvent::RefinedRendered(token)`。
3. **原子提升与严格锁序**：`TigerCoordinator` 在 `CoordState.staged_refined` 中暂存未回执的 Stage-2 快照（`st.last_snapshot` 与 `st.selected` 停留在用户可见的 Stage-1 视图）。收到 `UiEvent::RefinedRendered(token)` 时，沿严格无环锁序 `CoordState -> sessions -> entry.session`（叶锁，绝不触碰 worker / `full_slot`）调用 `self.host.ack_refined(token.session_id, token.revision)`：仅当返回 `true`（`key_gen` 与 `revision` 均未推进）才将 `staged_refined` 原子提升为 `last_snapshot`（按原选中候选 `cand.text` 重定位 `selected`、钳制 `hover`、按需同步宿主组合并触发 `needs_resync` 重绘）；任何新按键、翻页、重置、失焦或会话切换均立即清空 `staged_refined`。

---

## 6. 候选栏右键 `Pin/Hide` 硬控菜单与词库扩展

候选栏硬控（`SQLite` v6 `candidate_overrides` + `.tigersync` v5 墓碑）通过共享的 `tiger_core::overrides_ui`（`CandidateOverrideTarget` / `OverrideMenuOp` / `plan_override_menu`）与 `AsyncEngineHost::execute_override_op` 完整接入桌面三端自绘右键菜单与快捷键派发（`TigerCoordinator::open_candidate_context_menu`、`UiEvent::MenuAction(MenuKind::Op(_))`、`UiEvent::CandidateOp`）：

| `CandidateOp` | 菜单文案 | `OverrideMenuOp` 映射与行为 |
| :--- | :--- | :--- |
| `MoveTop` | `置顶到第 1 位` | `OverrideMenuOp::PinAt(1)` → `pin_candidate_at(scheme, bare_code, surface, 1)`（仅对正常 `DualTrack` 完整候选提供，当前已置顶时带勾选态） |
| `PinAt(n)` | `固定到第 N 位` → `第 1..page_size 位` | `OverrideMenuOp::PinAt(n)` → `pin_candidate_at(scheme, bare_code, surface, n)`（校验 `1..=20`，命中当前位次时带勾选态） |
| `Reset` | 已固顶时显示 `取消固顶（第 N 位）`；未固顶时显示 `忘记「词」习惯` | 已固顶走 `OverrideMenuOp::Unpin`；未固顶走 `OverrideMenuOp::ForgetHabit` 清理简体规范、原字面及正增益单字习惯 |
| `Delete` | `MohuZrm` 多字词：`屏蔽「词」（全局）`；`Tiger` / `MohuZrm` 单字：`隐藏「词」`；无有效编码时：`忘记「词」习惯` | `MohuZrm` 多字词走 `OverrideMenuOp::HideGlobal`（通配 `*`）；`Tiger` 与 `MohuZrm` 单字走 `OverrideMenuOp::HideAtCode`（单码隐藏）；**均仅写 `Hide` 覆盖，不额外清空无关编码的精确 `Pin`/学习习惯**。唯一候选时在右键菜单内禁用以防误藏空列表 |
| `HideHere` | `仅在此编码下隐藏`（仅 `MohuZrm` 多字词且存在有效 `bare_code`） | `OverrideMenuOp::HideAtCode` → 单码 `hide_candidate(MohuZrm, Some(bare_code), surface)`，不触发全局 `*` 屏蔽 |

- **编码提取与状态安全**：打开右键菜单时在 `CoordState` 捕获冻结的 `CandidateOverrideTarget`（防止后台 Stage-2 重排移位误操作），从当前 `SessionSnapshot` + `CandidateView` 提取无前缀小写 ASCII `bare_code`（`1..=24` 字符，且经 `filter::traditional_to_simplified` 规范比对简繁一致）；处于 `AmendPhase::SlotFocus` 时仅保留「复制」，对空码/非 `DualTrack`/超长码优雅兜底、零 panic。
- **所见即所得即时刷新**：所有 `Pin` / `Unpin` / `Hide` / `Reset` 变更成功后立即调用 `host.snapshot(session_id)`（置顶到靠前页时同步翻回目标页），重置 `selected = 0`、`hover = -1` 并推送最新 `UiCommand::UpdateCandidates` 与操作提示 Toast。
- 主菜单「输入方案 / 扩展词库包 / 显示编码栏 / 候选窗主题」统一由 `build_self_drawn_main_menu` + `MenuKind::{to,from}_menu_id()` 驱动，保持三端自绘菜单、macOS IMK 系统菜单与 Linux Fcitx5 原生菜单（`wind_linux/include/Menu.h`）ID 严格同源。

---

## 7. 验收矩阵与回归门禁

1. **Rust 桌面测试与零告警门禁**：
   ```bash
   cargo test --manifest-path platform/wind/Cargo.toml \
     -p wind-ui-types -p wind-scene -p wind-ui -p wind-keys -p wind-ipc -p wind-bridge -p tiger-wind-service
   cargo clippy --manifest-path platform/wind/Cargo.toml \
     -p wind-ui-types -p wind-scene -p wind-ui -p wind-keys -p wind-ipc -p wind-bridge -p tiger-wind-service \
     --all-targets -- -D warnings
   ```
   - 专项断言：
     - 空缓冲 `Tab` / `Shift+Tab` / `←` / `→` / `Shift+←` / `Shift+→` / `↑` / `↓` / `Space` / `Enter` / `Esc` / `Home` / `End` / `1-9` / `-` / `=` 全部 `PassThrough`；
     - `Normal` 与 `SlotFocus` 全路由（含 `Space` 在 `SlotFocus` 且 `selected > 0` 时恒走整句上屏、`Shift+Tab`/`Shift+←`/`Shift+→` 词块导航、`[`/`]` 透传作边界微调、`-`/`=` 翻页不顶屏）；
     - 端到端 2 态字位放大镜（`PreeditView.is_slot_focus`、`PreeditSegFocus::{None, SlotFocus, EditingRaw, Pinned}`、Win/macOS `wind-scene` 中文上下文 `[字·码|]` / `[✎ m|]` / `[✎ |]` 与锚点省略、Linux `build_native_panel_data` 输出、`resume_next_surface` 热接力、`diff_ranges` 含 CJK Ext B–G 四字节字符）；
     - 两阶段 `poll_refined_unacked` → `UiCommand::UpdateCandidates(refined_ack)` → `UiEvent::RefinedRendered` → `ack_refined` 反竞态验证（含未回执时续打/预选 WYSIWYG 保护、过期回执无副作用、高亮按 `cand.text` 追踪与 `hover` 钳制）；
     - `wind-ipc` `diag_snapshot_head_layout_is_frozen` 零变更。
2. **原生 C++ 单测**：
   - Linux Fcitx5：`cmake -S platform/wind/wind_linux -B platform/wind/wind_linux/build-ci -DWIND_BUILD_ADDON=OFF && cmake --build platform/wind/wind_linux/build-ci --parallel && ctest --test-dir platform/wind/wind_linux/build-ci --output-on-failure`（含 `ISO_Left_Tab` 修饰位、`Menu.h` 规范 ID 同步与 `protocol_sync_test`）；
   - Windows TSF 无头策略测试：CMake `-DWIND_TSF_BUILD_DLL=OFF -DWIND_TSF_TESTS=ON` 编译运行 `session_key_policy_test` 与全部纯头文件策略单测。
