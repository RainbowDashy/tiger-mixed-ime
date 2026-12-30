# 桌面端原生外壳架构与交互规范（macOS / Windows / Linux）

> [!IMPORTANT]
> 本规范定义 `tiger-mixed-ime` 桌面端三平台共享外壳（macOS `wind_macos`、Windows `wind_tsf`、Linux `wind_linux`）的架构边界、按键路由矩阵、候选栏 Diff 高亮、结构化预编辑/隔空补码 UI、异步神经精排反竞态握手与验收标准。
>
> 核心原则：
> 1. **纯安全 Rust 共享服务层**：`tiger-wind-service`、`wind-ui-types`、`wind-scene`、`wind-ui` 保持 `#![forbid(unsafe_code)]`（`wind-ui` 仅平台壳例外），业务逻辑集中在 `tiger-core` 与 `tiger-wind-service`，三端原生桥保持极薄。
> 2. **线协议零破坏**：`wind-ipc` 二进制线协议（`BinaryProtocol.h`、`DiagSnapshotHead` 布局）保持冻结与二进制向后兼容；所有结构化预编辑、Diff 区间与渲染回执均留在进程内 `wind-ui-types`（`UiCommand` / `UiEvent`）契约中，三端宿主无需变更线协议即可获得一致的视觉与交互升级。
> 3. **渲染路径分工明确**：Windows 与 macOS 共用进程内 `wind-scene` + `wind-ui` 候选渲染管线（支持 5 套静态内置主题与结构化预编辑 / Diff 高亮），Linux (`wind_linux`) 直接回归 Fcitx5 原生 `InputPanel` / `CandidateList` / `Menu` 呈现（零自定义 Wayland/X11 面板与字体光栅栈）。

相关规范：
- 虎码编码层与方案 A 零冲突键位：[docs/DESIGN.md](DESIGN.md)
- 智能隔空补码与整句回改核心 FSM：[docs/AMEND.md](AMEND.md)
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
| **核心引擎** | `crates/tiger-core`、`crates/tiger-types` | 词图解码、`AmendState` FSM、`diff_ranges` 计算、`AsyncEngineHost`（`process_key_fast` / `poll_refined_unacked` / `ack_refined`）。零平台耦合。 |
| **桌面协调器** | `platform/wind/crates/tiger-wind-service` | 统一 Windows VK 按键映射（`key_map.rs`）、多客户端会话路由、主/右键菜单、宿主内嵌组合同步（`encode_update_composition`）、结构化 `PreeditView` 与 `DiffCharRange` 投影、异步精排渲染回执（`RefinedAckToken`）握手。 |
| **表现层协议** | `platform/wind/crates/wind-ui-types` | 纯数据进程内契约：`CandidateItem.diff_ranges`、`PreeditView` / `PreeditSegView` / `PreeditSegFocus`、`RefinedAckToken`、`UiCommand::UpdateCandidates`、`UiEvent::RefinedRendered`。零 IO、零 serde、零 `wind-ipc` 线协议改动。 |
| **场景排版与光栅化** | `platform/wind/crates/wind-scene` | 候选 Diff 对比度安全着色（`span_runs::candidate_diff_runs`）、`View` 虚线框与点状下划线绘制、结构化预编辑条（疑点预警 / 浅虚框 / 实心锁格 / 预览高亮 / 胶囊芯片 / 提示徽章）。 |
| **窗口呈现器** | `platform/wind/crates/wind-ui` | Windows `ui_thread`（LayeredWindow 与宿主带内 SHM 分流）、macOS `manager_macos.rs`（POSIX SHM + `CMD_HOST_RENDER_FRAME`）；负责在**真正完成渲染与推送后**回发 `UiEvent::RefinedRendered`。（Linux 端由 Fcitx5 原生 `InputPanel` / `CandidateList` 直接呈现，不经过 `wind-ui`。） |
| **平台原生桥** | `wind_tsf` / `wind_macos` / `wind_linux` | 按键采集与 VK/修饰位归一化、光标与宿主组合同步、接收候选位图/命中矩形（Win/macOS）或驱动 Fcitx5 原生候选面板与菜单（Linux）。空缓冲态严禁拦截宿主原生 `Tab` / 方向键 / 空格 / 回车 / Esc。 |

---

## 2. 跨平台按键路由矩阵

所有平台（macOS Carbon `keyCode`、Windows `WPARAM` VK、Linux X11/Wayland `keysym`）在原生桥中统一转换为 Windows VK + `MOD_*` 修饰位，由 `tiger-wind-service::key_map::map_key_down` 执行单一真相源裁决。

### 2.1 三态按键路由真值表

| 按键 | 空缓冲（`Idle`） | 正常预编辑（`Composing · Normal`） | 补码子态（`SlotEmpty` / `CapsuleAux1` / `CapsuleAux2Hold` / `LockedFocus`） |
| :--- | :--- | :--- | :--- |
| **`Tab`** | **`PassThrough`**（严格放行宿主焦点切换/补全） | **`KeyAction::Tab`**（进入 `SlotEmpty` 隔空补码槽） | **`KeyAction::Tab`**（空槽跳下一疑点并锁格；1 码胶囊钉死 `#1` 并开新槽） |
| **`Shift + Tab`** | **`PassThrough`** | **`KeyAction::PagePrev`**（反向翻页） | **`KeyAction::PagePrev`**（补码候选反向翻页） |
| **`←` (`VK_LEFT`)** | **`PassThrough`** | **`KeyAction::Left`**（进入 `LockedFocus` 锁定最右 span） | **`KeyAction::Left`**（物理左移或取消未定辅码并左移锁格） |
| **`→` (`VK_RIGHT`)** | **`PassThrough`** | **`KeyAction::Right`**（句尾无操作 / 消费） | **`KeyAction::Right`**（1 码胶囊钉死并走出胶囊回 `Normal`；锁格右移或回 `Normal`） |
| **`↑` / `↓`** | **`PassThrough`** | **`MoveHighlight(-1 / +1)`**（窗口上翻反转时自动反向；跨页自动 `PagePrev`/`PageNext`） | **`MoveHighlight(-1 / +1)`**（仅移动视觉高亮便于浏览，**绝不改变 `Space` 整句上屏语义**） |
| **`Space`** | **`PassThrough`**（保留宿主空格语义） | 若 `selected > 0` 则 `SelectCandidate { index: selected + 1 }`；否则 **`KeyAction::Space`** | **恒为 `KeyAction::Space`**（采纳当前有效预览立即**整句上屏**，即使 `selected > 0` 或经 `handle_commit_request` / 失焦提交触发亦不降级为单字选重） |
| **`1`–`9`** | **`PassThrough`** | `KeyAction::Char { ch }`（选整句或前段上屏） | `KeyAction::Char { ch }`（`digit_pins_only = true`：**仅钉死替换该字不上屏**，立即回 `Normal`） |
| **`-` / `=`**（主键盘，非小键盘） | **`PassThrough`** | `DualTrack` / `ReverseLookup` / `QuickSymbol` 走 `PagePrev` / `PageNext`；`VerbatimSpan` / `CapSpan` 走原字符 | **恒为 `PagePrev` / `PageNext`**（即使仅 1 页亦静默消费，绝不触发标点顶屏） |
| **`PageUp` / `PageDown`** | **`PassThrough`** | `KeyAction::PagePrev` / `KeyAction::PageNext` | `KeyAction::PagePrev` / `KeyAction::PageNext` |
| **`a`–`z`** | 发起中文混输（`CapsLock` 开时透传） | 正常追加编码 | 全局隔空补码（`aux1`/`aux2`）或锁格单字辅码过滤（含生僻字逃生舱） |
| **`Backspace`** | `PassThrough`（仅向引擎记上屏后回滚计数） | 删句尾键（或撤销 `last_closed_by_aux2` 第 2 码） | 退回上一步补码态 / 删除辅码 / 锁格空辅码时原子删除原始键区间 |
| **`Esc`** | **`PassThrough`** | 清空预编辑（或撤销刚闭合补丁） | 退出补码子态回到 `Normal`（保留更早已钉死补丁） |
| **`Enter`** | **`PassThrough`** | `KeyAction::Enter`（原样提交原始 ASCII，零写库） | `KeyAction::Enter`（清空补丁并原样提交原始 ASCII，零写库） |
| **`Ctrl`/`Cmd`/`Alt` + 键** | **`PassThrough`**（不拦截宿主快捷键） | `CommitAndPassThrough`（先整句安全提交再交还宿主） | `CommitAndPassThrough`（按 `Space` 整句语义安全提交当前有效预览再交还宿主） |
| **裸修饰键 / `F1`–`F24`** | **`PassThrough`** | **`PassThrough`**（绝不清空或提交预编辑） | **`PassThrough`** |

### 2.2 三端原生桥按键对称性约束

1. **Windows (`wind_tsf/src/KeyEventSink.cpp`)**：
   - `OnTestKeyDown` 与 `OnKeyDown` 必须使用**完全对称**的 `hasInputSession` 吃键判据，杜绝 Chrome / Electron / QQ 等在 `OnTestKeyDown(*pfEaten = FALSE)` 后仍调用 `OnKeyDown` 的宿主产生 `test(FALSE) + down(TRUE)` 翻转或吞键。
   - 明确收口：`Backspace`、`Enter`、`Escape`、`CursorKey`、`Tab`、`PageKey`、`SelectKey` 在 `OnKeyDown` 中均受 `isInputKey = hasInputSession` 约束；`Space` 受 `hasInputSession || (isChineseMode && ShouldEatIdleSpace(...))` 约束（见 `SessionKeyPolicy.h` 与 `tests/session_key_policy_test.cpp`）。
2. **macOS (`wind_macos`)**：
   - `KeyHandler.swift` 中 `Tab` (`0x30 -> VK_TAB`) 与方向键 (`0x7B..0x7E -> VK_LEFT/RIGHT/DOWN/UP`) 列入 `isKeypadOrControlKeyCode`，跳过非 QWERTY 字符重映射并保留物理 `Shift` 修饰位（支持 `Shift+Tab` 反向翻页）。
   - `InputController.swift` 仅在服务端返回非 `PassThrough` 时返回 `true`；空缓冲收到 `PassThrough` 即交还宿主。
3. **Linux (`wind_linux`)**：
   - `KeyMap.cpp` 将 `ks::Tab` 与 XKB `Shift+Tab` 产出的 `ks::ISO_Left_Tab` 统一映射为 `vk::TAB`，且在 `alignModifiersForKeysym` 中保证 `ks::ISO_Left_Tab` 始终置位 `KEYMOD_SHIFT`（兼容部分不置 `Shift` 状态位的合成事件），确保 `Shift+Tab` 在 X11 / Wayland 均稳定触发 `PagePrev`。
   - `WindEngine.cpp` 仅在 `consumed == true` 时调用 `event.filterAndAccept()`，空缓冲严格透传。

---

## 3. 第 0 层：候选栏 Diff 高亮规范

### 3.1 协议投影

- `tiger_types::CandidateView::diff_ranges: Vec<TextDiffRange>`（`char_start..char_end`，Unicode 标量下标，已在 `apply_fast_phrases` 与 `apply_post_filters` 繁转后计算完成）由 `TigerCoordinator::build_candidate_items` 转为 `wind_ui_types::CandidateItem::diff_ranges: Vec<DiffCharRange>`（`u32` 标量区间）。
- `#1` 候选、前段上屏候选与单字替换列表的 `diff_ranges` 为空，走零分配快路径。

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

## 4. 第 1–3 层：结构化预编辑栏与宿主组合协同

### 4.1 `PreeditView` 数据模型（`wind-ui-types`）

```rust
pub enum PreeditSegFocus {
    None,
    SoftSuspect,   // SlotEmpty 方案 A 第 1 疑点：浅色虚线框
    LockedSolid,   // LockedFocus 实心锁格：实心强调色边框 + 浅强调底色
    AmendPreview,  // CapsuleAux1 / CapsuleAux2Hold 预览落点：柔和绿/成功态底色
    Pinned,        // 已被 PinnedPatch 钉死的字位：柔和已确认底色/下划线
}

pub struct PreeditSegView {
    pub display: String,
    pub suspect_level: u8,         // > 0 时绘制极淡暖色点状下划线（稳态预警）
    pub focus_kind: PreeditSegFocus,
}

pub struct PreeditView {
    pub segments: Vec<PreeditSegView>,
    pub capsule: Option<String>,     // 例："+补码 __" / "+补码 s_" / "+补码 s·b?" / "锁格 +s_"
    pub status_hint: Option<String>, // 例："选字钉死 · Space 上屏" / "已钉死 1 处"
    pub warning: Option<String>,     // 例："无可补码字位" / "无匹配" / "已满 4 码"
    pub force_show_in_window: bool,  // 补码活跃/有告警/有已钉死补丁时强制在候选窗内呈现结构化编码条
}
```

### 4.2 视觉原语与渲染降级

- `wind-scene::view::View` 包含两个默认值为零开销的可选装饰字段：
  - `dashed_border: bool`（默认 `false`）：当 `border` 非空且为 `true` 时，用 `tiny-skia` `StrokeDash` 绘制 `4px / 2.5px` 虚线圆角矩形描边（`SoftSuspect`）。
  - `dotted_underline: Option<([u8; 4], f32)>`（默认 `None`）：在节点底缘绘制 `1.5dp` 宽、圆点间距均衡的点状下划线（`suspect_level > 0` 稳态预警）。
- **与 `preedit_host_owned`（宿主内嵌组合）的协同**：
  - 常规打字且用户未开启「显示编码栏」时，宿主内嵌显示组合文本（`preedit_host_owned = true`），候选窗不重复画编码条；
  - 一旦进入任何非 `Normal` 补码子态（`SlotEmpty` / `CapsuleAux1` / `CapsuleAux2Hold` / `LockedFocus`）、存在 `amend_ui.warning` 或 `pinned_count > 0` 时，`PreeditView.force_show_in_window = true`，渲染端自动在候选窗顶部呈现结构化预编辑条（含字位框选、句尾胶囊与状态提示），同时宿主侧组合文本照常通过 `UpdateComposition`（UTF-16 偏移）保持同步，解决原生宿主（TSF / IMKit / Fcitx5 `clientPreedit`）无法表达虚线框、胶囊芯片与双色预警的限制；退出补码且清空补丁后自动恢复隐藏。
  - 当开启 `show_preedit_in_window` 或宿主不支持内嵌预编辑（`host_inline_preedit = false`，如 XIM 应用）时，稳态预警点状下划线在正常打字期间也直接显示于候选窗结构化预编辑条中。
- **鼠标点选钉死同步**：在补码态鼠标点击某候选（`handle_candidate_select`）触发单字钉死（`committed.is_empty() && has_new_preedit`）时，若宿主内嵌组合文本发生变化，主动经 `push_server.push_to_active(&encode_update_composition(...))` 刷新宿主组合串。

---

## 5. 异步神经精排反竞态与渲染确认协议

### 5.1 竞态根因

在 `AsyncEngineHost` 异步精排下（尤其是 `MohuZrm` 多碰撞 `aux2` 的后台 `PendingAux2Resolve` 触发 Layer-2 `CapsuleAux2Hold` 降级保护时）：
- 若协调器在后台线程回调 `on_neural_refined` 中直接调用 `host.poll_refined()`，引擎会立即调用 `acknowledge_refined_display(revision)` 将该会话切入 `CapsuleAux2Hold` 态；
- 但此时 `UiCommand::UpdateCandidates` 仍在 `mpsc` 队列或 SHM 推送途中，用户屏幕上尚未看到确认提示；若用户此刻连续敲入后续新字（例如 `uiui<TAB>ac` 紧接 `de`），已被提前提升的 `CapsuleAux2Hold` 会错误拦截 `d`/`e`！

### 5.2 两阶段 Render-Ack 握手协议

```mermaid
sequenceDiagram
    participant W as AsyncEngineHost Worker
    participant C as TigerCoordinator
    participant UI as wind-ui (LayeredWindow / Forwarder)
    participant H as TigerCore Session

    W->>C: on_neural_refined(sid, rev)
    C->>W: poll_refined_unacked(sid, rev-1)
    Note over H: Display NOT yet acknowledged;<br/>deferred Layer-2 hold stays unpromoted
    C->>C: staged_refined = Some((token, refined_snap, resync))<br/>keep Stage-1 last_snapshot until RefinedRendered acks
    C->>UI: UiCommand::UpdateCandidates { refined_ack: Some(token), .. }
    alt Newer key arrives before UI paints
        C->>C: clear staged_refined = None
        C->>W: process_key_fast(sid, next_key)
        Note over H: key_gen advances; stale ack becomes no-op;<br/>continuation keys NOT wrongly rejected
    else UI paints & presents frame
        UI->>UI: render + show() / SHM write + push_frame()
        UI->>C: UiEvent::RefinedRendered(token)
        C->>C: verify & promote staged_refined under lock; drop lock
        C->>W: ack_refined(token.session_id, token.revision)
        Note over H: Leaf-lock verifies key_gen & revision,<br/>promotes display state & advances last_polled_gen
    end
```

### 5.3 关键不变量

1. **队列合并安全（Coalescing）**：`wind-ui/src/manager.rs` 合并连续 `UpdateCandidates` 时直接丢弃较旧命令（含其过期 `refined_ack`），只渲染并回执最新命令携带的 `refined_ack`。
2. **仅真呈现才回执**：
   - Windows `manager.rs`：在 `try_host_render_candidates` 成功写帧，或未触发独占全屏拦截且 `candidate_window.show()` 真正上屏后发送 `UiEvent::RefinedRendered(token)`；若被独占全屏抑制或窗口因空内容隐藏，不发送虚假回执。
   - macOS `manager_macos.rs`：`push_frame_out` 返回 `bool`，仅当 `ensure_shm()` 成功写入并向 `HostRenderSink` 推送 `CMD_HOST_RENDER_FRAME` 后才回发 `UiEvent::RefinedRendered(token)`。
3. **单槽暂存与无锁嵌套**：`TigerCoordinator` 在 `CoordState.staged_refined` 中暂存未回执的 Stage-2 快照（`st.last_snapshot` 与 `st.selected` 保持在用户已看到的 Stage-1 视图，杜绝未回执前的点击/回车/翻页分叉）；收到 `UiEvent::RefinedRendered(token)` 后在 `CoordState` 锁内比对并提升 `staged_refined`（按原选中候选的 `cand.text` 重定位 `selected` 并钳制 `hover`），**先释放 `CoordState` 锁再调用 `self.host.ack_refined(session_id, revision)`**，严守 `AsyncEngineHost` 叶锁不变式；任何新按键、翻页、重置、焦点丢失或会话切换均清空 `staged_refined`，且 `ack_refined` 内部二次校验 `key_gen == delivered_gen && session.revision() == revision`。

---

## 6. 候选栏右键 `Pin/Hide` 硬控菜单与词库扩展

Wave 3 候选栏硬控（`SQLite` v6 `candidate_overrides` + `.tigersync` v5 墓碑）通过共享的 `tiger_core::overrides_ui`（`CandidateOverrideTarget` / `OverrideMenuOp` / `plan_override_menu`）与 `AsyncEngineHost::execute_override_op` 完整接入桌面三端自绘右键菜单与快捷键派发（`TigerCoordinator::open_candidate_context_menu`、`UiEvent::MenuAction(MenuKind::Op(_))`、`UiEvent::CandidateOp`）：

| `CandidateOp` | 菜单文案 | `OverrideMenuOp` 映射与行为 |
| :--- | :--- | :--- |
| `MoveTop` | `置顶到第 1 位` | `OverrideMenuOp::PinAt(1)` → `pin_candidate_at(scheme, bare_code, surface, 1)`（仅对正常 `DualTrack` 完整候选提供，当前已置顶时带勾选态） |
| `PinAt(n)` | `固定到第 N 位` → `第 1..page_size 位` | `OverrideMenuOp::PinAt(n)` → `pin_candidate_at(scheme, bare_code, surface, n)`（校验 `1..=20`，命中当前位次时带勾选态） |
| `Reset` | 已固顶时显示 `取消固顶（第 N 位）`；未固顶时显示 `忘记「词」习惯` | 已固顶走 `OverrideMenuOp::Unpin`；未固顶走 `OverrideMenuOp::ForgetHabit` 清理简体规范、原字面及正增益单字习惯 |
| `Delete` | `MohuZrm` 多字词：`屏蔽「词」（全局）`；`Tiger` / `MohuZrm` 单字：`隐藏「词」`；无有效编码时：`忘记「词」习惯` | `MohuZrm` 多字词走 `OverrideMenuOp::HideGlobal`（通配 `*`）；`Tiger` 与 `MohuZrm` 单字走 `OverrideMenuOp::HideAtCode`（单码隐藏）；**均仅写 `Hide` 覆盖，不额外清空无关编码的精确 `Pin`/学习习惯**。唯一候选时在右键菜单内禁用以防误藏空列表 |
| `HideHere` | `仅在此编码下隐藏`（仅 `MohuZrm` 多字词且存在有效 `bare_code`） | `OverrideMenuOp::HideAtCode` → 单码 `hide_candidate(MohuZrm, Some(bare_code), surface)`，不触发全局 `*` 屏蔽 |

- **编码提取与状态安全**：打开右键菜单时在 `CoordState` 捕获冻结的 `CandidateOverrideTarget`（防止后台 Stage-2 重排移位误操作），从当前 `SessionSnapshot` + `CandidateView` 提取无前缀小写 ASCII `bare_code`（`1..=24` 字符，且经过 `filter::traditional_to_simplified` 规范比对简繁一致）；处于隔空补码态（`AmendPhase != Normal`）时仅保留「复制」，对空码/非 `DualTrack`/超长码优雅兜底、零 panic。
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
     - 空缓冲 `Tab` / `←` / `→` / `↑` / `↓` / `Space` / `Enter` / `Esc` / `1-9` / `-` / `=` 全部 `PassThrough`；
     - 预编辑正常态与补码态全路由（含 `Space` 在补码态 `selected > 0` 时仍走整句上屏、`Shift+Tab` 反向翻页、`-`/`=` 补码态不顶屏）；
     - 端到端隔空补码（`Tab -> aux1 -> Space` / `Tab -> aux1 -> aux2 -> Space`、`Left` 锁格选字、`diff_ranges` 投影含 CJK Ext B–G 四字节字符、`PreeditView` 胶囊与告警投影）；
     - 两阶段 `poll_refined_unacked` -> `UiCommand::UpdateCandidates(refined_ack)` -> `UiEvent::RefinedRendered` -> `ack_refined` 反竞态验证（含未回执时续打不被误拦截、未回执预选保护、过期回执无副作用、高亮按 `cand.text` 追踪与 `hover` 钳制）；
     - `wind-scene` Diff 着色与结构化预编辑渲染单测、`wind-ipc` `diag_snapshot_head_layout_is_frozen` 零变更。
2. **原生 C++ 单测**：
   - Linux Fcitx5：`cmake -S platform/wind/wind_linux -B platform/wind/wind_linux/build-ci -DWIND_BUILD_ADDON=OFF && cmake --build platform/wind/wind_linux/build-ci --parallel && ctest --test-dir platform/wind/wind_linux/build-ci --output-on-failure`（含 `ISO_Left_Tab` 修饰位、`Menu.h` 规范 ID 同步与 `protocol_sync_test`）；
   - Windows TSF 无头策略测试：CMake `-DWIND_TSF_BUILD_DLL=OFF -DWIND_TSF_TESTS=ON` 编译运行 `session_key_policy_test` 与全部纯头文件策略单测。
