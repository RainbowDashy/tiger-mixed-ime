# Android 原生外壳接入规范（`wind-android` + `wind_android`）

> [!IMPORTANT]
> 本规范定义 `tiger-mixed-ime` 安卓端原生外壳（`platform/wind/crates/wind-android/` UniFFI 桥接层 + `platform/wind/wind_android/` Kotlin 视图与服务层）对 **2 态字位放大镜 Smart Amend（`Normal ↔ SlotFocus`）**、**恒定条高句中改字编辑器 `State.SENTENCE_EDITOR`**、**Hex 5·5 蜂巢键盘原生手势**、**候选栏 Diff 高亮**、**外接物理键盘透传**、**Stage-2 异步精排防竞态协议**与 **`Pin/Hide` 候选长按硬控菜单** 的完整交互与工程契约。
>
> 相关核心规范：
> - 2 态字位放大镜算法、FSM 与学习闭环：[docs/AMEND.md](AMEND.md)
> - 虎码编码层与方案 A 零冲突键位：[docs/DESIGN.md](DESIGN.md)
> - 用户学习架构与 `LearningWriteGate`：[docs/LEARNING.md](LEARNING.md)

---

## 1. 移动端触屏场景与核心设计原则

手机触屏键盘与桌面实体键盘在握持姿势、命中面积与输入路径上存在显著差异，Android 外壳在严格复用 `tiger-core` 2 态 `Normal ↔ SlotFocus` 状态机（零核心分叉）的前提下做四项原生适配：

1. **恒定条高句中改字编辑器（`BarView.State.SENTENCE_EDITOR`）**：进入 `SlotFocus` 时，条区在**严格不改变总高 `BarView.TOTAL_DP`**（零键盘跳动、零宿主页面 reflow）的前提下切换为两行编辑器——顶行大汉字瓦片条 `SentenceTileStripView`（每字宽 `>= 28dp`，一点即跳）+ 底行横向单字/重切候选条 `editorCandidateBar`，同时天然解决 `ui.android.inline_preedit = true`（`barPreeditDp == 0`）下缺少独立预编辑行导致无法点选字位的问题。
2. **停靠条连改与右手单手人体工学**：`SentenceEditorController` 维护 `dockedEditorStrip` 停靠状态——选定某字回到 `Normal` 后保留大字瓦片停靠于最新整句候选之上，支持 1 点连改下一字或直接点 `#1` 上屏；一旦在 `Normal` 态续打新字/退格/点 `×` 立即自动收起，零粘性误触。右手单手模式下，瓦片、候选、`✓`/`×` 操作钮与「改字」芯片整体对齐右拇指侧。
3. **Hex 5·5 蜂巢键盘原生直觉手势**：全网格双向水平滑动经 `HexSwipeMachine` 实时步进光标/字位游标（组码态直接唤起 `State.SENTENCE_EDITOR` 左右扫字，空闲态移动宿主文本光标），`[空格]` 上滑 `"amend_jump"` 一滑直跳 `#1` 疑点/下一词块，右侧独立 `[⌫]` 完整保留全部 `BackspaceGesture` 能力。
4. **主线程 Looper 异步防竞态与外接物理键盘统一**：Stage-2 神经精排通过 **`poll_refined_unacked` + 渲染前 `ack_refined` + 按文本稳定选词** 三层协议杜绝 Looper 投递竞态；外接键盘的 `Tab` / `Shift+Tab` / `←` / `Shift+←` / `→` / `Shift+→` / `Esc` 在组码态走统一 `SlotFocus` 导航，空预编辑态严格透传交还 Android 宿主应用。

---

## 2. 移动端四层交互与视图规范

### 2.1 第 0 层：候选栏 Diff 高亮（Unicode Codepoint → UTF-16 安全映射）

- **数据来源**：`tiger-core` 在后处理（繁转、`pangu_spacing`、`FastPhrase`）完成后为 `#2..#N` 整句候选计算 `CandidateView.diff_ranges: Vec<TextDiffRange>`（基于 Unicode 标量值 `char` 索引，跳过 `#1`、前段部分候选、以及 `FastPhrase`/`QuickSymbol`/`PinyinLookup` 候选）。
- **跨 FFI 透传**：`wind-android` 在 `CandidateWindow` 中透传 `diff_ranges: Vec<Vec<TextDiffRange>>`（`char_start: u32`, `char_end: u32`），并在 Rust 侧完成长度钳制校验。
- **UTF-16 安全切片（严禁代理对截断）**：Kotlin `String` 内部为 UTF-16 编码，CJK Ext B–G 生僻字（如 `𠀀` U+20000、`𠮷` U+20BB7）与 Emoji 占 2 个 UTF-16 码元。`CandidateText.codePointRangeToUtf16(text, charStart, charEnd)` 严格使用 `Character.codePointAt` + `Character.charCount` 单趟线性步进换算 UTF-16 区间，保证永不在代理对中间切分、越界安全钳制。
- **视觉渲染**：`CandidateBarView`（横排/竖排）与 `ExpandedCandidatesWindow` 共用 `CandidateText.ROLE_DIFF`：对差异字使用 `Palette.current.accentText` + 加粗 + 细下划线强调，测量宽度同步使用加粗画笔，默认作用于索引 `1..=4`（`#2..#5`）。

### 2.2 `BarView` 恒定条高三态与 `State.SENTENCE_EDITOR`

`BarView` 在唯一恒定高度 `BarView.TOTAL_DP = barPreeditDp + barMainRowDp` 内通过 `FrameLayout` 堆叠三种互斥视图态：**`State.TOOLBAR`**、**`State.CANDIDATES`** 与 **`State.SENTENCE_EDITOR`**（候选全览展开时主行让位给 `TOOLBAR`）：

1. **`SentenceEditorLayout` 高度划分（严格零高度跳动）**
   - `SentenceEditorLayout.rowHeightsDp(totalDp)` 将恒定 `TOTAL_DP` 按 **`~48.5% / ~51.5%`** 切分为上行 `editorTopRow`（`SentenceTileStripView` + 告警徽章 + `✓`/`×`）与下行单行横向候选条 `editorCandidateBar`，确保 `topDp + bottomDp == totalDp`：
     - `69dp`（smart 竖屏）→ `33dp + 36dp`
     - `54dp`（smart + `inline_preedit = true`）→ `26dp + 28dp`
     - `57dp`（horizontal）→ `28dp + 29dp`
     - `42dp`（horizontal + `inline_preedit = true`）→ `20dp + 22dp`
   - **自动修复 `ui.android.inline_preedit = true`（`barPreeditDp == 0`）**：常规 `State.CANDIDATES` 下，`BarView` 隐藏 `preeditRow` 并将紧凑「改字」芯片折叠进 `candidateLine` 末端；一旦触发改字进入 `SlotFocus`，`BarView` 直接切入 `State.SENTENCE_EDITOR`，复用整块 `TOTAL_DP` 空间展开大汉字瓦片条与单字候选条，使内联预编辑用户无需切回独立编码行即可完整使用句中改字。
2. **`SentenceTileStripView` 大汉字瓦片条**
   - 横向可滚动、单字瓦片最小宽度 `28dp`（焦格放大镜最小宽度 `28dp × 1.45`、内边距 `8dp`），自动将活跃焦格滚入可视居中区；点按任意瓦片直接回调 `onSegmentTapped(spanIndex)` → `WindCore::focus_amend_span(spanIndex)`（O(1) 一步切焦）。
   - 瓦片文字由 `AmendUiPresenter.tileLabel(segment, ui)` 驱动，四种 `PreeditFocusKind` 视觉定义如下：

| `PreeditFocusKind` | 瓦片展示（`SentenceTileStripView`） | 常规预编辑条（`PreeditStripView`） | 交互行为 |
| :--- | :--- | :--- | :--- |
| `NONE`（`suspectLevel == 0`） | 中文 `surface`（空则退回 `display`），浅键帽底 + 细描边 | 常规编码串（如 `wf`） | 轻点直接 `focusAmendSpan(spanIndex)` 切入该字 `SlotFocus` |
| `NONE`（`suspectLevel >= 1`） | 同上 + 瓦片底缘 `1.5dp` 虚线强调下划线 | 编码下方 `1.5dp` 虚线强调下划线 | 余光预警稳态低置信字位，轻点直达修改 |
| `SLOT_FOCUS` | 放大实心强调药丸（`accent` 底 + `accentText` 描边 + `onAccent` 粗体），展示 **`字·码\|`**（纯码/英文显 `码\|`） | 实心强调描边 + `accentSoft` 底，展示 `字·码\|` | 敲 `a-z` 补码过滤；点底行单字/`重切·↔` 钉死；按 `⌫` 进原码草稿 |
| `EDITING_RAW` | 放大暖琥珀改码药丸（琥珀描边 + 浅琥珀底 + 粗体），展示 **`✎ 码\|`**（空草稿显 **`✎ \|`**） | 虚线描边 + 浅强调底，展示 `✎ 码\|` / `✎ \|` | 逐字母退格改码；空草稿再按 `⌫` 删字回 `Normal`；点 `✓` 写回 |
| `PINNED` | `accentSoft` 底 + 底部居中强调细条 + 右上强调角点，展示已确认汉字 | 柔和 `accentSoft` 底，展示 `字·码` | 标识已钉死补丁；仍可再次轻点覆盖修正 |

3. **`SentenceEditorController` 停靠条连改生命周期（`dockedEditorStrip`）**
   - 纯 JVM 状态机，跟踪 `wasAmending`、`prevPinnedCount`、`armDockOnReturnToNormal` 与 `suppressDockOnce`：
     - 进入 `AmendPhase.SLOT_FOCUS` 时编辑器展开（`wantsSentenceEditor = true`）；
     - 在 `SLOT_FOCUS` 中点选替换字（`onCandidateTapped(true)`）、点击 `✓`（`onAmendConfirmAction(true)`）、敲满辅码自动钉死（`pinnedCount > prevPinnedCount`）或武装热接力（`resumeNextSurface != null`）回到 `NORMAL` 且仍有预编辑时，保持 **`dockedEditorStrip = true`**：顶行继续停靠展示最新中文瓦片，底行刷新为最新整句候选，用户可 **1 点连改下一字** 或 **直接点 `#1` 整句上屏**；
     - 在 `NORMAL` 态键入任意新字符或退格（`onNormalInputOrBackspace(false)`）、点选常规候选（`onCandidateTapped(false)`）、点击 `×` / 按 `Esc`（`onAmendCancelAction()`），或上屏 / 清组合 / 切焦点（`reset()`），立即置 `dockedEditorStrip = false` 自动收起，绝无粘性模式卡手。
4. **右手单手人体工学对齐（`SentenceEditorLayout.alignmentFor(oneHandMode)`）**
   - **`OneHandStrip.RIGHT`（右手单手）**：`tilesRightAligned = true`（大字瓦片贴右、句尾紧贴右拇指）、`candidatesRightAligned = true`（底行候选 `#1` 贴右）、`controlsOnLeft = false`（`✓` / `×` 贴右拇指侧）、`normalChipOnRight = true`（`CANDIDATES` 态展开钮移到最左，`#1` 候选与「改字」芯片靠右）；
   - **`OneHandStrip.LEFT`（左手单手）**：完整左镜像（`tilesRightAligned = false`、`candidatesRightAligned = false`、`controlsOnLeft = true`、`normalChipOnRight = false`）；
   - **`OneHandStrip.OFF`（常规双手）**：常规 LTR（瓦片与候选左对齐、`✓`/`×` 与「改字」芯片在右侧）。
5. **内联控件投影（`AmendUiPresenter.present` 与 `editorConfirmBtn` / `editorCancelBtn`）**
   - `NORMAL`（`canAmend == true`）：展示轻量芯片 **`改字`**（点按调 `triggerAmend()`）；`canAmend == false` 时隐藏。
   - `SLOT_FOCUS`：`editingRaw == true` 显 **`✎ 码|`** / **`✎ |`**（草稿非空时显 `✓` + `×`）；`auxKeys` 非空显 **`[+${aux}_]`** + **`✓`** + **`×`**；洁净态显 **`改·${focusSurface}`**（或 `改字`）+ **`×`**。
   - `editorConfirmBtn`（`✓`）仅在 `ui.isAmending && (ui.auxKeys.isNotEmpty() || (ui.editingRaw && ui.focusRawCode.isNotEmpty()))` 时显示，点击触发 `exitAmendCapsule()`（对有辅码/草稿发送 `Right`，否则发送 `Escape`）；`editorCancelBtn`（`×`）在 `SLOT_FOCUS` 调 `cancelAmend()`、在停靠态直接收起停靠条。
   - `SLOT_FOCUS` 下（`digit_pins_only == true`），`wind-android` 禁用触摸数字顶屏与 `touch_bindings` 快捷选词，保证数字键仅钉死单处修改、`Space` 与标点始终整句上屏。

### 2.3 Hex 5·5 蜂巢键盘原生手势（`HexGeometry.kt` / `KeyboardLayout.kt` / `KeyboardView.kt`）

Hex 5·5 竖屏六边形蜂巢布局（7 行 × 5 键、尖顶六边形、归一化椭圆 Voronoi 命中）为手机单手整句改字提供三项原生手势协同：

1. **全网格双向水平光标 / 字位扫动（`HexSwipeMachine`）**
   - 取代旧版 Hex 全局左滑删字 / 右滑恢复手势，改由纯 JVM 状态机 `HexSwipeMachine(activatePx = 30dp, stepPx = 24dp, horizontalRatio = 1.35f)` 统一驱动（覆盖除 `[⌫]` 外的全部蜂巢键位；`[空格]` 走独立 `spaceSwipeActive` 横滑，英文滑行开启时字母键优先英文滑行）：
     - 水平位移达 `30dp` 且满足 `|dx| > |dy| * 1.35` 后激活，发出首个 `Event.CursorLeft` / `Event.CursorRight`；
     - 激活后每继续滑动 `24dp` 连续发射步进事件并伴轻触觉反馈，**支持滑过头后不抬手平滑反向回拉**；
     - API 29+ 自动设置左右 `24dp` 边缘（底起至多 `200dp`）的 `systemGestureExclusionRects`，防止系统侧滑返回截走横向手势。
   - 步进增量统一经 `KeyboardView.Listener.onCursorMove(delta)` 汇入 `WindInputImeService.onCursorMove(delta)`：
     - **`composing == true`**：逐拍派发 `KeyAction.Left` / `KeyAction.Right` 进入 `tiger-core`（自动切入 `SlotFocus` 并展开 `BarView.State.SENTENCE_EDITOR`，手指左右轻拖即可在句中大字瓦片上逐字扫动选位）；
     - **`composing == false`**：派发 `KEYCODE_DPAD_LEFT` / `KEYCODE_DPAD_RIGHT` 精细移动宿主输入框光标。
2. **Hex `[空格]` 上滑直跳疑点 / 词块（`upFunc = "amend_jump"`）**
   - 在 `KeyboardLayouts.hex` 第 4 行最右（`Row 3, Col 4`）为 `KeyDef("空格", KeyAction.Space, upFunc = "amend_jump")`；
   - `upFuncLabel("amend_jump")` 仅在 `composing == true` 时在六边形上尖帽内渲染角标 **`改字`**（空闲态返回 `null` 不显示）；
   - 组码态上滑 `[空格]` 触发 `onKeyFunc("amend_jump")` → `onTriggerAmend()` → `PressKey.Tab`：从 `Normal` 一滑直跳方案 A `#1` 疑点并展开 `State.SENTENCE_EDITOR`，已在 `SlotFocus` 时继续按词块向前跳跃。
3. **右侧独立 `[⌫]` 完整保留 `BackspaceGesture`**
   - Hex 5·5 第 5 行最右（`Row 4, Col 4`）的独立 `[⌫]` 键显式排除出 `HexSwipeMachine`（`key?.action != KeyAction.Backspace`），100% 保留完整 `BackspaceGesture` 能力：
     - 点按：常规删 1 键，或在 `SlotFocus` 内执行三段式单字母改码退格（`mx|` → `m|` → `|` → 删该字回 `Normal`）；
     - 长按连删（与 `longPressDelayMs` 共用起始延迟）；
     - 左滑扩选删字（组码态抬手清空编码，空闲态删选区）；
     - 上滑删光标前全部 / 上滑左折清空全部；
     - 下滑恢复刚删文本（有可恢复内容时生效）。

### 2.4 外接蓝牙 / USB 物理键盘透传规范

在 `HardwareKeys.map(keyCode, unicodeChar, metaState)` 与 `HardwareKeys.isComposingOnlyAction(action)` 中统一映射：

| 物理按键 | 修饰键条件 | `composing == true` | `composing == false`（空预编辑） |
| :--- | :--- | :--- | :--- |
| `KEYCODE_TAB` | 无 `Ctrl/Alt/Meta` | 无 `Shift` → `KeyAction.Tab` → `PressKey.Tab`；带 `Shift` → `KeyAction.ShiftTab` → `PressKey.ShiftTab` | `isComposingOnlyAction == true` → 严格透传给宿主应用（表单焦点切换） |
| `KEYCODE_DPAD_LEFT` | 无 `Ctrl/Alt/Meta` | 无 `Shift` → `KeyAction.Left` → `PressKey.Left`；带 `Shift` → `KeyAction.ShiftLeft` → `PressKey.ShiftLeft` | 严格透传给宿主应用（光标左移 / `Shift+←` 选区） |
| `KEYCODE_DPAD_RIGHT` | 无 `Ctrl/Alt/Meta` | 无 `Shift` → `KeyAction.Right` → `PressKey.Right`；带 `Shift` → `KeyAction.ShiftRight` → `PressKey.ShiftRight` | 严格透传给宿主应用（光标右移 / `Shift+→` 选区） |
| `KEYCODE_ESCAPE` | 无 `Ctrl/Alt/Meta` | `KeyAction.Escape` → 单步 `PressKey.Escape`（`SlotFocus` 退回 `Normal`，常规 `Normal` 撤销刚闭合补丁或清预编辑） | 严格透传 |
| 任意 `Ctrl` / `Alt` / `Meta` 组合 | `BLOCKING_META != 0` | 返回 `null`，始终透传给系统/应用 | 始终透传 |

> 区分「单步 `Escape`」与「彻底清空组合」：物理 `Esc` 走 `PressKey.Escape` 遵守 2 态 FSM 逐级回退；键盘收起（`onFinishInputView`）、点击编辑框挪光标（`onViewClicked`）、密码框切换与九宫格「重输」则调用 `WindCore::clear_composition()`（内部 `host.reset_session(sid, false)`）并调用 `barView.resetSentenceEditor()`，一步干净清空预编辑、补丁与停靠条。

---

## 3. Rust ↔ UniFFI ↔ Kotlin 协议与防竞态状态机

### 3.1 `wind-android` UniFFI 契约（`types.rs` / `lib.rs` / `engine.rs`）

- **Smart Amend 核心枚举与记录**（`platform/wind/crates/wind-android/src/types.rs`）：
  - `AmendPhase { Normal, SlotFocus }`
  - `PreeditFocusKind { None, SlotFocus, EditingRaw, Pinned }`
  - `PreeditSegmentInfo { display, surface, suspect_level, focus_kind, span_index: Option<u32> }`
  - `AmendUiInfo { phase, aux_keys, focus_span_index: Option<u32>, pinned_count, warning, digit_pins_only, can_amend, focus_surface, focus_raw_code, editing_raw, resume_next_surface }`
  - `TextDiffRange { char_start: u32, char_end: u32 }`
  - `CandidateOverrideKind { Pin, Hide }`
  - `CandidateOverrideInfo { scheme, code, surface, kind, pin_slot, updated_at }`
- **按键与帧类型扩展**：
  - `PressKey`：`Char { ch, shifted }`、`Space`、`Backspace`、`Enter`、`Tab`、`ShiftTab`、`Left`、`Right`、`ShiftLeft`、`ShiftRight`、`Escape`、`Keypad { key }`。
  - `CandidateUpdate`：`seq`、`revision`、`refined_needs_ack`、`neural_pending`、`preedit`、`preedit_caret`、`mode_label`、`composing`、`has_candidates`、`selected`、`page`、`total_pages`、`preedit_segments: Vec<PreeditSegmentInfo>`、`amend_ui: AmendUiInfo`。
  - `CandidateWindow`：`items`、`offset`、`total`、`selected`、`comments`、`text_segments`、`rebuilt`、`diff_ranges: Vec<Vec<TextDiffRange>>`、`revision: u64`。
- **`WindCore` 导出方法**（`platform/wind/crates/wind-android/src/lib.rs`）：
  - `trigger_amend(&self) -> KeyResult`（派发 `PressKey::Tab`）
  - `focus_amend_span(&self, span_index: u32) -> KeyResult`（派发 O(1) `KeyAction::FocusAmendSpan { span_index }`）
  - `exit_amend_capsule(&self) -> KeyResult`（`SlotFocus` 且有辅码或 `editing_raw` 时派发 `Right` 确认，否则派发 `Escape`）
  - `cancel_amend(&self) -> KeyResult`（派发 `Escape`）
  - `clear_composition(&self) -> KeyResult`
  - `ack_refined(&self, revision: u64) -> bool`
  - `select_candidate_matching(&self, index: u32, expected_text: String, expected_revision: u64, auto_space: bool) -> KeyResult`
  - `pin_candidate` / `unpin_candidate` / `hide_candidate` / `unhide_candidate` / `list_candidate_overrides`

### 3.2 `focus_amend_span(span_index)` O(1) 直接切焦

`TigerMobileEngine::focus_amend_span` 在确认中文非密码组合态后直接派发 `tiger_types::KeyAction::FocusAmendSpan { span_index }`：`Normal` 态直接切入 `span_index.min(span_count - 1)`；`SlotFocus` 态点击同一槽保持当前未定 `aux`/`SlotDraft`，点击不同槽先自动确认 pending `aux`（钉死 `#1` 并重解）或有效 `SlotDraft`（丢弃无效 1 键草稿）再切焦至目标槽，一次性返回单帧 `CandidateUpdate`（零中间步进与闪烁）。`PreeditSegment.surface` 与 `AmendUiState` 全字段均由 `tiger-core` 直接产出，外壳层零影射缓存。

### 3.3 异步精排防竞态协议（`poll_refined_unacked` + `ack_refined` + 文本稳定选词）

```mermaid
sequenceDiagram
    participant Main as Android Main Looper (UI)
    participant Bridge as wind-android (MobileState)
    participant Core as tiger-core (AsyncEngineHost)
    participant Worker as Stage-2 Neural Worker

    Main->>Bridge: press(Char)
    Bridge->>Core: process_key_fast(sid, action)
    Core-->>Bridge: Stage-1 Snapshot (rev=R, neural_pending=true)
    Bridge-->>Main: KeyResult + CandidateUpdate(seq=S1, rev=R, refined_needs_ack=false)
    Worker->>Core: Stage-2 rerank finishes for (sid, rev=R)
    Worker->>Bridge: on_neural_refined(host_gen, sid, R)
    Bridge->>Core: poll_refined_unacked(sid, R)
    Note over Bridge,Core: Session keeps Stage-1 displayed_candidates intact;<br/>Bridge stages snapshot in staged_refined (all_candidates untouched)
    Bridge-->>Main: listener.onCandidates(seq=S2, rev=R, refined_needs_ack=true) [posted]

    alt Case A: Continuation key typed BEFORE Main Looper renders S2
        Main->>Bridge: press(Char 'd')
        Bridge->>Bridge: discard staged_refined
        Bridge->>Core: process_key_fast(sid, Char 'd') [0 key drop!]
        Core-->>Bridge: Snapshot(rev=R+1, raw="...d")
        Bridge-->>Main: CandidateUpdate(seq=S3, rev=R+1)
        Note over Main: Delayed S2 arrives on Main Looper: seq S2 < lastCandidateSeq S3 -> dropped, no ack!
    else Case B: Main Looper receives S2 with NO intervening keystroke
        Main->>Bridge: ack_refined(R)
        Bridge->>Core: host.ack_refined(sid, R)
        Core-->>Bridge: true (advanced last_polled_gen & acknowledged Stage-2 display)
        Bridge->>Bridge: promote staged_refined -> last_snapshot + host.all_candidates(sid)
        Bridge-->>Main: true
        Main->>Bridge: candidates(0, 24) [reads coherent refined items + diff_ranges + rev]
        Main->>Main: Render refined candidates & preedit
    end
```

**三层防竞态不变式**：

1. **后台绝不提前 ack 且零翻页拉取**：`on_neural_refined` 严格调用 `AsyncEngineHost::poll_refined_unacked(sid, rev)`，仅将快照暂存至 `MobileState.staged_refined`，不覆写 `last_snapshot` / `all_candidates`。确认后通过 `AsyncEngineHost::all_candidates(sid)` O(1) 读取全量未分页候选（无需 `PageNext`/`PagePrev` 循环）。
2. **主线程确认即原子生效**：`RustSession.applyCandidateOnMain` 在主线程先验 `seq >= lastCandidateSeq`，对 `refinedNeedsAck == true` 同步调用 `core.ackRefined(revision)`；仅当返回 `true`（证明 `key_gen` 未被并发按键推进）时才将事件下发给 `WindInputImeService` 拉取并绘制新候选。若返回 `false`，直接丢弃过期精排帧。
3. **手指点按防跳变（Text-Stable Tap Selection）**：
   - `CandidateBarView` 在 `ACTION_DOWN` 时锁定按下的 `(pressedIndex, pressedText)`；若按下到抬手之间到达新候选帧且非清空态，视图将视觉重排暂存于 `pendingFrame` 至 `ACTION_UP`/`ACTION_CANCEL` 才刷新，按钮绝不在指尖下漂移；
   - 抬手时携带 `(index, expectedText, expectedRevision)` 调用 `WindCore::select_candidate_matching`，直接委托 `AsyncEngineHost::select_candidate_matching(sid, expected_text, Some(index))`：核心层先 Join 同代在途 Stage-2 工作线程，在权威全量候选列表中优先校验 `slot_hint` 否则按精确文本重定位；若文本已完全消失则安全拒绝本次误点并推送最新候选，绝不误选错误整句；空 `expected_text`（旧版 `select_candidate`）保持 Stage-2 首选一致。

---

## 4. `Pin/Hide` 候选长按硬控菜单

候选栏硬控（`SQLite` v6 `candidate_overrides` + `.tigersync` v5 墓碑）通过共享的 `tiger_core::overrides_ui`（`CandidateOverrideTarget` / `OverrideMenuOp` / `plan_override_menu`）与 `AsyncEngineHost::execute_override_op` 接入 `wind-android` UniFFI 与候选长按动态菜单通道，变更后立即经 `host.snapshot(session_id)` 重算并推送最新 `CandidateUpdate` 刷新 `CandidateBarView` 与 `ExpandedCandidatesWindow`：

- **动态长按菜单通道**：
  - `WindCore::candidate_menu(index: u32) -> Vec<CandidateMenuItemInfo>`（`label`, `action`, `enabled`）
  - `WindCore::candidate_menu_run(index: u32, action: String) -> bool`
  - `CandidateBarView.Listener.onCandidateLongPressed(index, expectedText)` 与 `ExpandedCandidatesWindow.Listener.onExpandedCandidateLongPressed(index, expectedText)` 均携带按下瞬间的候选文本，在 `WindInputImeService.showCandidateMenu` 按文本重定位下标后再拉取菜单，防止后台 Stage-2 重排导致对错误候选执行 `Pin/Hide`。
- **直连管理 UniFFI / Kotlin 会话 API**：`WindCore`、`ImeSession`、`RustSession` 与 `DeferredSession` 同步导出 `pinCandidate` / `unpinCandidate` / `hideCandidate` / `unhideCandidate` / `listCandidateOverrides`，供长按菜单及设置页词库管理直接调用。

**候选长按菜单动作映射表**：

| `action` 字符串 | 显示文案 | 适用候选范围 | 核心行为与刷新 |
| :--- | :--- | :--- | :--- |
| `"pin_candidate"`（兼容 `"move_top"` / `"pin_at:N"`） | `固顶此词`（已固顶非 `#1` 时显 `固顶首选`） | 正常 `DualTrack` 完整候选（`1..=24` 小写 ASCII `bare_code`） | `OverrideMenuOp::PinAt(slot)` → `host.pin_candidate_at(scheme, bare_code, surface, slot)`（`1..=20`），简繁统一规范化入库后立即 `host.snapshot(sid)` 刷新候选条 |
| `"unpin_candidate"` | `取消固顶` | 当前 `(scheme, bare_code, canon_surface)` 已有 `Pin` 覆盖 | `OverrideMenuOp::Unpin` → `host.unpin_candidate(scheme, bare_code, surface)` 写墓碑并立即 `host.snapshot(sid)` 恢复默认排序 |
| `"hide_candidate"` | `MohuZrm` 多字词：`屏蔽此词`；`Tiger` / 单字：`隐藏此词` | 非唯一候选（`total > 1`，唯一候选置灰禁用以防空列表） | `MohuZrm` 多字词走 `OverrideMenuOp::HideGlobal`（`*`），`Tiger` / 单字走 `OverrideMenuOp::HideAtCode`（单码隐藏）；**均仅写 `Hide` 覆盖，不清空无关编码的精确 `Pin` 或已学习习惯**，随后立即 `host.snapshot(sid)` 刷新 |
| `"hide_candidate_here"` | `此码隐藏` | `MohuZrm` 多字词且具合法 `bare_code`（`total > 1`） | `OverrideMenuOp::HideAtCode` → 仅写入单码隐藏 `hide_candidate(MohuZrm, Some(bare_code), surface)`，不触发全局 `*` 屏蔽 |
| `"delete"`（兼容 `"forget"` / `"reset"`） | `忘记习惯` | 常规中文/混排候选 | `OverrideMenuOp::ForgetHabit` → 清理当前方案下该候选（简体规范与原字面）及正增益单字习惯并 `host.snapshot(sid)` 刷新，不写入永久隐藏 |
| `"copy"` | `复制` | 全部候选（含 `SlotFocus`） | Kotlin 侧写入系统剪贴板 |

- **`SlotFocus` 菜单约束**：当 `amend_ui.phase != AmendPhase::Normal` 时，长按候选栏仅展示编码提示与 `复制`，并在 `candidate_menu_run` 内显式拦截 `Pin/Hide` 防误操作。

---

## 5. 单手侧边竖排候选箱、方案 A 单行 `42dp` 顶栏与全局空格刻度滑选

全部收敛于 `platform/wind/wind_android` Kotlin 纯轻量 `View`/`Canvas` 层（零 Rust/UniFFI 协议改动、零 Compose 引入 IME 进程）。

### 5.1 单手侧边竖排候选箱（`VerticalCandidateLayout` / `VerticalCandidateRailView` / `OneHandStrip`）

- **设置开关**：`SettingsActivity`「单手模式」卡片新增 `ui.android.one_hand_vertical_candidates`（默认 `true`），仅在单手模式 + 竖屏 + 非纯物理键盘下启用。
- **字形分词与主题复用**：`VerticalCandidateLayout.tokenizeRuns` 按 `TextSegment` 与 `Character.codePointAt` 安全切分代理对并保留 `ROLE_DIFF` / `ROLE_PINYIN_HINT`；恰好 2 位 ASCII 数字走纵中横（`TATE_CHU_YOKO`），英文/混合 ASCII/3+ 位数字 90° 顺时针横躺，竖排标点优先映射竖排形态并在缺字时回退旋转。`VerticalCandidateRailView` 直接复用 `Palette.current`（`#1` 用 `key` 圆角底 + `candidateSelected`，外部高亮叠加 `accentSoft`/`accent` 描边与序号标，`ROLE_DIFF` 画 `1.5dp` 侧边竖线）。
- **双轴轴锁、缓冲区与滞回折叠**：右手 `#1` 贴最右、左手镜像贴最左；列宽自适应 `26–30dp`，紧贴键盘内侧留 `6dp`（窄栏 `< 72dp` 缩至 `4dp`）防误触缓冲区忽略 `ACTION_DOWN`；双轴轴锁滚动（横滑翻看并懒加载续取，纵滚仅在按下所在列溢出时激活并绘底部渐隐），完整复用 `CandidateBarView.Listener` 继承 `Pin/Hide` 长按弹窗。`OneHandStrip` 上部挂载竖排箱、底部挂载 `46dp` 横排 Mini Dock（`⇄` / `↔ XX%` / `⤢`），按 `< 58dp` 折叠 / `>= 62dp` 展开（`4dp` 滞回）并在 `onLayout` 统一沿外缘自底向上声明 `min(w, 28dp) × min(h, 200dp)` 单一系统手势排斥区。

### 5.2 方案 A 单行恒定 `42dp` 顶栏（`BarView.State.TILE_BAR` / `SentenceTileStripView`）

- `CandidateBarLayout.barDims(..., oneHandVertical = true)` 在竖屏锁定恒定 `0f to 42f`；`BarView` 通过独立 `State.TILE_BAR` 统一承接 `Normal` 与 `SlotFocus` 态（**不拆分 `20+22` 双行**），由 `SentenceTileStripView(compactCodeLine = true)` 在瓦片底部紧凑绘制细编码线（约 `9dp`）与大汉字主区（约 `26–28dp`），点击直传最新帧 `PreeditSegment.spanIndex`。
- 右手模式下 `expandButton` 在最左、瓦片右对齐紧贴右拇指、`✓`/`×` 靠右，左手完整镜像。
- 侧栏折叠（`< 58dp`）或无预编辑候选（滑行替代词、符号页最近符号）时，顶栏在同一 `42dp` 高度内原地切为单行横向 `CandidateBarView(MODE_HORIZONTAL)`，剪贴板胶囊高按 `minOf(34f, TOTAL_DP - 6f)` 保底。`setOneHand()` / 旋转引起 `barDims()` 变更时调用 `setInputView(onCreateInputView())` 重建，保证 `BarView` 与 `PanelScaffold` 面板高度同步。

### 5.3 全局统一空格真实键帽刻度滑选（`SpaceCandidateRuler` / `SpaceRulerBannerOverlay`）

- **统一触发范围**：`composing && candidateCount > 0 && !glideCandidatesInBar && layer == KeyboardLayer.LETTERS` 下全局生效（不分单手/双手、横排/竖排、`Normal`/`SlotFocus`）；无候选、滑行替代词与非字母层 100% 保持原空格与 Hex 行为。
- **动态槽位与防误触**：`SpaceCandidateRuler` 依据同行真实键帽水平区间（Hex `hexCells` / QWERTY `keyBounds` 兼容 `split`/`sym`/`merge`）抽取空格（`#1`）及向选词侧相邻键帽（上限 `5` 且受 `candidateCount` 截断）；右手与 Hex 双手向左选词，左手与 QWERTY 双手向右选词。空格内微抖稳锁 `ARMED`，`signedDx >= 14dp && |dx| > |dy|` 或进入首邻键激活 `ACTIVE`，跨槽带 `3dp` 滞回，下拉超 `rowBottom + 52dp` 或 `viewHeight + 4dp` 进 `CANCELLED`（上移可恢复）；切槽触 `TICK`，触末端/进取消区单次防抖触 `BOUNDARY`。
- **手势隔离与根层浮标**：生效期间 `HexGestureClassifier.onDown` 对空格传 `spaceCursorEnabled = false, suppressRatchet = true`，防止折返/画圈误抢；同时为 QWERTY 字母层空格对称补齐 `upFunc = "amend_jump"` 上滑跳疑点。`KeyboardView.onDraw` 叠加零分配键帽高亮与实色混合底徽标 `①–⑤`，`InputRootView.dispatchDraw` 平行渲染根层 `SpaceRulerBannerOverlay` 预览胶囊；激活期间对 `VerticalCandidateRailView` 与 `CandidateBarView` 统一 `setFrameLocked(true)` 并同步外部高亮，抬手以锁帧文本走 `onCandidateSelected(index, expectedText)` 无缝衔接连改，任何取消/切焦/重建路径均无条件解除锁帧并隐藏浮标。
