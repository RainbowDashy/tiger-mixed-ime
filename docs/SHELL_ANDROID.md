# Android 原生外壳接入规范（`wind-android` + `wind_android`）

> [!IMPORTANT]
> 本规范定义 `tiger-mixed-ime` 安卓端原生外壳（`platform/wind/crates/wind-android/` UniFFI 桥接层 + `platform/wind/wind_android/` Kotlin 视图与服务层）对 **Wave 2 智能隔空补码（Smart Amend）**、**候选栏 Diff 高亮**、**外接物理键盘透传**、**Stage-2 异步精排防竞态协议**与 **Wave 3 `Pin/Hide` 候选长按硬控菜单** 的完整交互与工程契约。
>
> 相关核心规范：
> - 智能隔空补码算法、FSM 与学习闭环：[docs/AMEND.md](AMEND.md)
> - 虎码编码层与方案 A 零冲突键位：[docs/DESIGN.md](DESIGN.md)
> - 用户学习架构与 `LearningWriteGate`：[docs/LEARNING.md](LEARNING.md)

---

## 1. 移动端触屏场景与桌面端的交互差异

手机触屏键盘与桌面实体键盘存在四项核心差异，外壳层必须在严格复用 `tiger-core` 既有 `AmendState` 状态机（零核心分叉）的前提下做移动端原生适配：

1. **无实体 `Tab` / `←` / `→` / `Esc` 键**：触屏用户不能靠物理 `Tab` 启动隔空补码，也不能靠物理 `→` 走出 1 码胶囊。Android 外壳在预编辑行（`BarView` / `PreeditStripView`）提供轻量**「补码」芯片按钮**、**直接点击任意预编辑字位进入 `LockedFocus`**，以及补码态句尾**胶囊 `[+s_]` 与「✓/→」「×」内联按钮**，并保持条区总高恒定（零窗口跳动）。
2. **直觉优先的触屏点击定位**：手机上直接用拇指轻点预编辑栏某个字位（特别是带稳态低置信虚线下划线的字位）比多次按 `←` 移动光标快得多。点击预编辑段直接映射到 `WindCore::focus_amend_span(span_index)`，通过纯内存步进将 `Session` 精准切入该 span 的 `LockedFocus`，候选栏立刻给出该字位的混淆备选与同码字。
3. **主线程 Looper 投递与手指点按竞态**：`AsyncEngineHost` 的 Stage-2 神经精排回调触发于 Rust 后台工作线程，须经 `Handler(Looper.getMainLooper()).post` 切回主线程渲染。若在后台完成精排到主线程真正渲染之间的窗口内用户续打新键或手指已按下某候选，直接 ack 或下标直选会导致续打吞键（`CapsuleAux2Hold` 误拒）或列表跳变误选。因此必须采用 **`poll_refined_unacked` + 渲染前 `ack_refined` + 按文本稳定选词** 三层防竞态协议。
4. **外接蓝牙 / USB 物理键盘统一**：接入外接键盘（含平板磁吸键盘与「仅露条区」模式）时，`KEYCODE_TAB` / `KEYCODE_DPAD_LEFT` / `KEYCODE_DPAD_RIGHT` / `KEYCODE_ESCAPE` 在有预编辑时走同一套 `tiger-core` 补码状态机；**空预编辑态严格透传交还 Android 宿主应用**，不破坏系统焦点切换与光标移动。

---

## 2. 四层移动端交互规范

### 2.1 第 0 层：候选栏 Diff 高亮（Unicode Codepoint → UTF-16 安全映射）

- **数据来源**：`tiger-core` 在后处理（繁转、`pangu_spacing`、`FastPhrase`）完成后为 `#2..#N` 整句候选计算 `CandidateView.diff_ranges: Vec<TextDiffRange>`（基于 Unicode 标量值 `char` 索引，跳过 `#1`、前段部分候选、以及 `FastPhrase`/`QuickSymbol`/`PinyinLookup` 候选）。
- **跨 FFI 透传**：`wind-android` 在 `CandidateWindow` 中透传 `diff_ranges: Vec<Vec<TextDiffRange>>`（`char_start: u32`, `char_end: u32`），并在 Rust 侧完成长度钳制校验。
- **UTF-16 安全切片（严禁代理对截断）**：Kotlin `String` 内部为 UTF-16 编码，CJK Ext B–G 生僻字（如 `𠀀` U+20000、`𠮷` U+20BB7）与 Emoji 占 2 个 UTF-16 码元。`CandidateText.codePointRangeToUtf16(text, charStart, charEnd)` 严格使用 `Character.codePointAt` + `Character.charCount` 单趟线性步进换算 UTF-16 区间，保证：
  - 永不在高/低代理项之间切分；
  - 对越界、空串或乱序区间安全钳制、零 `IndexOutOfBoundsException`；
  - `CandidateText.applyDiffRanges` 将差异区间转为 `TextSegment(sub, TextSegment.ROLE_DIFF)`；若某条候选已有 `ROLE_PINYIN_HINT` 分段则优先保留原分段。
- **视觉渲染**：
  - `CandidateBarView`（横排与竖排）与 `ExpandedCandidatesWindow`（12 列自适应网格）共用 `CandidateText.ROLE_DIFF`：对差异字使用 `Palette.current.accentText` + **加粗**（`isFakeBoldText = true` / `Typeface.BOLD`）+ 细下划线强调，测量宽度时同步使用加粗画笔，杜绝重排截断或字间重叠。
  - 按移动端视觉克制原则，默认重点强调 `#2..#5` 相对 `#1` 的差异字（由 `CandidateText.MAX_DIFF_HIGHLIGHT_INDEX` 控制，核心若产出更靠后候选的 `diff_ranges` 亦可按需兼容，默认仅对索引 `1..=4` 即 `#2..#5` 生效，避免翻页深处整条候选花屏）。

### 2.2 第 1 层：预编辑栏稳态低置信预警与可点击字位定位

`BarView` 的预编辑行（`PreeditStripView`）保持既有恒定高度（竖屏 `17–19dp`、横屏 `16dp`），由纯文本 `TextView` 升级为可横向自动滚动的段式交互条（1:1 对齐 `SessionSnapshot.preedit_segments`）：

| `PreeditSegmentInfo` 状态 | 视觉呈现 | 交互行为 |
| :--- | :--- | :--- |
| `Normal` 且 `suspect_level == 0` | 常规编码文本（如 `wf`） | 轻点直接调用 `focusAmendSpan(spanIndex)` 进入该字 `LockedFocus` |
| `Normal` 且 `suspect_level >= 1`（稳态区低置信，$D_i \ge 0.25$ 且距句尾 $\ge 6$ 键） | 编码下方绘制 `1.5dp` 虚线/点状弱下划线（`Palette.accent` 低透明度） | 轻点直接定位到该高疑点字位进入 `LockedFocus` 选字/补码 |
| `PreeditFocusKind.SOFT_SUSPECT`（`SlotEmpty` 方案 A `#1` 疑点） | 浅色虚线圆角框高亮，展示 `字·码`（若 `#1` 字面可用） | 轻点升级为该字的 `LockedSolid` 实心锁格 |
| `PreeditFocusKind.LOCKED_SOLID`（`LockedFocus` 实心锁格） | `Palette.accentSoft` 实心底 + `Palette.accent` 描边 + 加粗 `字·码` | 键盘输入 `a-z` 仅过滤该字位（允许生僻字逃生舱）；点其他段即时切换锁格 |
| `PreeditFocusKind.AMEND_PREVIEW`（`CapsuleAux1` / `CapsuleAux2Hold` 实时落点） | 高亮提示底色，标识隔空补码命中的字位（含邻字级联位） | 视觉反馈当前辅码飞跃落点 |
| `PreeditFocusKind.PINNED`（已钉死补丁字位） | 柔和强调色底/角标，不再触发低置信虚线 | 仍可点击覆盖二次修正（同位覆盖继承原 `rejected_surface`） |

> 兼容 `ui.android.inline_preedit = true`（`barPreeditDp == 0`）：当用户开启内联预编辑隐藏独立预编辑行时，`BarView` 自动把紧凑「补码」芯片与补码胶囊折叠渲染到候选行尾端（展开钮之前），不增加窗口高度，确保所有补码入口依然可达。

### 2.3 第 2 层：轻量「补码」芯片、句尾胶囊 `[+s_]` 与一键退出

预编辑行尾端（单手右手模式镜像至左端）依据 `AmendUiInfo.phase` 切换极简内联控件：

| `AmendPhase` | 控件形态 | 点击语义 |
| :--- | :--- | :--- |
| `NORMAL`（`canAmend == true`） | 轻量芯片 **`补码`** | 调用 `triggerAmend()`（等价 `Tab`），开启 `SlotEmpty` |
| `NORMAL`（`canAmend == false`） | 隐藏芯片（如纯英文/单键尾/快捷符号） | 不占空间 |
| `SLOT_EMPTY` | 胶囊 **`[+__]`** + **`×`** | 点胶囊再发 `Tab` 跳下一疑点锁格；点 `×` 调用 `cancelAmend()` 退回 `Normal`；软键盘敲 `a-z` 直接走方案 B 全局隔空补码；点候选栏任意单字直接钉死回 `Normal`（不上屏） |
| `CAPSULE_AUX1` | 胶囊 **`[+${auxKeys}_]`** + **`✓`** + **`×`** | 敲第 2 码自动飞过去改并闭合回 `Normal`；若 3 码字已改对，点 **`✓`** 调用 `exitAmendCapsule()`（等价 `→`）钉死 `#1` 并退回 `Normal` 续打；点 **`×`** 调用 `cancelAmend()`（等价 `Esc`）放弃未钉死辅码回 `Normal`；按空格/标点直接采纳当前预览整句上屏 |
| `CAPSULE_AUX2_HOLD`（`MohuZrm` 低合理性 Layer-2 护栏） | 警示胶囊 **`[+${aux1}·${aux2}?]`** + **`✓`** + **`×`** | 候选 `#1` 恒为安全 `aux1` 预览、`#2` 为低合理性 `aux2` 结果；点 **`✓`** 或按空格安全采纳 `#1`；点候选 `#2` 显式采纳罕见专名；按退格删可疑第 2 码回 `CapsuleAux1` |
| `LOCKED_FOCUS` | `auxKeys` 非空时显 **`[+${auxKeys}_]`** + **`✓`** + **`×`**；为空时显 **`锁格`** + **`×`** | 点候选单字或敲满辅码自动钉死回 `Normal`；按退格在 `auxKeys` 为空时删除该 span 原始键；点 **`×`** 退回 `Normal` |

- **轻提示（`AmendUiInfo.warning`）**：当核心返回告警（如 `+s! 无二码`、`已满 4 码`、`无可补码字位`、`+s · b? 低置信跨位，默认保 1 码`）时，在预编辑行/胶囊旁以紧凑警告色文字展示，不弹阻塞对话框、不抢输入焦点，下一次合法操作自动消隐。
- **数字键与触摸绑定分流**：在任意非 `NORMAL` 补码态下（`digit_pins_only == true`），`wind-android` 禁用触摸数字顶屏直出与触摸标点快捷选词绑定（`touch_bindings`），确保 `1–9` 仅钉死单处修改不上屏、`Space` 与标点始终执行整句上屏（严格遵循 [docs/AMEND.md](AMEND.md) §2.1 铁律）。

### 2.4 第 3 层：外接蓝牙 / USB 物理键盘透传规范

在 `HardwareKeys.map(keyCode, unicodeChar, metaState)` 与 `WindInputImeService.hardKeyToEngine` 中统一映射：

| 物理按键 | 修饰键条件 | `composing == true` | `composing == false`（空预编辑） |
| :--- | :--- | :--- | :--- |
| `KEYCODE_TAB` | 无 `Ctrl/Alt/Meta/Shift` | 映射 `KeyAction.Tab` → `PressKey.Tab` → `TigerKeyAction::Tab` | 返回 `consumed = false`，严格透传给宿主应用（表单切焦点/制表符） |
| `KEYCODE_DPAD_LEFT` | 无 `Ctrl/Alt/Meta/Shift` | 映射 `KeyAction.Left` → `PressKey.Left` → `TigerKeyAction::Left` | 返回 `consumed = false`，严格透传给宿主应用（光标左移） |
| `KEYCODE_DPAD_RIGHT` | 无 `Ctrl/Alt/Meta/Shift` | 映射 `KeyAction.Right` → `PressKey.Right` → `TigerKeyAction::Right` | 返回 `consumed = false`，严格透传给宿主应用（光标右移） |
| `KEYCODE_ESCAPE` | 无 `Ctrl/Alt/Meta` | 映射 `KeyAction.Escape` → 单步 `TigerKeyAction::Escape`（补码态先退回 `Normal`，刚闭合 `aux2` 先撤销补丁，常规 `Normal` 才清预编辑） | 返回 `consumed = false`，严格透传 |
| 任意 `Shift+Tab` / `Shift+←/→` / `Alt+Tab` / `Ctrl+*` | 带组合修饰键 | 始终返回 `null` 透传给系统/应用 | 始终透传 |

> 区分「单步 `Escape`」与「彻底清空组合」：物理 `Esc` 走 `PressKey.Escape` 遵守补码 FSM 逐级回退；键盘收起（`onFinishInputView`）、点击编辑框挪光标（`onViewClicked`）、密码框切换与九宫格「重输」则调用 `WindCore::clear_composition()`（内部 `host.reset_session(sid, false)`），确保即使正处于 `CapsuleAux1`/`LockedFocus` 也能一步干净清空预编辑与补丁，不留悬空组合态。

---

## 3. Rust ↔ UniFFI ↔ Kotlin 协议与防竞态状态机

### 3.1 `wind-android` UniFFI 扩展契约

- **新增枚举与记录**（`platform/wind/crates/wind-android/src/types.rs`）：
  - `PreeditFocusKind { None, SoftSuspect, LockedSolid, AmendPreview, Pinned }`
  - `AmendPhase { Normal, SlotEmpty, CapsuleAux1, CapsuleAux2Hold, LockedFocus }`
  - `PreeditSegmentInfo { display, surface, suspect_level, focus_kind, span_index: Option<u32> }`
  - `AmendUiInfo { phase, aux_keys, focus_span_index: Option<u32>, pinned_count, warning, digit_pins_only, can_amend }`
  - `TextDiffRange { char_start: u32, char_end: u32 }`
  - `CandidateOverrideKind { Pin, Hide }`
  - `CandidateOverrideInfo { scheme, code, surface, kind, pin_slot, updated_at }`
- **扩展既有类型**：
  - `PressKey` 新增 `Tab`、`Left`、`Right`、`Escape`。
  - `CandidateUpdate` 新增 `revision: u64`、`refined_needs_ack: bool`、`neural_pending: bool`、`preedit_segments: Vec<PreeditSegmentInfo>`、`amend_ui: AmendUiInfo`。
  - `CandidateWindow` 新增 `diff_ranges: Vec<Vec<TextDiffRange>>`、`revision: u64`。
- **新增 `WindCore` 导出方法**（`platform/wind/crates/wind-android/src/lib.rs`）：
  - `trigger_amend(&self) -> KeyResult`
  - `focus_amend_span(&self, span_index: u32) -> KeyResult`
  - `exit_amend_capsule(&self) -> KeyResult`
  - `cancel_amend(&self) -> KeyResult`
  - `clear_composition(&self) -> KeyResult`
  - `ack_refined(&self, revision: u64) -> bool`
  - `select_candidate_matching(&self, index: u32, expected_text: String, expected_revision: u64, auto_space: bool) -> KeyResult`
  - `pin_candidate(&self, schema_id: String, code: String, surface: String, pin_slot: u8) -> Result<CandidateOverrideInfo, ConfigError>`
  - `unpin_candidate(&self, schema_id: String, code: String, surface: String) -> Result<bool, ConfigError>`
  - `hide_candidate(&self, schema_id: String, code: Option<String>, surface: String) -> Result<CandidateOverrideInfo, ConfigError>`
  - `unhide_candidate(&self, schema_id: String, code: Option<String>, surface: String) -> Result<bool, ConfigError>`
  - `list_candidate_overrides(&self, schema_id: Option<String>) -> Vec<CandidateOverrideInfo>`

### 3.2 `focus_amend_span(span_index)` 零核心侵入映射规程

在不改动 `crates/tiger-core` 的前提下，`TigerMobileEngine::focus_amend_span` 在单次 `MobileState` 锁内以纯内存 O(1) 步进将 `Session` 精准定位至目标 `span_index`，并在完成后一次性推送单帧 `CandidateUpdate`（无中间闪烁）：

1. **`Normal`**：发 1 次 `Left`（触发 Path A Join 获取最新 Stage-2 切分并锁至最右 `span N-1`），若进入 `LockedFocus` 则发 `(N - 1 - target)` 次 `Left` 直达 `target`。
2. **`SlotEmpty(cur)`**：若 `target < cur` 发 `(cur - target)` 次 `Left`；若 `target > cur`（校验 `< span_count`）发 `(target - cur)` 次 `Right`；若 `target == cur` 通过 `Left+Right`（或 `Right+Left`，单字句用 `Tab`）原地升级为 `LockedFocus(target)`。
3. **`LockedFocus(cur, locked_aux)`**：若 `locked_aux` 非空先发 1 次 `Backspace` 清空局部辅码（防 `Right` 误钉死），再按 `target < cur` / `target > cur` 步进至 `target`（严格校验 `target < span_count`，绝不越界退出锁格）。
4. **`CapsuleAux1` / `CapsuleAux2Hold`**：先发 `Escape` 放弃未钉死胶囊回到 `Normal`（保留更早 `pinned_patches`），再按规则 1 定位至 `target`。

### 3.3 异步精排防竞态协议（`poll_refined_unacked` + `ack_refined` + 文本稳定选词）

```mermaid
sequenceDiagram
    participant Main as Android Main Looper (UI)
    participant Bridge as wind-android (MobileState)
    participant Core as tiger-core (AsyncEngineHost)
    participant Worker as Stage-2 Neural Worker

    Main->>Bridge: press(Char) / trigger_amend()
    Bridge->>Core: process_key_fast(sid, action)
    Core-->>Bridge: Stage-1 Snapshot (rev=R, neural_pending=true)
    Bridge-->>Main: KeyResult + CandidateUpdate(seq=S1, rev=R, refined_needs_ack=false)
    Worker->>Core: Stage-2 rerank finishes for (sid, rev=R)
    Worker->>Bridge: on_neural_refined(host_gen, sid, R)
    Bridge->>Core: poll_refined_unacked(sid, R)
    Note over Bridge,Core: Session stays unacked (last_polled_gen unchanged,<br/>pending_unpolled_aux2_hold NOT promoted);<br/>Bridge stages snapshot in staged_refined (all_candidates untouched)
    Bridge-->>Main: listener.onCandidates(seq=S2, rev=R, refined_needs_ack=true) [posted]

    alt Case A: Continuation key typed BEFORE Main Looper renders S2
        Main->>Bridge: press(Char 'd')
        Bridge->>Bridge: discard staged_refined
        Bridge->>Core: process_key_fast(sid, Char 'd') [unacked -> stays Normal, 0 key drop!]
        Core-->>Bridge: Snapshot(rev=R+1, raw="...d")
        Bridge-->>Main: CandidateUpdate(seq=S3, rev=R+1)
        Note over Main: Delayed S2 arrives on Main Looper: seq S2 < lastCandidateSeq S3 -> dropped, no ack!
    else Case B: Main Looper receives S2 with NO intervening keystroke
        Main->>Bridge: ack_refined(R)
        Bridge->>Core: host.ack_refined(sid, R)
        Core-->>Bridge: true (promoted hold / advanced last_polled_gen)
        Bridge->>Bridge: promote staged_refined -> last_snapshot + collect remaining pages
        Bridge-->>Main: true
        Main->>Bridge: candidates(0, 24) [reads coherent refined items + diff_ranges + rev]
        Main->>Main: Render refined candidates & preedit
    end
```

**三层防竞态不变式**：

1. **后台绝不提前 ack 且绝不调用 `PageNext`**：`on_neural_refined` 严格调用 `AsyncEngineHost::poll_refined_unacked(sid, rev)`，仅将快照暂存至 `MobileState.staged_refined`，不覆写 `last_snapshot` / `all_candidates`，也不在后台线程执行多页拉取（避免提前抬高 `key_gen`/`last_polled_gen` 破坏未确认语义）。
2. **主线程确认即原子生效**：`RustSession.applyCandidateOnMain` 在主线程先验 `seq >= lastCandidateSeq`，对 `refinedNeedsAck == true` 同步调用 `core.ackRefined(revision)`；仅当返回 `true`（证明 `key_gen` 未被并发按键推进）时才将事件下发给 `WindInputImeService` 拉取并绘制新候选。若返回 `false`，直接丢弃过期精排帧。
3. **手指点按防跳变（Text-Stable Tap Selection）**：
   - `CandidateBarView` 在 `ACTION_DOWN` 时锁定按下的 `(pressedIndex, pressedText)`；若按下到抬手之间到达新候选帧且非清空态，视图将视觉重排暂存于 `pendingFrame` 至 `ACTION_UP`/`ACTION_CANCEL` 才刷新，按钮绝不在指尖下漂移；
   - 抬手时携带 `(index, expectedText, expectedRevision)` 调用 `WindCore::select_candidate_matching`：Rust 侧优先确认 `all_candidates[index].text == expectedText`，若因后台精排已移位则按精确文本重定位到新下标执行选择；若文本已完全消失且 `expectedRevision != last_revision` 则安全拒绝本次误点并重推最新候选，绝不误选错误整句。

---

## 4. Wave 3 `Pin/Hide` 候选长按硬控菜单（已落地）

Wave 3 候选栏硬控（`SQLite` v6 `candidate_overrides` + `.tigersync` v5 墓碑）已通过 `wind-android` UniFFI 与既有候选长按动态菜单通道完整接入，变更后立即经 `host.snapshot(session_id)` 重算并推送最新 `CandidateUpdate` 刷新 `CandidateBarView` 与 `ExpandedCandidatesWindow`：

- **动态长按菜单通道**：
  - `WindCore::candidate_menu(index: u32) -> Vec<CandidateMenuItemInfo>`（`label`, `action`, `enabled`）
  - `WindCore::candidate_menu_run(index: u32, action: String) -> bool`
  - `CandidateBarView.Listener.onCandidateLongPressed(index, expectedText)` 与 `ExpandedCandidatesWindow.Listener.onExpandedCandidateLongPressed(index, expectedText)` 均携带按下瞬间的候选文本，在 `WindInputImeService.showCandidateMenu` 按文本重定位下标后再拉取菜单，防止后台 Stage-2 重排导致对错误候选执行 `Pin/Hide`。
- **直连管理 UniFFI / Kotlin 会话 API**：`WindCore`、`ImeSession`、`RustSession` 与 `DeferredSession` 同步导出 `pinCandidate` / `unpinCandidate` / `hideCandidate` / `unhideCandidate` / `listCandidateOverrides`，供长按菜单及后续设置页词库管理直接调用。

**候选长按菜单动作映射表**：

| `action` 字符串 | 显示文案 | 适用候选范围 | 核心行为与刷新 |
| :--- | :--- | :--- | :--- |
| `"pin_candidate"`（兼容 `"move_top"` / `"pin_at:N"`） | `固顶此词`（已固顶非 `#1` 时显 `固顶首选`） | 正常 `DualTrack` 完整候选（`1..=24` 小写 ASCII `bare_code`） | 调用 `host.pin_candidate_at(scheme, bare_code, surface, 1)`（或 `pin_at:N` 指定 `1..=20` 位），简繁统一规范化入库后立即 `host.snapshot(sid)` 刷新候选条 |
| `"unpin_candidate"` | `取消固顶` | 当前 `(scheme, bare_code, canon_surface)` 已有 `Pin` 覆盖 | 调用 `host.unpin_candidate(scheme, bare_code, surface)` 写墓碑并立即 `host.snapshot(sid)` 恢复默认排序 |
| `"hide_candidate"` | `MohuZrm` 多字词：`屏蔽此词`；`Tiger` / 单字：`隐藏此词` | 非唯一候选（`total > 1`，唯一候选置灰禁用以防空列表） | `MohuZrm` 多字词走全局屏蔽 `hide_candidate(MohuZrm, None, surface)`（`*`），`Tiger` / 单字走单码隐藏 `hide_candidate(scheme, Some(bare_code), surface)`，同步清理旧习惯并立即 `host.snapshot(sid)` 刷新 |
| `"hide_candidate_here"` | `此码隐藏` | `MohuZrm` 多字词且具合法 `bare_code`（`total > 1`） | 仅写入单码隐藏 `hide_candidate(MohuZrm, Some(bare_code), surface)`，不触发全局 `*` 屏蔽 |
| `"delete"`（兼容 `"forget"` / `"reset"`） | `忘记习惯` | 常规中文/混排候选 | 清理当前方案下该候选（简体规范与原字面）及正增益单字习惯并 `host.snapshot(sid)` 刷新，不写入永久隐藏 |
| `"copy"` | `复制` | 全部候选（含补码态） | Kotlin 侧写入系统剪贴板 |

- **补码态菜单约束**：当 `amend_ui.phase != AmendPhase::Normal` 时，长按候选栏仅展示编码提示与 `复制`，并在 `candidate_menu_run` 内显式拦截 `Pin/Hide` 防误操作。
