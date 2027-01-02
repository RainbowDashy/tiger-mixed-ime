# 智能句中精修与 2 态字位放大镜规范（Smart Amend）

> [!IMPORTANT]
> 核心设计基线与不变量：
> 1. **架构前提**：本规范建立在无 `frozen_prefix` 冻结窗的全句动态词图解码器与 `SchemeLearningAdapter` + `LearningWriteGate` 学习写入门禁之上，无局部解冻状态机，且单字钉死修正直接闭环进入用户学习系统（同时对原地改码与边界重切实施零习惯污染隔离）。
> 2. **核心交互定案 — 纯确定性 2 态字位放大镜（`Normal ↔ SlotFocus`）**：采用 **「第 0 层：候选栏 Diff 高亮（1 键选整句）」+「第 1 层：稳态区疑点预警 + BOS 补偿双向异常定位」+「第 2 层：三层确定性导航（`Tab` 智能落点 / 词块跳跃 / 逐字步进 + 空闲 `→` 热接力）」+「第 3 层：`SlotFocus` 精确查表选字、补码、隔离 `SlotDraft` 逐字母退格改码与 `[` / `]` 精确边界重切」** 四层协同设计。**`Space` 与顶屏标点永远保持整句 WYSIWYG 上屏语义**，零模糊猜测、零粘性模式冲突。
> 3. **双方案全覆盖**：统一覆盖 `InputScheme::Tiger`（纯形码 2/3/4 码）与 `InputScheme::MohuZrm`（双拼声韵 `YY` + 虎码形码 `XX`），并在常用字分级、单码草稿提示与 `jx: 你 > 您` 保护上按方案精确特化。
> 4. **工程红线**：核心实现位于 `crates/tiger-types` 与 `crates/tiger-core`（`#![forbid(unsafe_code)]`、零平台耦合），未触发回改键时对 `NOLEARN` 全基准保持 **`0.00%` 准确率漂移**；`SlotFocus` 交互全程基于 `LocalSentenceModel` 局部窗口 `< 0.2 ms` 同步响应，不启动冗余后台神经任务，回到 `Normal` 态后无缝衔接 `AsyncEngineHost` Stage-2 神经精排。
> 5. **全端同步范围**：`tiger-types` 协议、`tiger-core`（`amend.rs` / `decoder.rs` / `session.rs` / `pool.rs` / `learning.rs`）、`tiger-wasm` + `web/` Web 演示、`tiger-cli` 调试命令，以及桌面三端（[docs/SHELL_DESKTOP.md](SHELL_DESKTOP.md)）与 Android 原生外壳（[docs/SHELL_ANDROID.md](SHELL_ANDROID.md)）。

相关规范：
- 虎码编码层与方案 A 零冲突键位：[docs/DESIGN.md](DESIGN.md)
- 端到端解码管线与因果瀑布流归因：[docs/METHODOLOGY.md](METHODOLOGY.md)
- 模型训练、量化与 `NOLEARN` 基线矩阵：[docs/TRAINING.md](TRAINING.md)
- 用户学习系统与 `LearningWriteGate` 契约：[docs/LEARNING.md](LEARNING.md)

---

## 1. 设计动机与四层协同分工

整句全二码输入（`Tiger 2code` 与 `MohuZrm`）大幅降低了击键长度，但在 8–20 字的长句中仍可能出现局部单字重码错、敲错字母或相邻字边界切分错。传统方案要么需要逐字长距离左移光标（平均 `5.46–7.97` 跳），要么引入不可预测的多状态全局跳转与模糊邻键猜测，带来较高的心智负担与误操作风险。

Smart Amend 通过 **纯确定性 2 态字位放大镜（`AmendPhase::{Normal, SlotFocus}`）** 将整句回改收敛为四层职责清晰、零惊讶的协同机制：

| 交互层 | 触发方式 | 视觉反馈 | 核心职责与设计原则 |
| :--- | :--- | :--- | :--- |
| **第 0 层：候选栏 Diff 高亮** | 正常打字自动显示 | 候选 `#2..#N` 中相对 `#1` 不同的字位加粗着色 | 覆盖近半数已在 `#2`/`#3` 的整句错，句末直接按 `2`/`3`（1 键上屏），零模式切换 |
| **第 1 层：稳态区疑点预警 + 双向异常定位** | 正常打字自动显示（稳态区）；按 `Tab` 时执行完整 `compute_plan_a_suspects` | 距句尾 `>= 6` 键（下限 `4` 键）的稳态区对 $D_i \ge \max(\text{warn\_threshold}, 0.08)$ 的字位绘制极淡点状下划线 | 余光提示高疑点字位，不干扰正在输入的句尾；按 `Tab` 时优先落到最热疑点簇左边界（BOS 补偿防句首误报） |
| **第 2 层：三层确定性导航** | `Tab` / `Shift+Tab` / `Shift+←/→` / `←/→` / 触屏点击字位 / 空闲 `→` 热接力 | 预编辑条切换为整句中文上下文，焦格展开为放大镜 `[字·码|]` | 1 键直达 `#1` 疑点、词块级跨步跳跃、逐字精确定位；钉死一字退回 `Normal` 后按 `→` 即可热接力跳入下一字位 |
| **第 3 层：`SlotFocus` 字位精修、隔离 `SlotDraft` 改码与边界重切** | 焦格内敲 `1-9` / `a-z` / `Backspace` / `[` `]` | 精确同码与辅码列表、`[✎ 码|]` 暖琥珀色原码草稿、`重切·↔` 相邻边界重切候选 | 严守**零模糊猜测**（仅精确词典查找）；单字母退格隔离在 `SlotDraft` 内不破坏词图；`[` / `]` 与 `↔` 零改键修正 `2+3 ↔ 3+2` 切分错 |

**两条不可违背的架构红线**：
1. **严禁 Naive Raw-Key Splice 补码破坏 `two_code_pass`**：向原始二码键流直接拼接第 3/4 码会使全句退出 `two_code_pass` 跌回 Pass 1 混打（关闭 `EdgePayload::ZhCompound2`、施加 `Stem2` 惩罚并收窄派生词表），导致 `Tiger 2code` 整句修复率暴跌 `-18pp ~ -22pp`。因此同字补码与选字钉死一律通过 **`SpanAuxConstraint` 词图锚定**保持原始键流完好；仅当用户显式进入 `SlotDraft` 改敲原始编码时，才通过 `replace_atom_key_interval` 原子替换该 span 的键区间（且 `Δlen == 0` 时天然保活 `two_code_pass`）。
2. **严禁任何模糊邻键猜测与隐式粘性模式**：`SlotFocus` 与 `SlotDraft` 候选只来自精确编码查表（`raw_code + aux` 或精确 `draft_raw`）；`Space` 与顶屏标点在任意状态下永远执行**整句 WYSIWYG 上屏**，绝不把 `Space` 挪作单字确认键。

---

## 2. 纯确定性 2 态字位放大镜 FSM（`Normal ↔ SlotFocus`）

### 2.1 状态与内部子视图定义

在非空闲的常规混输预编辑态（`InputMode::DualTrack`，允许前段存在已闭合英文胶囊）中，`Session` 维护极简的 2 态正交状态机 `AmendPhase`（由 `amend_session: Option<AmendSession>` 驱动），外加已钉死补丁栈 `pinned_patches: Vec<PinnedPatch>`、满码自动钉死一步回退记录 `last_slot_auto_pin_undo: Option<LastSlotAutoPinUndo>` 与热接力游标 `resume_next_span: Option<usize>`：

- **`AmendPhase::Normal`**（`amend_session == None`）：常规整句输入与候选展示。若存在 `pinned_patches`，携带 `SpanAuxConstraint` 锚定全句解码；若刚完成单字钉死且未键入其他新键，`resume_next_span` 保持武装并通过 `AmendUiState.resume_next_surface` 展示轻提示（如 `→ 改「蛋」`）。
- **`AmendPhase::SlotFocus`**（`amend_session == Some(sess)`）：字位放大镜活跃态，聚焦于 `sess.span_index`。依据 `sess.aux` 与 `sess.slot_draft` 呈现三种清晰的局部子形态（均属于同一 `AmendPhase::SlotFocus`）：
  1. **洁净焦格（`aux == ""` 且 `slot_draft == None`）**：候选栏给出该字位的 Plan-A 混淆备选（`替字·钉死`）、精确同码字（`同码·钉死`），以及紧邻字对的精确重切候选（`重切·↔`）；支持 `a-z` 追加辅码、`[` / `]` 移动 1 字母切分边界、`Backspace` 进入 `SlotDraft`。
  2. **辅码过滤（`!aux.is_empty()` 且 `slot_draft == None`）**：候选栏按 `raw_code + aux`（`allow_rare = true` 生僻字逃生舱）精确过滤并重排（`+{aux}·钉死`）；敲满额（`raw_code.len() + aux.len() == 4`）自动钉死 `#1` 并退回 `Normal`（同时记录 `last_slot_auto_pin_undo` 与 `resume_next_span = Some(span_index + 1)`）。
  3. **隔离原码草稿（`slot_draft == Some(SlotDraft)`，`editing_raw == true`）**：由洁净焦格按 `Backspace` 进入，在独立草稿缓冲 `draft_raw` 内逐字母退格或改码（**绝不向 `Session.atoms` 写入中间 1 键草稿**）；候选栏严格按 `draft_raw` 精确查表（`{draft_raw}·改码`）。

```mermaid
stateDiagram-v2
    [*] --> Normal
    Normal --> SlotFocus: "Tab (#1 suspect or tail) / Left (rightmost) / Shift+Left (rightmost chunk) / FocusAmendSpan"
    Normal --> SlotFocus: "Right or Shift+Right when resume_next_span armed (hot-relay)"
    Normal --> SlotFocus: "Backspace when last_slot_auto_pin_undo present (revert final aux key)"
    SlotFocus --> SlotFocus: "Tab / Shift+Tab / Shift+Left / Shift+Right (word-chunk jump)"
    SlotFocus --> SlotFocus: "Left / Right (char step) / FocusAmendSpan / PagePrev / PageNext"
    SlotFocus --> SlotFocus: "a-z (aux filter < max_aux) / [ or ] (1-letter boundary nudge)"
    SlotFocus --> SlotFocus: "Backspace (pop aux -> enter SlotDraft -> pop draft letter)"
    SlotFocus --> SlotFocus: "SlotDraft CJK auto-splice when draft_raw.len() == orig_raw.len()"
    SlotFocus --> Normal: "1-9 (pin char / apply reseg / splice draft & arm resume_next_span)"
    SlotFocus --> Normal: "a-z reaches max_aux (auto-pin #1, save undo & arm resume_next_span)"
    SlotFocus --> Normal: "Right / Shift+Right at end (or Right confirms +aux & arms resume_next_span)"
    SlotFocus --> Normal: "Backspace on empty SlotDraft (atomic delete span -> Normal or Idle)"
    SlotFocus --> Normal: "Escape (exit SlotFocus, keep earlier pinned_patches)"
    SlotFocus --> [*]: "Space / punct (WYSIWYG whole-sentence commit) / Enter (raw ASCII)"
    Normal --> [*]: "Space / punct / 1-9 / Enter / Escape (clear buffer)"
```

### 2.2 三层确定性导航规范

1. **第 1 级：智能疑点落点（`Normal` → `Tab`）**
   - `enter_amend_from_normal(..., AmendEntryKind::SmartTab)` 先剥离顶层 `FastPhrase` 获取纯词图基线，再运行 `compute_plan_a_suspects` 与 `compute_word_chunks`。
   - 优先落入 `plan_a.top_suspect`（满足 `is_hot` 的最高分疑点簇左边界）；当整句健康无疑点（`top_suspect == None`）时，退回最右可编辑 CJK span（`spans.iter().rposition(is_editable_cjk_span)`）；若全句无可编辑汉字（如纯英文/单键尾），保持 `Normal` 并返回轻提示 `warning = "无可编辑字位"`。
   - **连续热簇左缘吸附**：当相邻多个字位同属高疑点热簇（如 OOV 双字错 `奇蛋`）且相邻前一位亦满足 `is_hot` 与分值/分歧度近邻条件（`hot_score >= peak_score - 2.0` 或二者 `disagreement >= 0.08` 且差值 `<= 0.05`）时，`top_suspect` 向左步进至簇首（如 `奇`），确保用户改完首字后按 `→` 顺手从左到右热接力改完下一字（`蛋`）。
2. **第 2 级：确定性词块跳跃（`Tab` / `Shift+Tab` / `Shift+←` / `Shift+→`）**
   - `compute_word_chunks(spans, dict, lm, pack_overlay)` 将整句 span 划分为确定性词块起点列表（`Vec<usize>`）：
     - 连续汉字 span 在相邻双字凝聚度 `pair_cohesion >= 0.90`、或 3/4 字整词权重 `>= 0.90`（含 2+1 前瞻 3 字词）时归入同一词块（单块上限 4 字），并在右侧双字凝聚显著更强（`right_pair >= 0.90 && right_pair > left_pair + 0.15` 且无整词覆盖）时在更强词头处切分；
     - 非汉字 span 与凝聚度跌落处开启新词块（例如 `比如说我用二码打奇蛋物语` 划分为 `[0("比如说"), 3("我用"), 5("二码"), 7("打"), 8("奇"), 9("蛋"), 10("物语")]`）。
   - **按键语义**：
     - `Normal` 态：`Shift+←` 直接跳入最后一个词块起点（`AmendEntryKind::RightmostChunk`）；`Shift+Tab` 执行常规候选反向翻页（`PagePrev`）。
     - `SlotFocus` 态：`Tab` 按 `next_word_chunk_wrapping` 循环跳至下一词块起点（若当前已有 `aux`，先钉死 `#1` 再跳向下一疑点或下一词块；若在有效 `SlotDraft`，先原子替换再跳至下一词块）；`Shift+Tab` 按 `prev_word_chunk_wrapping` 反向循环；`Shift+←` 向左跳至上一词块起点（左端钳制到 `0`）；`Shift+→` 向右跳至下一词块起点，已在末词块时提交有效 `aux`/`SlotDraft` 并退出到 `Normal`。
3. **第 3 级：逐字步进（`←` / `→`）、O(1) 点击直达与空闲 `→` 热接力**
   - `Normal` 态按 `←`（`AmendEntryKind::Rightmost`）落到最右 span（`top_span_len - 1`）；触屏/脚本发送 `KeyAction::FocusAmendSpan { span_index }` 一步直达 `span_index.min(top_span_len - 1)`。在 `SlotFocus` 内点击同一槽保持当前未定 `aux`/`SlotDraft` 不误清；点击不同槽时若存在 pending `aux` 则先钉死 `#1` 重解再切焦，若存在有效 `SlotDraft` 则先写回重解（并按区间平移定位）再切焦，仅对无/无效 1 键草稿轻量丢弃并切焦。
   - `SlotFocus` 态按 `←` 退至 `span_index.saturating_sub(1)`（丢弃未定 `aux`/`SlotDraft`）；按 `→`：
     - 若 `aux` 非空：钉死 `#1` 并退回 `Normal`，武装 `resume_next_span = Some(span_index + 1)`；
     - 若在有效 `SlotDraft`：原子替换编码后直接步进至 `cur_idx + 1`（或句尾退出回 `Normal`）；
     - 其余情况（洁净焦格或未完成草稿）：丢弃未完成草稿并步进至 `span_index + 1`，已在最右 span 时退出回 `Normal`。
   - **空闲 `→` 热接力（`resume_next_span`）**：在 `SlotFocus` 中通过 `1-9` 选字、敲满辅码自动钉死、`→` 确认辅码、选用 `重切·↔`（相邻对武装 `rc.right_span_idx + 1`，单槽 `4 → 2+2` 武装 `rc.right_span_idx + 2`）或选定 `SlotDraft` 候选（武装 `new_sp_idx + 1`）回到 `Normal` 时，会话保持在常规态（不卡在粘性模式，直接打字母即可续写句子），同时 `AmendUiState.resume_next_surface` 暴露下一字面提示（如 `→ 改「蛋」`）。此时轻按 `→` 或 `Shift+→` 即刻切入 `SlotFocus` 聚焦该下一字位；任意其他按键（非 `Right`/`ShiftRight`）立即清零 `resume_next_span`。

### 2.3 隔离 `SlotDraft` 单字母退格与原地改码

当错误来自敲错编码（如将 `mz` 误敲为 `mx`）而非同码重码时，用户在洁净 `SlotFocus` 内按 `Backspace` 进入隔离草稿 `SlotDraft { orig_raw_range, orig_raw, orig_is_cjk, draft_raw }`：

1. **三段式退格节奏（以 2 码字 `mx` 为例，全程不污染 `Session.atoms`）**：
   - 第 1 次 `Backspace`：`mx|` → 进入 `SlotDraft`，`draft_raw = "m"`，`editing_raw = true`（UI 焦格显 **`[✎ m|]`**；`Tiger` 下展示 1 码 `Single1` 精确候选，`MohuZrm` 下提示 `"继续输入第 2 码"`）。
   - 第 2 次 `Backspace`：`m|` → `draft_raw = ""`（UI 焦格显 **`[✎ |]`**，提示再按 `Backspace` 删字）。
   - 第 3 次 `Backspace`（空草稿）：调用 `delete_atom_key_interval` 原子删除 `orig_raw_range`，通过 `shift_pinned_patches_after_splice` 平移后续补丁，干净退回 `Normal`（若整句缓冲清空则退回 `Idle`）。
2. **精确查表与零模糊猜测**：
   - `build_draft_span_candidates` 严格以 `draft_raw` 查表（`allow_single1 = draft_raw.len() == 1` 且仅取 `SpanKind::Single1`，`allow_rare = draft_raw.len() >= 3`，`MohuZrm` 1 键返回空并附轻提示），绝不做编辑距离或相邻键模糊猜测，同时强制执行 `Tiger jx != 您` 与 `UserStore` `Hide` 过滤。
3. **等长自动写回与非 CJK 段兼容**：
   - CJK 草稿敲入小写字母至 `draft_raw.len() == orig_raw.len()`（例如 `mx` → `⌫` → `m` → `z` → `mz`，`Δlen == 0`）时，自动调用 `splice_slot_draft_into_atoms` 经 `replace_atom_key_interval` 原子写回 `Session.atoms`，重解并保持在更新后的 `SlotFocus` 焦格上，天然保活 `two_code_pass`。
   - 处于 2 码整句体制（`base_used_two_code && orig_raw.len() == 2`）并在 `draft_raw.len() == 1` 时直接按 `1-9` 选用某个虎码一简字时，`resolve_draft_splice_code` 自动将其展开为该字的 2 码（`stem2` 或 `optimal_sentence_code(..., true)`），以 `Δlen == 0` 写回原流防止退化回 Pass 1。
   - 聚焦在英文/标识符段（`!orig_is_cjk`）进入 `SlotDraft` 时，允许输入 ASCII 字母数字与 `_ - . '`（上限 24 字符），由 `replace_atom_key_interval` 完整保留 `Verbatim` / `Cap` / `Dual` / `Ident` 原子边界。
4. **原地改码零习惯污染**：
   - 在 `SlotDraft` 中选字或自动写回时，先将**新编码**写入 `Session.atoms` 并重解，**仅当选中字不等于新编码下的自然 `#1` 时**，才在新编码区间上创建 `PinnedPatch`。绝不把旧误敲码记录为习惯修正或负反馈。

### 2.4 精确重切（`重切·↔` 与 `[` / `]` 1 字母边界微调）

当两相邻汉字 span 发生编码切分偏移（如 `2+3 ↔ 3+2`、`3+1 ↔ 2+2`、`3+3 ↔ 2+4`）而原始按键完全正确时，无需退格重打：

1. **自动重切候选（`build_resegment_candidates`）**：
   - 仅在洁净 `SlotFocus`（`aux == ""` 且 `!editing_raw`）时运行；检查 `(span_index - 1, span_index)` 与 `(span_index, span_index + 1)` 两组相邻可重切 CJK span（`is_resegmentable_cjk_span` 允许 1..=4 键小写 CJK，跳过已被 `pinned_patches` 覆盖的区间），要求合并总键长在 `4..=7` 内；当焦格本身为 4 字节中文全码单槽（`raw_code.len() == 4`）时，额外检查单槽 `4 → 2+2` 拆回两个 2 码字（如魔虎 `bahb(八) → ba+hb(把候)`）。
   - 枚举所有异于当前左长且左右新码长均落在 `2..=4` 的精确切分点（单 4 码槽固定 `2+2`），经 `score_resegment_split` / `score_single4_split_2_2` 在双方词典活跃条目（尊重 `is_active_amend_entry`、`Tiger jx != 您`、`MohuZrm !cruise_only_prefix` 及单字/双字/全局 `*` `Hide` 规则）上用 `LocalSentenceModel` 局部打分选出最优字对，去重后将 Top 1–2 条以注释 **`重切·↔`** 追加在单字候选之后。
   - 按数字选定某条 `重切·↔` 后，调用 `apply_resegment_patches` 在原键流上落地左右两条 `ExactSurface` 锚定补丁（**零改原始键**、`2+2` 切分置 `preserve_two_code_regime = true`、`suppress_learning = true` 零习惯污染），武装 `resume_next_span = Some(rc.right_span_idx + if rc.left_span_idx == rc.right_span_idx { 2 } else { 1 })`（单槽 `4 → 2+2` 跳过新拆出的右字，直接指向其后一字）并退回 `Normal`。
2. **`[` / `]` 1 字母边界微调（`handle_boundary_nudge`）**：
   - 在洁净 `SlotFocus` 中按 **`[`** 将边界向左移 1 字母（`abc|de → ab|cde`），按 **`]`** 将边界向右移 1 字母（`ab|cde → abc|de`）；优先作用于 `(i, i + 1)`，不可用时回落 `(i - 1, i)`。
   - 若切分后码长越出 `2..=4` 则提示 `"无法移动切分边界"`，若任一侧无有效词典编码则提示 `"切分后无有效编码"`；若已有 `aux` 非空则拒绝并提示 `"补码中不支持移动切分边界"`。
   - 成功后通过 `apply_resegment_patches`（`suppress_learning = true`）落地新切分并刷新留在 `SlotFocus` 以便继续细调。

### 2.5 全状态 × 全按键迁移矩阵

| 当前状态 | `Tab` | `Shift+Tab` | `Shift+←` / `Shift+→` | `←` / `→` | `[` / `]` | `a-z`（小写） | `1-9` | `-`/`=`/`PgUp`/`PgDn` | `Space` / 顶屏标点 | `Backspace` | `Esc` | `Enter` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Idle`** | 透传 | 透传 | 透传 | 透传 | 直出标点 | 进入 `DualTrack` | 直出数字 | 透传/直出 | 直出空格/标点 | 退格并记上屏后回滚 | 透传 | 透传 |
| **`Normal`（正常预编辑）** | 进入 `SlotFocus` 落 `#1` 疑点（健康句落最右可修 CJK span；无则提示 `无可编辑字位`） | `PagePrev` 反向翻页 | `Shift+←`：进 `SlotFocus` 落最右词块起点；<br>`Shift+→`：若 `resume_next_span` 已武装则热接力进 `SlotFocus`，否则句尾无操作 | `←`：进 `SlotFocus` 落最右 span；<br>`→`：若 `resume_next_span` 已武装则热接力进 `SlotFocus`，否则句尾无操作 | 常规顶屏标点 | 正常追加编码（清 `last_slot_auto_pin_undo` / `resume_next_span`） | 选整句或前段**直接上屏** | 常规翻页（`Verbatim`/`Cap` 下 `-`/`=` 原字符） | 正常**整句上屏**（+ 标点），结算 `pinned_patches` 学习 | 若 `last_slot_auto_pin_undo` 存在：撤回最后 1 码并恢复 `SlotFocus`；<br>否则删句尾 1 原子并修剪越界补丁 | 若 `last_slot_auto_pin_undo` 存在：撤销刚闭合补丁留在本句；<br>否则清空预编辑与全部补丁（**0 写库**） | 原样提交 ASCII（**0 写库**） |
| **`SlotFocus`（洁净：`aux == ""`）** | 跳至下一词块起点（循环） | 跳至上一词块起点（循环） | `Shift+←`：上一词块（左端停 `0`）；<br>`Shift+→`：下一词块，末词块退出回 `Normal` | `←`：左移 1 字；<br>`→`：右移 1 字，最右退出回 `Normal` | 1 字母边界左移 `[` / 右移 `]`（保持留在 `SlotFocus`） | 可修 CJK（2/3 码）：精确过滤 `raw+aux`（`allow_rare=true`）；满 4 码自动钉死 `#1` 回 `Normal` 并武装热接力；0 匹配拒接并提示 `+{aux} 无匹配`；非 CJK 或已满 4 码拒接 | 选单字钉死（`digit_pins_only=true`，**不上屏**）或选 `重切·↔` 落地重切，武装 `resume_next_span` 回 `Normal` | 纯内存翻页当前字位/重切候选 | 采纳当前整句立即**整句上屏**（+ 标点） | 进入隔离 **`SlotDraft`**，从当前 span 原始编码弹出 1 字母（不改 `atoms`） | 退出 `SlotFocus` 回 `Normal`（保留更早已钉死补丁） | 清空补丁并原样提交 ASCII（**0 写库**） |
| **`SlotFocus`（补码中：`!aux.is_empty()`）** | 钉死当前 `#1` 并基于重解结果开下一焦格（优先下一疑点，否则下一词块） | 丢弃未定 `aux`，反向跳上一词块 | `Shift+←`：丢弃 `aux` 跳上一词块；<br>`Shift+→`：有下一词块则跳去，否则钉死 `#1` 退回 `Normal` | `←`：丢弃 `aux` 左移 1 字；<br>`→`：钉死 `#1` 回 `Normal` 并武装 `resume_next_span` | 拒绝并提示 `补码中不支持移动切分边界` | 追加下一辅码（总长上限 4 码）；满额自动钉死 `#1`、保存 `last_slot_auto_pin_undo`、武装 `resume_next_span` 回 `Normal`；0 匹配拒接保留原 `aux` | 钉死第 `k` 个单字候选，**不上屏**，武装 `resume_next_span` 回 `Normal` | 纯内存翻页当前辅码候选 | 钉死当前 `#1` 预览并立即**整句上屏**（+ 标点） | 弹出最后 1 码 `aux` 退回洁净 `SlotFocus` | 放弃未定 `aux` 退回 `Normal` | 清空补丁并原样提交 ASCII（**0 写库**） |
| **`SlotFocus`（改码草稿：`editing_raw == true`）** | 若草稿有效（CJK `len >= 2` 或非 CJK 非空）：写回 `atoms` 并跳下一词块；否则放弃草稿跳下一词块 | 放弃草稿，反向跳上一词块 | `Shift+←`：放弃草稿跳上一词块；<br>`Shift+→`：有下一词块则放弃并跳去，末词块有效草稿写回并回 `Normal` | `←`：放弃草稿左移 1 字；<br>`→`：有效草稿写回并移至 `cur+1`（句尾回 `Normal`）；无效草稿丢弃并右移/退出 | CJK 草稿忽略提示；非 CJK 草稿视字符集处理 | CJK：追加小写（达 `orig_raw.len()` 自动写回并留 `SlotFocus`）；非 CJK：追加字母数字及 `_ - . '`（上限 24） | CJK：写回新编码（2 码句 1 键字自动展为 2 码），仅异于新自然 `#1` 时钉死，武装热接力回 `Normal`；非 CJK：作为字符录入草稿 | CJK 草稿纯内存翻页；非 CJK 草稿 `-` 作为字符录入 | 空草稿删该 span 后整句上屏；0 匹配 1 键 CJK 弃草稿原句上屏；其余写回后**整句上屏**（+ 标点） | `draft_raw` 非空：再弹出 1 字母；<br>`draft_raw` 为空：原子删除该 span，平移补丁，干净退回 `Normal`（空缓冲回 `Idle`） | 放弃草稿退出 `SlotFocus` 回 `Normal`（原 `atoms` 零变更） | 清空草稿与补丁并原样提交 ASCII（**0 写库**） |

**`SlotFocus` 通用护栏**：
- **非法/未定义字符兜底**：CJK 焦格/草稿下 `A-Z`、`0`、`'`、`` ` ``、`/` 与超界数字均在 `SlotFocus` 内消费忽略并附轻提示，严禁透传进入 `CapSpan` / `VerbatimSpan` / `TailIdent`。
- **子模式互斥**：`InputMode::QuickSymbol`、`InputMode::ReverseLookup`、未闭合 `InputMode::VerbatimSpan` 与活跃 `InputMode::CapSpan` 期间不进入 `SlotFocus`；句中前段已闭合英文胶囊后句尾回归 `DualTrack` 时完全支持正常进入。
- **每次聚焦切换、修改 `aux`/`draft_raw`、或执行边界微调时，立即重置 `page_index = 0`**。

---

## 3. 算法、词图锚定与异步运行架构

### 3.1 第 0 层 Diff 与第 1 层稳态预警 / BOS 补偿双向异常定位（`amend.rs`）

1. **第 0 层：候选栏 Diff 高亮（`compute_text_diff_ranges` / `populate_candidate_diff_ranges`）**
   - 在 `apply_fast_phrases` 与 `apply_post_filters`（繁转、`pangu_spacing`、去重）全部完成后，对所有完整整句候选 `#2..#N`（排除 `consumed_keys < active_key_count` 与 `FastPhrase` / `QuickSymbol` / `PinyinLookup`）以 Unicode 标量数组（`Vec<char>`）对比 `#1` 计算 `Vec<TextDiffRange>`（同长线性扫描，变长剥离公共前后缀后 LCS，复杂度受 `am * bn <= 4096` 保护）。
   - 所有跨端前端（Web / Desktop / Android）必须按 Unicode 标量值映射（绝不按 UTF-16 码元切片），天然保证 CJK Ext B–G 四字节字符安全。
2. **第 1 层 A：正常打字稳态区极速预警（`compute_steady_zone_suspect_mask`，`< 2 us`，零 LM 查表）**
   - 仅扫描距句尾至少 `tail_guard_keys.max(4)`（默认 `6` 键）的可修未钉死 CJK span；
   - 基于最多 24 条完整整句候选的 Softmax 后验 $p_k = \frac{\exp(s_k - s_0)}{\sum_j \exp(s_j - s_0)}$ 聚合精确键区间 `[sp_start, sp_end)` 投票（虎码 `jx: 你` 将 `您` 归并计为同意），当分歧度 $D_i = (1 - P_{\text{agree}}).\text{clamp}(0, 1) \ge \max(\text{warn\_threshold}, \text{MIN\_DISAGREEMENT})$（默认 `0.25`，噪声下限 `MIN_DISAGREEMENT = 0.08`）时置 `suspect_level = 1`。
3. **第 1 层 B：按 `Tab` 时的完整疑点与双向异常定位（`compute_plan_a_suspects`）**
   - **噪声底线截断**：凡 `raw_disagreement < MIN_DISAGREEMENT (0.08)` 一律归零，防止极小概率尾噪（如高频常用字 `我` 出现 `1%` 备选 `俄`）盖过真正 OOV 或孤立误码字。
   - **BOS 补偿双向局部异常度（`bidir_anomaly`）**：利用 `LocalSentenceModel` 计算每个未钉死可修 span 的负步长惊奇度 `surp = -base_step_scores[i]`，并施加四项结构补偿：
     1. **BOS 句首补偿**：当 `span_idx == 0 && !has_history && has_right_link`（句首无历史且与右侧成词/强 bigram，如 `比如说` 中的 `比`）时 `surp -= 2.5`，根治句首单字无先验导致的误报；
     2. **左右成词/孤立调整**：左右均成词（`coh >= 0.85`）减 `2.2`、单侧成词减 `1.2`、双侧均无词/强 bigram 链接加 `2.2`；右侧无强链接且右步分 `< -6.5` 时按 `0.25 * (-right_score - 5.5)` 反向传导；
     3. 叠加孤立字惩罚 `base_iso_penalties[i]` 与词典排名对数微调 `0.15 * ln(dict_rank)` 得 `bidir_anomaly`；
     4. 判定热疑点：`is_hot = disagreement >= MIN_DISAGREEMENT (0.08) || bidir_anomaly >= HOT_ANOMALY_THRESH (6.8)`，综合排序分 `hot_score = 12.0 * disagreement + (bidir_anomaly - 4.0).max(0.0)`，热簇向左吸附至左缘产生唯一 `top_suspect: Option<usize>`。

### 3.2 `LocalSentenceModel` 精确局部打分与方案感知词典分级

- **`LocalSentenceModel`**（[amend.rs](../crates/tiger-core/src/amend.rs)）：一次性预计算全句各 span 的前缀 LM 状态（`tokens`、`zh_tail`、`fg_hist`、连续 CJK run 边界 `run_bounds`、基准步分、孤立惩罚、EOS 与 `committed_history` `Cache-LM`）。每次评估 1 字或 2 字（重切）替换仅重算受影响窗口 `[lo .. (hi + 6).min(run_end)]` 的精确差值（同步计入 `PackOverlay`、5-gram/3-gram 孤立惩罚、句尾 EOS、`Cache-LM` 与 `UserStore` 习惯/双字增益），保证 `SlotFocus` 单字候选、`SlotDraft` 草稿候选与 `重切·↔` 排序均在 **`< 0.2 ms`** 内完成。
- **方案与编译态感知词典分级（`TigerDict::is_active_amend_entry`）**：
  - `Tiger`：在 `core.tigerdict` v5 零拷贝编译态下行级 `DictEntry.weight == 0`，统一由 `dict.entry_weight(e)` 回查字级 `char_max_weight(e.ch)`，要求 `!e.cruise_only_prefix && entry_weight(e) > 0`；
  - `MohuZrm`：使用每读音权重，要求 `e.weight > 0 && !(e.weight <= 1 && char_max_weight(e.ch) >= 1000)`，拦截 3/4 码桶中的罕见多音次读音；在 `SlotFocus` 显式输入 `aux` 或 `SlotDraft` 达到 3+ 码时开启 `allow_rare = true` 生僻字逃生舱。

### 3.3 `SpanAuxConstraint` 词图锚定解码与 6 条硬规则

```rust
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ConstraintKind {
    AuxPrefix { aux_keys: String, allow_rare: bool },
    ExactSurface { surface: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SpanAuxConstraint {
    pub raw_start: usize,
    pub raw_end: usize,
    pub kind: ConstraintKind,
    pub preserve_two_code_regime: bool,
}
```

接入 [decoder.rs](../crates/tiger-core/src/decoder.rs) 的 6 条硬规则：
1. **零侵入挂载**：`ExtraScoringContext.amend_constraints: &'a [SpanAuxConstraint]` 为空时指纹 `amend_constraints_fingerprint == 0`，热路径零分叉，`NOLEARN` 零漂移。
2. **全边类型区间冲突抑制**：`populate_lattice_edges`（覆盖 `Zh`、`ZhCompound2`、`ZhPhrase`、`CustomPhrase`、`EngAuto`、`Tail` 及 `Cap`/`Verbatim`/`Ident`/`Pinyin`）凡非锚定边与任意约束区间重叠（`overlaps_any_constraint`），一律抑制。
3. **锚定边豁免**：受约束发射的 `EdgePayload::Zh` 标记 `is_amended = true`、`dict_rank` 重排且 `tier_delta = 0.0`、`rank_penalty = 0.0`，豁免槽位截断与 `edge_node_limit`。
4. **保活 `two_code_pass`**：保持原始 `LatticeSegment::Dual.keys` 长度不动，并在 `detect_two_code_signature` 中对 `preserve_two_code_regime && raw_end - raw_start == 2` 的约束保持 `eligible = true`。
5. **显式补码 `jx: 您` 豁免**：对落入约束区间的边豁免 `nin_demotion` 与 Stage-2 `flips_ni_to_nin`，尊重当次显式修正（学习门禁仍严防 `jx -> 您` 入库）。
6. **LIFO 可满足性降级**：若极端冲突导致 `unique_hyps.is_empty()`，按 LIFO 丢弃最新约束重试并回传 `DecodeOutput.surviving_amend_constraints`，`Session::reconcile_surviving_patches` 同步截断，绝不返回空候选。

### 3.4 `AsyncEngineHost` 异步路由与缓存一致性

重构后的 2 态 FSM 令异步并发模型极大简化（[pool.rs](../crates/tiger-core/src/pool.rs)、[session.rs](../crates/tiger-core/src/session.rs)）：

1. **单一正常载荷，零 `ExactDecodeCache` 交叉污染**：`SlotFocus` 全部候选计算在 `< 0.2 ms` 内同步完成（`neural_pending = false`），`capture_pending_neural_input`、`commit_refined_neural_output` 与 `refine_pending_neural` 均在 `self.amend_session.is_some()` 时直接返回 `None`；后台 worker 仅处理 `Normal` 态整句 Stage-2 神经精排（携带当前 `pinned_patches` 的 `amend_constraints`）。
2. **`action_needs_unchanged_full_decode` 精确路由**：
   - **`Normal` 态**：`Tab`、`Left`、`ShiftLeft`、`FocusAmendSpan`（以及 `resume_next_span.is_some()` 时的 `Right`/`ShiftRight`）在 `DualTrack` 下返回 **`true`（Path A Join）**，确保进入 `SlotFocus` 时的基线句子、Plan-A 疑点与字位切分始终基于最新 Stage-2 神经精排而非过期 Stage-1；
   - **`SlotFocus` 态**：仅 `Space` 与顶屏标点返回 **`true`（Path A 整句提交）**；其余所有导航键（`Tab`/`ShiftTab`/`Left`/`Right`/`ShiftLeft`/`ShiftRight`/`FocusAmendSpan`）、选字 `1-9`、翻页、辅码 `a-z`、改码草稿字符、`[`/`]`、`Backspace`、`Esc`、`Enter` 一律返回 **`false`（本地 Path B 即时响应）**。
3. **奇键豁免门控与叶锁纪律**：`pool.rs` 的 `odd_key_exemptions` 显式校验 `!was_in_amend && !session.in_amend_mode()`；所有补码状态归属 `entry.session` 内部，不引入任何新锁。
4. **全路径缓存指纹与生命周期**：`FullCacheKey`、`PrefixBeamState` 与边级缓存复用均携带 `amend_fp: u64`；`pinned_patches` 变更时自动失效重解，回到 `Normal` 继续追加新键后恢复 `PrefixReuse` 增量复用。`reset` / 切方案 / 关闭 `enable_smart_amend` 清空全部补码态与补丁；`handle_sequence_fast` 在 `in_amend_mode() || !pinned_patches.is_empty()` 时退回逐键 `handle_key`。

### 3.5 `tiger-types` 协议、WASM / Web Demo 与 `tiger-cli`

1. **`crates/tiger-types/src/lib.rs` 核心类型**（全部新增字段带 `#[serde(default)]`）：
   - `KeyAction` 完整导航变体：`Tab`、`ShiftTab`、`Left`、`Right`、`ShiftLeft`、`ShiftRight`、`FocusAmendSpan { span_index: usize }`。
   - `AmendPhase`：`Normal`、`SlotFocus`。
   - `PreeditFocusKind`：`None`、`SlotFocus`、`EditingRaw`、`Pinned`。
   - `PreeditSegment`：`display`、`raw`、`surface`、`style`、`badge`、`suspect_level: u8`、`focus_kind: PreeditFocusKind`、`span_index: Option<usize>`。
   - `AmendUiState`：`phase`、`aux_keys`、`focus_span_index: Option<usize>`、`pinned_count: usize`、`warning: Option<String>`、`digit_pins_only: bool`、`can_amend: bool`、`focus_surface: String`、`focus_raw_code: String`、`editing_raw: bool`、`resume_next_surface: Option<String>`。
   - `DecodeConfig` 展示开关（不参与 `config_fingerprint`）：`enable_smart_amend`（`true`）、`enable_suspect_underline`（`true`）、`suspect_warn_threshold`（`0.25`）、`suspect_tail_guard_keys`（`6`）。
2. **Web Demo (`web/index.html` + `web/worker.js`)**：
   - `Normal` 态渲染编码段 + 稳态点状下划线 + `resume_next_surface` 轻提示；`SlotFocus` 态切换为整句中文上下文 + `[字·码|]` / `[✎ 码|]` 焦格，支持 `Tab` / `Shift+Tab` / `←` / `→` / `Shift+←` / `Shift+→` / `[` / `]`，空闲态透传不拦截浏览器焦点；
   - `web/worker.js` 仅在 `Normal` 态对 `neural_pending == true` 调度 180 ms 后台精排，`SlotFocus` 下零冗余调度；`diff_ranges` 强制使用 `Array.from(cand.text)` 按 Unicode 标量切片。
3. **`tiger-cli decode --script`**：
   - 支持令牌 `<TAB>`、`<S-TAB>`/`<SHIFTTAB>`、`<LEFT>`、`<RIGHT>`、`<S-LEFT>`/`<SHIFTLEFT>`、`<S-RIGHT>`/`<SHIFTRIGHT>`、`<FOCUS:N>`、`<BS>`、`<ESC>`、`<1>`–`<9>`、`<PGUP>`/`<PGDN>`、`<SPC>`、`<RET>`，逐步打印 `[字·码|]` / `[✎ 码|]` / `=已钉死` / `码?` / `(→改「X」)` 预编辑标记、`AmendUiState` 摘要与 `*差异字*` Diff 高亮。

---

## 4. `PinnedPatch` 与 `LearningWriteGate` 用户学习闭环

### 4.1 预编辑态补丁收集、撤回同步与学习隔离

`Session` 以不可变全句原始键偏移区间 `raw_key_range: Range<usize>` 为主键维护 `pinned_patches: Vec<PinnedPatch>`：

```rust
struct PinnedPatch {
    raw_key_range: Range<usize>,
    constraint: SpanAuxConstraint,
    original_rejected_surface: String,
    cascade_merge: Option<CascadeMergeInfo>,
    score_gap: Option<f64>,
    aux_len: u8,
    suppress_learning: bool,
}
```

**五条学习安全与零污染契约**：
1. **预编辑态严格零写库**：`SlotFocus` 内的任何探索、翻页、试辅码、`SlotDraft` 退格、边界微调，以及 `Esc` / `Enter` 放弃，SQLite 与内存学习热缓存写入次数严格为 **`0`**。
2. **原地改码零旧码污染**：`SlotDraft` 改敲编码经 `splice_slot_draft_into_atoms` 先修改 `Session.atoms`（同时删除重叠补丁、平移右侧补丁）；仅当用户在新编码下手动选了异于新自然 `#1` 的候选时才在新编码区间上创建 `PinnedPatch`，绝不把敲错的旧码写入负反馈或习惯表。
3. **边界重切零习惯污染**：`重切·↔` 与 `[` / `]` 落地的新切分补丁均显式标记 **`suppress_learning = true`**；`project_pinned_patches_to_amends` 与 `amend_pre_surface_for_range` 严格跳过 `suppress_learning == true` 的补丁。
4. **同位二次修正与级联归并**：同位重叠覆盖保留最早一条补丁的 `original_rejected_surface`（改回原字自动移除补丁，净零学习）；单字钉死带动紧邻 1–2 字共同改对时经 `attach_cascade_merge` 归并为 `CascadeMergeInfo`；提交期相邻独立补丁（2–6 字纯汉字）自动合并为联合 `AmendCorrection`。
5. **虎码 `jx: 你 > 您` 绝对隔离**：即使当次显式补码输出了 `您`，`project_pinned_patches_to_amends` 与 `LearningWriteGate::plan_amend_correction_with_blocked_neighbors` 双重拦截 `Tiger + "jx" + "您"` 写入 2 码习惯库。

### 4.2 提交期消费、`CommitUndoRecord` 与单次时钟不变式

在 `Session::record_and_commit_candidate` 中：
- 仅在最终提交（`Space` / 标点 / 正常态选整句 / 前段上屏消费对应区间）时将有效 `pinned_patches` 投影为 `Vec<AmendCorrection>`（无 `"mohu_zrm:"` 前缀纯小写 `bare_code`；单字取原码、多字取 `fill_canonical_2code`；提交期实时解析 `left_cjk`；`aux_len` 区分 `0 = digit_pick` / `1 = aux1` / `2 = aux2`；`regime_tag = engine_regime_tag(engine, is_two_code)`）。
- `CommitLearningPlanner` 在单次原子 `LearningCommitBatch { advance_tick: true, .. }` 中统一结算 `plan_amends`、`plan_active_draft_promotions`、`plan_override_slices`、`plan_retype_slices`、`plan_per_span_overrides` 与 `plan_stage_new_draft`，通过 `amended_span_mask` 与正反馈去重保证不双写、不连坐丢弃未覆盖子段纠错，并将所有 `CommitUndoOps` 挂入 `CommitUndoRecord` 支持上屏后 `Backspace` 100% 精确回滚。

---

## 5. 测试与验收门禁

1. **核心单测与并发验证**：
   ```bash
   cargo test --release -p tiger-core --lib
   cargo test --release
   ```
   - 覆盖 `amend.rs`（`compute_text_diff_ranges` 含 Ext B–G、`amend_constraints_fingerprint`、`compute_plan_a_suspects` BOS 补偿与 `0.08` 噪声底线、`compute_word_chunks`、`build_resegment_candidates` 精确重切与零模糊猜测）；
   - 覆盖 `session.rs` 2 态 `Normal ↔ SlotFocus` 全矩阵（`Tab` / `Shift+Tab` / `Shift+←/→` / `←/→` / `FocusAmendSpan` / `resume_next_span` 热接力、`SlotDraft` 三段式退格删字与等长写回、`[`/`]` 边界微调、`last_slot_auto_pin_undo` 回退、原地改码与重切零习惯污染、`Tiger jx: 你 > 您` 隔离、`LearningWriteGate` 与 `CommitUndoRecord` 回滚）；
   - 覆盖 `pool.rs` 并发测试（`SlotFocus` 禁用 `odd_key_exemptions`、进入 `SlotFocus` 的 Path A Join、`select_candidate_matching` 复用池化缓存、编译态 `core.tigerdict` 与 `MohuZrm` 双方案回归）。
2. **`NOLEARN` 零漂移回归门禁**：
   - 按 `AGENTS.md` 基准清单在纯 3-gram、纯 5-gram、`TGRLM06-Max + TGRNN03-10L`（`Tiger std`、`Tiger 2code`、`MohuZrm`）下运行 `sentence-bench` 与 `ime-bench`，验证未触发改字键时全指标精确 `0.00%` 漂移、普通按键延迟零退化。
