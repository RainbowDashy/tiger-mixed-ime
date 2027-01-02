package com.windinput.ime.core

import com.windinput.ime.keyboard.KeyAction

/**
 * 输入会话的 UI 事件：Rust 核心 UiCommand 的 Kotlin 侧投影（结构化数据，UI 自行渲染）。
 *
 * 与主仓协议语义对应（docs/architecture.md §3.1）：候选列表/编码区/上屏文本/模式状态。
 */
/**
 * 一次编辑操作（核心 `wind_host::EditOp` 的 Kotlin 投影）。
 *
 * 按键结果从「上屏文本 + 组合区」的三元组改成指令流，是因为前者只装得下最基本的
 * 插入动作：智能符号配对、回退替换、配对跳出这些在移动端曾被**静默丢弃**
 * （不报错、不掉键，单纯功能没有）。指令由核心的穷尽映射产出，新增动作会在核心编译期报错。
 */
sealed interface EditOp {
    data class Commit(val text: String) : EditOp

    /** @param caret 插入符在 [text] 内的字符位置 */
    data class SetComposition(val text: String, val caret: Int) : EditOp

    data class DeleteBackward(val count: Int) : EditOp

    /** 删除光标前 [count] 个字符后插入 [text]（一步完成，宿主撤销栈才记成一次） */
    data class ReplaceBackward(val count: Int, val text: String) : EditOp

    /** 光标水平移动（正右负左），单位字符 */
    data class MoveCursor(val delta: Int) : EditOp
}

sealed interface UiEvent {
    /** 编辑指令流：按序执行 */
    data class Edits(val ops: List<EditOp>) : UiEvent

    /**
     * 候选帧：编码栏与候选栏一次渲染所需的全部数据。
     *
     * @param preedit 编码区正文（五笔码/拼音串），编码栏显示它
     * @param modeLabel 模式短称（五/拼/英/符），编码栏左侧角标；空 = 不显示
     * @param page 当前页（1 起），[totalPages] ≤ 1 时不显示翻页指示
     * @param preeditCaret 编码区插入符（[preedit] 内 UTF-16 码元偏移）
     * @param composing 引擎缓冲里真有未上屏的编码（不是联想态）。联想态的 [preedit]
     *   非空（要显示「联想输入」标识），只看它会把联想当成打字中，故由核心直接给出
     * @param hasCandidates 当前页是否有候选；候选文本不在帧里，需要时经
     *   [ImeSession.candidateWindow] 拉取
     */
    data class Candidates(
        val composing: Boolean,
        val hasCandidates: Boolean,
        val preedit: String = "",
        val preeditCaret: Int = 0,
        val modeLabel: String = "",
        val selected: Int = 0,
        val page: Int = 1,
        val totalPages: Int = 1,
        val revision: Long = 0L,
        val refinedNeedsAck: Boolean = false,
        val neuralPending: Boolean = false,
        val preeditSegments: List<PreeditSegment> = emptyList(),
        val amendUi: AmendUiState = AmendUiState.NONE,
        val nextKeyLegalMask: Int = 0,
    ) : UiEvent

    /**
     * 引擎模式真值变化。
     *
     * **由引擎推送，K 侧不自记**：方案切换会改写 [iconLabel]，密码框会强制英文，
     * 这些都发生在引擎内部；本地另记一份开关态必然与引擎漂移。
     */
    data class Status(
        val chineseMode: Boolean,
        val iconLabel: String,
        /** 引擎当前直接输入英文（语义字段；[iconLabel] 用户可配，不能拿来判断） */
        val latinInput: Boolean,
        val fullWidth: Boolean,
        val chinesePunct: Boolean,
        val s2tEnabled: Boolean,
        val s2tShown: Boolean,
    ) : UiEvent

    /** 一次性提示（方案切换/模式切换/词库就绪/错误） */
    data class Toast(val text: String) : UiEvent
}

/** 输入方案条目（方案选择器数据源）；[index] 即下发给引擎的选择下标 */
data class SchemaEntry(
    val index: Int,
    val id: String,
    val name: String,
    val iconLabel: String,
    val active: Boolean,
)

/**
 * 候选全量的一个窗口。
 *
 * [UiEvent.Candidates] 推的是**当页**候选（够画编码栏与页码），装不下一条可滚动的
 * 长列表。滚动候选栏与展开面板的数据从这里按需拉，见 [ImeSession.candidateWindow]。
 *
 * @param offset 窗口起点（原样回送，供校验拿到的是哪一段）
 * @param total 全量总数：`offset + items.size < total` 即表示还有得取
 * @param selected 当前高亮的**绝对**下标（空格上屏的目标）
 */
/** 预编辑单个码段的视觉状态（镜像核心 `PreeditFocusKind`） */
enum class PreeditFocusKind {
    NONE,
    SLOT_FOCUS,
    EDITING_RAW,
    PINNED,
}

/** 2-态字位放大镜补码状态机阶段（镜像核心 `AmendPhase`） */
enum class AmendPhase {
    NORMAL,
    SLOT_FOCUS,
}

/** 预编辑栏交互码段（与候选字位 1:1 对齐） */
data class PreeditSegment(
    val display: String,
    val surface: String = "",
    val suspectLevel: Int = 0,
    val focusKind: PreeditFocusKind = PreeditFocusKind.NONE,
    val spanIndex: Int? = null,
)

/** 2-态字位放大镜补码 UI 摘要（附着于 [UiEvent.Candidates]） */
data class AmendUiState(
    val phase: AmendPhase = AmendPhase.NORMAL,
    val auxKeys: String = "",
    val focusSpanIndex: Int? = null,
    val pinnedCount: Int = 0,
    val warning: String? = null,
    val digitPinsOnly: Boolean = false,
    val canAmend: Boolean = false,
    val focusSurface: String = "",
    val focusRawCode: String = "",
    val editingRaw: Boolean = false,
    val resumeNextSurface: String? = null,
) {
    val isAmending: Boolean get() = phase != AmendPhase.NORMAL

    companion object {
        val NONE = AmendUiState()
    }
}

/** 相对首选的差异字 Unicode 标量值（codepoint）半开区间 `[charStart, charEnd)` */
data class DiffRange(val charStart: Int, val charEnd: Int)

data class CandidatePage(
    val items: List<String>,
    val offset: Int,
    val total: Int,
    val selected: Int,
    /** 与 [items] 一一对应的注释灰字；没开「候选显示编码提示」时为空 */
    val comments: List<String> = emptyList(),
    /**
     * 与 [items] 一一对应的显示用分段正文；某条为空 = 按 [items] 那条纯文字画。
     * 目前包含正确拼音提示（[TextSegment.ROLE_PINYIN_HINT]）与候选差异高亮（[TextSegment.ROLE_DIFF]）。
     * [items] 仍是上屏文字，长按标题等照旧读它。
     */
    val segments: List<List<TextSegment>> = emptyList(),
    /**
     * 这次拉取让核心扩容重建了候选（滑到尾部、首批没取够）：池子变大后词频重排可能改了
     * 前面的顺序，已显示的那段要整份重取，不能只把新的一段接在旧列表后面。
     */
    val rebuilt: Boolean = false,
    /** 与 [items] 一一对应的差异字 Unicode 码点区间（相对首选 `#1`） */
    val diffRanges: List<List<DiffRange>> = emptyList(),
    /** 产出当前候选窗的核心快照 revision（用于点击选词防异步精排竞态） */
    val revision: Long = 0L,
)

/**
 * 候选正文的一段（核心 `TextSegment` 的投影）。
 *
 * @param role 角色名，`null` = 正文；[ROLE_PINYIN_HINT] 是正确拼音提示「(ping)」；
 *   [ROLE_DIFF] 是相对 `#1` 候选的差异字高亮。
 */
data class TextSegment(val text: String, val role: String?) {
    companion object {
        const val ROLE_PINYIN_HINT = "pinyin_hint"
        const val ROLE_DIFF = "diff"
    }
}

/**
 * 引擎命令：快捷面板上的开关落到引擎的唯一通路。
 */
sealed interface EngineCmd {
    /** 切英文模式 */
    data object English : EngineCmd

    /** 选中第 N 个方案（下标取自 [SchemaEntry.index]），并回到中文模式 */
    data class SelectSchema(val index: Int) : EngineCmd

    data object TogglePunct : EngineCmd

    data object ToggleWidth : EngineCmd

    data object ToggleS2t : EngineCmd

    /** 重载用户配置（设置页改完即时生效） */
    data object ReloadConfig : EngineCmd
}

/** 按键来源：触摸键盘的数字就是数字，物理键盘的数字照电脑习惯选候选 */
enum class KeySource { TOUCH, PHYSICAL }

/**
 * 输入会话接口：UniFFI 绑定（主仓 wind-android crate）的落位形状。
 *
 * 语义镜像主仓 `wind_bridge::MessageHandler`：
 * - focusGained/focusLost ↔ CMD_FOCUS_GAINED/LOST（对应 onStartInput/onFinishInput）
 * - keyPressed 返回值 = 是否吃键：false 时由 Service 执行默认行为
 *   （与桌面「C++ 吃键集 ⊆ Rust 出字集」契约同构）
 */
interface ImeSession {
    /** UI 事件回调（主线程调用） */
    var listener: ((UiEvent) -> Unit)?

    fun focusGained()

    fun focusLost()

    /**
     * 暂停 / 恢复学习（无痕）：每次 onStartInput 按当前输入框显式设一次，见 [suspendsLearning]。
     * 暂停期间照常出候选，只是这次输入什么都不记。
     */
    fun setLearningSuspended(on: Boolean) = Unit

    /**
     * 报告光标前的正文（不含组合区），用于滚动 Cache-LM 与标点配对上下文。
     */
    fun setPrecedingText(text: String) = Unit

    /** 通知核心宿主已直通上屏单个字符（用于英文态同步 Committed History 与引号配对）。 */
    fun notePassthroughChar(ch: Char) = Unit

    /** 读取核心配置项字符串值（如 `"tiger.pangu_spacing"`），不可用或不存在时返回 null。 */
    fun configGet(key: String): String? = null

    /** 查询扩展词库包（如 `"developer"`）当前是否已启用。 */
    fun isPackEnabled(packId: String): Boolean = false

    /**
     * 按键进核心：翻译、英文自动空格、标点换位都在核心里，编辑指令经 [listener] 回来。
     *
     * ⚠ 前置条件：宿主处于直出（密码框等 `directInput`）时**不得调用**。核心的 `latin_input()`
     * 含密码框强制英文，调了会让按键进编码缓冲而不是直接上屏；该判断留在宿主，调用之前做。
     *
     * @return true = 会话消费该键；false = 由调用方执行默认行为
     */
    fun keyPressed(action: KeyAction, shifted: Boolean, source: KeySource = KeySource.TOUCH): Boolean

    /**
     * 点选候选，[index] 是**全量里的绝对下标**（不受分页限制）。
     * [autoSpace] = false：英文组码选词后不补空格（宿主紧接着自己上屏别的东西时用）。
     * @return true = 已处理
     */
    fun candidateSelected(index: Int, autoSpace: Boolean = true): Boolean

    /**
     * 防异步精排竞态的按文本稳定选词：携带抬手前手指下方锁定的 [expectedText] 与快照 [expectedRevision]，
     * 即使后台 Stage-2 重排挪动了该候选的下标，也能精准命中原词或安全拒绝已消失的过期点击。
     */
    fun candidateSelectedMatching(
        index: Int,
        expectedText: String,
        expectedRevision: Long,
        autoSpace: Boolean = true,
    ): Boolean = candidateSelected(index, autoSpace)

    /** 触屏「改字」芯片：启动句中改字或在词块间轮转（等价物理 `Tab`） */
    fun triggerAmend(): Boolean = false

    /** 触屏点击预编辑栏或大字瓦片指定字位：直接切入该字位的 `SlotFocus` 放大镜焦点 */
    fun focusAmendSpan(spanIndex: Int): Boolean = false

    /** 补码胶囊「✓ / →」按钮：钉死当前 1 码预览并退出胶囊回 `Normal` 续打 */
    fun exitAmendCapsule(): Boolean = false

    /** 补码胶囊「×」按钮：放弃未钉死的补码辅码退回 `Normal`，保留预编辑与更早补丁 */
    fun cancelAmend(): Boolean = false

    /**
     * 拉取候选全量的一个窗口。
     *
     * ⚠ **别在每次按键都拉一大段**：序列化与候选栏的文字测量都在主线程上，
     * 全量候选可达上千条。起手拉够铺满一两屏，用户滚到尾部再续取。
     * 核心侧另有硬上限（`candidate_pull::MAX_WINDOW`），传再大也不会真搬全量。
     */
    fun candidateWindow(offset: Int, limit: Int): CandidatePage =
        CandidatePage(emptyList(), offset, 0, 0)

    /**
     * [candidateWindow] 是否连同注释灰字一起取（设置项 ui.android.candidate_comment）。
     * 注释要逐条求值（反查、注释库），关着时不付这份钱。
     */
    var candidateComments: Boolean
        get() = false
        set(_) {}

    /** 第 [index]（绝对下标）个候选的提示段（编码 / 读音 / 释义…），与电脑版悬停气泡同源；没有就空 */
    fun candidateTooltip(index: Int): List<TooltipSection> = emptyList()

    /**
     * 候选长按菜单（对应电脑版的候选右键菜单，菜单项与文案由核心按候选类型给出）。
     * [index] 是全量里的绝对下标。无候选 / 越界 → 空。
     */
    fun candidateMenu(index: Int): List<CandidateMenuEntry> = emptyList()

    /**
     * 执行一项菜单动作；执行后核心推送新的候选。`copy` 不经核心，由调用方自己写剪贴板。
     * @return 核心是否执行了
     */
    fun candidateMenuRun(index: Int, action: String): Boolean = false

    /**
     * 将候选 [surface] 固顶至 `(schemaId, code)` 的第 [pinSlot] 位（1..=20），并立即刷新当前候选。
     * [schemaId] 为空时作用于当前活跃方案。
     */
    fun pinCandidate(
        schemaId: String = "",
        code: String,
        surface: String,
        pinSlot: Int = 1,
    ): CandidateOverrideItem? = null

    /** 取消 `(schemaId, code, surface)` 的固顶覆盖，并立即刷新当前候选。 */
    fun unpinCandidate(
        schemaId: String = "",
        code: String,
        surface: String,
    ): Boolean = false

    /**
     * 隐藏候选 [surface]；[code] 为 null / 空 / `"*"` 时在 `mohu_zrm` 多字词下走全局屏蔽，
     * 否则按单码隐藏，并立即刷新当前候选。
     */
    fun hideCandidate(
        schemaId: String = "",
        code: String? = null,
        surface: String,
    ): CandidateOverrideItem? = null

    /** 取消 `(schemaId, code, surface)` 的隐藏/屏蔽覆盖，并立即刷新当前候选。 */
    fun unhideCandidate(
        schemaId: String = "",
        code: String? = null,
        surface: String,
    ): Boolean = false

    /** 查询当前生效的固顶/隐藏覆盖列表（[schemaId] 为 null 或空串时返回全部方案）。 */
    fun listCandidateOverrides(schemaId: String? = null): List<CandidateOverrideItem> = emptyList()

    /** 复位会话状态（清空组合区与候选） */
    fun reset()

    /** 可选方案列表（快捷面板的方案选择器） */
    fun schemas(): List<SchemaEntry> = emptyList()

    /**
     * 当前方案的手动音节分隔符（`'` 或 `` ` ``）；null = 没有，键盘不摆「分词」键。
     * 由引擎按键位占用情况定（全拼 `` ` ``，双拼 / 五笔整句 `'`），随方案与设置变，每次现问。
     */
    fun separatorKey(): Char? = null

    /** 下达引擎命令；结果经 [UiEvent.Status] 异步回报 */
    fun runCommand(cmd: EngineCmd) = Unit

    /** 英文词后是否自动补空格（设置项 ui.android.auto_space）；补不补由核心决定 */
    fun setAutoSpace(on: Boolean) = Unit

    /** 触摸键盘的 `;` 是否进快捷输入（设置项 ui.android.touch_quick_input，默认关）；物理键盘不受影响 */
    fun setTouchQuickTrigger(on: Boolean) = Unit
}

enum class CandidateOverrideKind { PIN, HIDE }

data class CandidateOverrideItem(
    val scheme: String,
    val code: String,
    val surface: String,
    val kind: CandidateOverrideKind,
    val pinSlot: Int,
    val updatedAt: Long,
)

data class CandidateMenuEntry(
    val label: String,
    val action: String,
    val enabled: Boolean,
    val current: Boolean = false,
)

/** 候选提示的一段：[title] 为空 = 无标题；[inline] = 标题与首行写在同一行（`段名: 内容`） */
data class TooltipSection(val title: String?, val inline: Boolean, val lines: List<String>)
