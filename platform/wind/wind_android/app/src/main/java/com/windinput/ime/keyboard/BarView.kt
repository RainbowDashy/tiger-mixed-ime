package com.windinput.ime.keyboard

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Canvas
import android.graphics.ColorFilter
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PixelFormat
import android.graphics.RectF
import android.graphics.drawable.Drawable
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.InsetDrawable
import android.graphics.drawable.StateListDrawable
import android.text.TextUtils
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import com.windinput.ime.core.AmendUiState
import com.windinput.ime.core.PreeditSegment
import com.windinput.ime.core.TextSegment

/**
 * 键盘上方的条区，高度恒定 [TOTAL_DP]，三态（候选 / 工具栏 / 剪贴板建议）叠在同一块地方：
 *
 * ```
 * ┌──────────────────────────────┐
 * │ 五 aa                    1/3 │  编码行（KeyboardDimens.barPreeditDp，只在候选态）
 * │ 式  戒  工  ...            ∨ │  候选行
 * ├──────────────────────────────┤
 * │ ⠿          🕶 无痕          ∨ │  或：工具栏，占满整个条区高度、图标居中
 * └──────────────────────────────┘
 * ```
 *
 * **高度为什么必须恒定**：条区高度直接决定 IME 窗口高度。若编码出现时整体变高，
 * 每次起手打字键盘都会向上跳一下、宿主界面跟着 reflow。
 *
 * **编码为什么放在窗口里**：此前编码栏是伸出 IME 窗口顶部的浮层，盖在应用的正文上，
 * 正好挡住正在输入的那一行（真机反馈「特别容易遮挡」）。豆包 / Gboard 都是在条区顶上
 * 留一条细行写编码、候选行紧贴其下，工具栏态则整块条区归图标——条区比单行候选高一点，
 * 换来的是什么都不挡。
 *
 * 主行优先级：候选 / 句中改字（CANDIDATES / SENTENCE_EDITOR）> 剪贴板建议（CLIPBOARD）> 工具栏（TOOLBAR）；
 * 建议条默认 30s 超时自动消失。
 *
 * **候选展开态**（下方铺开全部候选）主行强制切工具栏：候选已在网格里，条上再画一遍
 * 纯属重复；同时尾格由「收起键盘」变「返回」——展开面板自己没有返回栏，
 * 这一格就是它唯一的退路。
 */
@SuppressLint("ViewConstructor")
class BarView(
    context: Context,
    candidateListener: CandidateBarView.Listener,
    private val listener: Listener,
) : LinearLayout(context) {

    interface Listener {
        fun onToolbarAction(action: ToolbarAction)

        /** 展开/收起候选全览（同一个钮往返） */
        fun onToggleExpanded()

        /** 候选栏滚到接近尾部、且核心那边还有更多：请求续取一段 */
        fun onNeedMoreCandidates()

        /** 工具栏上常驻的功能按钮（见 [setPinned]） */
        fun onToolbarItem(item: ToolbarItem)

        /** 触屏「改字」芯片点击：进入 `SlotFocus` 句中改字编辑器（`SENTENCE_EDITOR`）或跳转下一词块 */
        fun onTriggerAmend() = Unit

        /** 触屏点击预编辑栏或 `SENTENCE_EDITOR` 大字瓦片：直接切入该字位 `SlotFocus` */
        fun onAmendSegmentTapped(spanIndex: Int) = Unit

        /** 句中改字「✓」确认按钮：确认当前辅码或可确认改码草稿并回 `Normal`（停靠 `SENTENCE_EDITOR`） */
        fun onExitAmendCapsule() = Unit

        /** 句中改字「×」取消按钮：放弃当前 `SlotFocus` 未提交编辑或收起 `SENTENCE_EDITOR` 停靠条回 `Normal` */
        fun onCancelAmend() = Unit

        /** 剪贴板建议胶囊点击：粘贴原始全文 */
        fun onClipboardPaste(text: String) {}

        /** 剪贴板建议胶囊手动关闭或超时自动隐藏 */
        fun onClipboardDismiss() {}

    }

    enum class ToolbarAction { QUICK_PANEL, HIDE_IME }

    companion object {
        /**
         * 条区总高（dp）= 编码行 + 候选行；工具栏态整块归工具栏。恒定不随组合态变化。
         * 两段高度在 [KeyboardDimens]：横屏可用高度只有竖屏的一半不到，条区跟着键高一起收
         * （竖屏 20 + 40，横屏 16 + 34）。旋转会重建输入视图，取值天然跟上。
         */
        val TOTAL_DP: Float get() = KeyboardDimens.barPreeditDp + KeyboardDimens.barMainRowDp

        private const val PREPARING_TEXT = "词库准备中…"

        /** 工具栏两端图标格的宽度（dp）：入口在最左、尾格在最右，中间留空 */
        /**
         * 空闲工具栏的图标尺寸，量自小米小爱输入法（1080 宽、2.625 倍屏）：格宽 128px、
         * 宫格 45px / 笑脸 51px，Lucide 的 24 格图标框折合 60px，线宽 5px；
         * 收起箭头 41px 宽，按它自己的比例单独放大。首尾图标中心离屏幕边 91px。
         */
        const val TOOLBAR_ICON_DP = 49
        const val TOOLBAR_ICON_BOX_DP = 21f
        const val TOOLBAR_COLLAPSE_BOX_DP = 27f
        const val TOOLBAR_SIDE_PAD_DP = 10

        /** 圆托直径：比工具栏行（38dp）略小，上下各留 2dp */
        const val TOOLBAR_CHIP_DP = 34f

        /** 剪贴板建议胶囊高度、关闭按钮宽度与默认超时 */
        private const val CLIPBOARD_PILL_HEIGHT_DP = 34f
        private const val CLIPBOARD_DISMISS_WIDTH_DP = 44
        const val DEFAULT_CLIPBOARD_TIMEOUT_MS = 30_000L

        /** ViewGroup.LayoutParams.MATCH_PARENT 的短名（类内无法裸用继承来的常量） */
        private const val MATCH = android.view.ViewGroup.LayoutParams.MATCH_PARENT
    }

    private enum class State { TOOLBAR, CANDIDATES, SENTENCE_EDITOR, TILE_BAR, CLIPBOARD }

    /** 方案 A 单行 `42dp` 顶栏是否配置启用（单手 + 竖排开关开 + 竖屏 + 非纯物理键盘） */
    private var compactOneHandBar = false

    /** 侧边竖排候选箱当前是否因窄于 `58dp` 而滞回折叠 */
    private var verticalRailCollapsed = false

    /** 用户请求的常规候选栏排布模式（非 compactOneHandBar 时生效） */
    private var requestedCandidateBarMode: String = CandidateBarLayout.MODE_SMART

    val candidateBar = CandidateBarView(context).apply {
        listener = candidateListener
        onNeedMore = { this@BarView.listener.onNeedMoreCandidates() }
    }

    /** 句中改字编辑器底部单行横向候选栏（始终横排，右手单手模式自动右对齐） */
    private val editorCandidateBar = CandidateBarView(context).apply {
        barMode = CandidateBarLayout.MODE_HORIZONTAL
        listener = candidateListener
        onNeedMore = { this@BarView.listener.onNeedMoreCandidates() }
    }

    private val editorController = SentenceEditorController()

    val isSentenceEditorDocked: Boolean get() = editorController.dockedEditorStrip

    fun setCandidateTextSizeSp(sp: Float) {
        candidateBar.textSizeSp = sp
        editorCandidateBar.textSizeSp = sp
    }

    fun setCandidateShowDividers(show: Boolean) {
        candidateBar.showDividers = show
        editorCandidateBar.showDividers = show
    }

    fun setCandidateFrameLocked(locked: Boolean) {
        candidateBar.setFrameLocked(locked)
        editorCandidateBar.setFrameLocked(locked)
    }

    fun setCandidateExternalHighlight(index: Int) {
        candidateBar.setExternalHighlight(index)
        editorCandidateBar.setExternalHighlight(index)
    }

    fun notifyCandidateTapped(currentlyAmending: Boolean) {
        editorController.onCandidateTapped(currentlyAmending)
        if (!currentlyAmending && state == State.SENTENCE_EDITOR) {
            refreshVisibleState()
        }
    }

    fun notifyAmendConfirm(currentlyAmending: Boolean) {
        editorController.onAmendConfirmAction(currentlyAmending)
    }

    fun notifyAmendCancel() {
        editorController.onAmendCancelAction()
        if (state == State.SENTENCE_EDITOR && !currentAmendUi.isAmending) {
            refreshVisibleState()
        }
    }

    fun notifyNormalInputOrBackspace(currentlyAmending: Boolean) {
        editorController.onNormalInputOrBackspace(currentlyAmending)
        if (!currentlyAmending && state == State.SENTENCE_EDITOR) {
            refreshVisibleState()
        }
    }

    /**
     * 退格发出前仅静默解除 `dockedEditorStrip`，不提前翻转 `BarView` 可见性：
     * 若 `tiger-core` 退格撤销 4 码自动钉死并回到 `SlotFocus`，紧随其后的 `setCandidateFrame`
     * 将无缝保持 `SENTENCE_EDITOR`（零闪烁）；若仍停在 `Normal`，则由该帧单次收起到 `CANDIDATES` / `TOOLBAR`。
     */
    fun markNormalInputOrBackspacePending(currentlyAmending: Boolean) {
        editorController.onNormalInputOrBackspace(currentlyAmending)
    }

    fun resetSentenceEditor() {
        editorController.reset()
        currentAmendUi = AmendUiState.NONE
        if (state == State.SENTENCE_EDITOR) {
            refreshVisibleState()
        }
    }

    private val density = resources.displayMetrics.density

    /** 编码行右侧的「页/总页」（设置项 ui.android.candidate_page_no，默认关：主流输入法都不显示） */
    var showPageNo = false

    /** 工具栏图标是否带圆形底托（设置项 ui.android.toolbar_icon_chip，默认关：小米式无底） */
    var iconChip = false
        set(value) {
            field = value
            applyIconChip()
        }

    private fun applyIconChip() {
        val d = if (iconChip) TOOLBAR_CHIP_DP else 0f
        gridIcon.chipDp = d
        trailingIcon.chipDp = d
        for (i in 0 until pinnedRow.childCount) (pinnedRow.getChildAt(i) as? PanelIcon)?.chipDp = d
    }

    // ── 编码行 ───────────────────────────────────────────────────
    // 编码行高度固定（竖屏 17–19dp、横屏 16dp，见 KeyboardDimens），字号按 dp 而非 sp：
    // 系统字体放大到 1.3 倍以上时 sp 字号会被行高裁掉
    private val inlinePreeditOnly = KeyboardDimens.barPreeditDp <= 0f
    private val modeLabel = TextView(context).apply {
        setTextSize(TypedValue.COMPLEX_UNIT_DIP, 11f)
        includeFontPadding = false
        gravity = Gravity.CENTER
        setTextColor(Palette.current.onAccent)
        background = GradientDrawable().apply {
            cornerRadius = 3 * density
            setColor(Palette.current.accent)
        }
        setPadding(dp(4), 0, dp(4), 0)
    }
    private val preeditStrip = PreeditStripView(context).apply {
        listener = object : PreeditStripView.Listener {
            override fun onSegmentTapped(spanIndex: Int) {
                this@BarView.listener.onAmendSegmentTapped(spanIndex)
            }
        }
    }
    private var currentPreeditSegments: List<PreeditSegment> = emptyList()
    private var currentAmendUi: AmendUiState = AmendUiState.NONE
    private var currentChipAction: AmendChipAction = AmendChipAction.NONE
    private val amendChipTextDp = if (inlinePreeditOnly) 12f else 10.5f

    private fun makeAmendPillDrawable(isWarning: Boolean, stroked: Boolean): GradientDrawable =
        GradientDrawable().apply {
            cornerRadius = (if (inlinePreeditOnly) 7f else 4f) * density
            setColor(
                if (isWarning) {
                    AmendUiPresenter.withAlpha(Palette.current.accent, 42)
                } else {
                    Palette.current.accentSoft
                },
            )
            if (stroked) {
                setStroke(dp(1f).coerceAtLeast(1), Palette.current.accent)
            }
        }

    private val amendChip = TextView(context).apply {
        setTextSize(TypedValue.COMPLEX_UNIT_DIP, amendChipTextDp)
        includeFontPadding = false
        maxLines = 1
        gravity = Gravity.CENTER
        setTextColor(Palette.current.accentText)
        setPadding(dp(if (inlinePreeditOnly) 7 else 5), 0, dp(if (inlinePreeditOnly) 7 else 5), 0)
        background = makeAmendPillDrawable(isWarning = false, stroked = false)
        setHapticClick {
            when (currentChipAction) {
                AmendChipAction.TRIGGER -> listener.onTriggerAmend()
                AmendChipAction.CONFIRM -> listener.onExitAmendCapsule()
                AmendChipAction.NONE -> Unit
            }
        }
    }
    private val amendConfirmBtn = TextView(context).apply {
        text = "✓"
        contentDescription = "确认补码"
        setTextSize(TypedValue.COMPLEX_UNIT_DIP, amendChipTextDp)
        includeFontPadding = false
        gravity = Gravity.CENTER
        setTextColor(Palette.current.onAccent)
        setPadding(dp(if (inlinePreeditOnly) 7 else 5), 0, dp(if (inlinePreeditOnly) 7 else 5), 0)
        background = GradientDrawable().apply {
            cornerRadius = (if (inlinePreeditOnly) 7f else 4f) * density
            setColor(Palette.current.accent)
        }
        setHapticClick { listener.onExitAmendCapsule() }
        visibility = GONE
    }
    private val amendCancelBtn = TextView(context).apply {
        text = "×"
        contentDescription = "取消补码"
        setTextSize(TypedValue.COMPLEX_UNIT_DIP, amendChipTextDp)
        includeFontPadding = false
        gravity = Gravity.CENTER
        setTextColor(Palette.current.hint)
        setPadding(dp(if (inlinePreeditOnly) 6 else 5), 0, dp(if (inlinePreeditOnly) 6 else 5), 0)
        background = GradientDrawable().apply {
            cornerRadius = (if (inlinePreeditOnly) 7f else 4f) * density
            setColor(Palette.current.keySpecial)
        }
        setHapticClick { listener.onCancelAmend() }
        visibility = GONE
    }
    private val amendControls = LinearLayout(context).apply {
        orientation = HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        val pillH = if (inlinePreeditOnly) {
            dp(26)
        } else {
            dp(if (KeyboardDimens.barPreeditDp < 18f) 14 else 15)
        }
        val gap = dp(3)
        addView(amendChip, LayoutParams(LayoutParams.WRAP_CONTENT, pillH))
        addView(
            amendConfirmBtn,
            LayoutParams(LayoutParams.WRAP_CONTENT, pillH).apply { marginStart = gap },
        )
        addView(
            amendCancelBtn,
            LayoutParams(LayoutParams.WRAP_CONTENT, pillH).apply { marginStart = gap },
        )
        setPadding(dp(4), 0, dp(if (inlinePreeditOnly) 2 else 8), 0)
        visibility = GONE
    }
    private val pagerText = TextView(context).apply {
        setTextSize(TypedValue.COMPLEX_UNIT_DIP, 11f)
        includeFontPadding = false
        gravity = Gravity.CENTER_VERTICAL
        setTextColor(Palette.current.hint)
        setPadding(dp(6), 0, dp(8), 0)
    }
    private val preeditRow = LinearLayout(context).apply {
        orientation = HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        // 锁 LTR 保证单手左右排布与屏幕物理左右一致
        layoutDirection = View.LAYOUT_DIRECTION_LTR
        // 横屏编码行只有 16dp：去掉顶部内边距、短称收矮，否则短称被裁、拼音的 g/j/p/q/y 下伸被裁
        val compact = KeyboardDimens.barPreeditDp < 20f
        setPadding(dp(10), 0, 0, 0)
        setBackgroundColor(Palette.current.barBackground)
        addView(modeLabel, LayoutParams(LayoutParams.WRAP_CONTENT, dp(if (compact) 13 else 15)))
        addView(preeditStrip, LayoutParams(0, LayoutParams.MATCH_PARENT, 1f))
        if (!inlinePreeditOnly) {
            addView(amendControls, LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.MATCH_PARENT))
        }
        addView(pagerText, LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.MATCH_PARENT))
        if (inlinePreeditOnly) visibility = GONE
    }

    // ── 句中改字编辑器（State.SENTENCE_EDITOR，严格复用 TOTAL_DP 恒定高度） ──
    private val editorTopHeightDp = SentenceEditorLayout.rowHeightsDp(TOTAL_DP).first
    private val editorActionTextDp = (editorTopHeightDp * 0.44f).coerceIn(10f, 13f)

    private val sentenceTileStrip = SentenceTileStripView(context).apply {
        listener = object : SentenceTileStripView.Listener {
            override fun onSegmentTapped(spanIndex: Int) {
                this@BarView.listener.onAmendSegmentTapped(spanIndex)
            }
        }
    }

    private val editorConfirmBtn = TextView(context).apply {
        text = "✓"
        contentDescription = "确认改字"
        setTextSize(TypedValue.COMPLEX_UNIT_DIP, editorActionTextDp)
        includeFontPadding = false
        gravity = Gravity.CENTER
        minWidth = dp(28)
        setTextColor(Palette.current.onAccent)
        setPadding(dp(7), 0, dp(7), 0)
        background = GradientDrawable().apply {
            cornerRadius = 6f * density
            setColor(Palette.current.accent)
        }
        setHapticClick {
            editorController.onAmendConfirmAction(currentAmendUi.isAmending)
            listener.onExitAmendCapsule()
        }
        visibility = GONE
    }

    private val editorCancelBtn = TextView(context).apply {
        text = "×"
        contentDescription = "关闭改字"
        setTextSize(TypedValue.COMPLEX_UNIT_DIP, editorActionTextDp)
        includeFontPadding = false
        gravity = Gravity.CENTER
        minWidth = dp(28)
        setTextColor(Palette.current.text)
        setPadding(dp(7), 0, dp(7), 0)
        background = GradientDrawable().apply {
            cornerRadius = 6f * density
            setColor(Palette.current.keySpecial)
        }
        setHapticClick {
            val wasAmending = currentAmendUi.isAmending
            editorController.onAmendCancelAction()
            if (wasAmending) {
                listener.onCancelAmend()
            } else {
                refreshVisibleState()
            }
        }
    }

    private val editorWarningBadge = TextView(context).apply {
        setTextSize(TypedValue.COMPLEX_UNIT_DIP, (editorTopHeightDp * 0.36f).coerceIn(9f, 11.5f))
        includeFontPadding = false
        maxLines = 1
        ellipsize = TextUtils.TruncateAt.END
        gravity = Gravity.CENTER
        setTextColor(Palette.current.accentText)
        setPadding(dp(5), 0, dp(5), 0)
        background = GradientDrawable().apply {
            cornerRadius = 5f * density
            setColor(AmendUiPresenter.withAlpha(Palette.current.accent, 36))
        }
        visibility = GONE
    }

    private val editorTopRow = LinearLayout(context).apply {
        orientation = HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        layoutDirection = View.LAYOUT_DIRECTION_LTR
        setBackgroundColor(Palette.current.barBackground)
    }

    private val sentenceEditorRow: LinearLayout

    // ── 方案 A 单行恒定 `42dp` 顶栏（State.TILE_BAR：Normal 与 SlotFocus 原地切换不跳高） ──
    private val compactExpandButton = PanelIcon(context).apply {
        glyph = PanelIcon.Glyph.EXPAND
        setHapticClick { listener.onToggleExpanded() }
    }

    private val compactTileStrip = SentenceTileStripView(context).apply {
        compactCodeLine = true
        listener = object : SentenceTileStripView.Listener {
            override fun onSegmentTapped(spanIndex: Int) {
                this@BarView.listener.onAmendSegmentTapped(spanIndex)
            }
        }
    }

    private val compactWarningBadge = TextView(context).apply {
        setTextSize(TypedValue.COMPLEX_UNIT_DIP, 10.5f)
        includeFontPadding = false
        maxLines = 1
        ellipsize = TextUtils.TruncateAt.END
        gravity = Gravity.CENTER
        setTextColor(Palette.current.accentText)
        setPadding(dp(5), 0, dp(5), 0)
        background = GradientDrawable().apply {
            cornerRadius = 5f * density
            setColor(AmendUiPresenter.withAlpha(Palette.current.accent, 36))
        }
        visibility = GONE
    }

    private val compactConfirmBtn = TextView(context).apply {
        text = "✓"
        contentDescription = "确认改字"
        setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13f)
        includeFontPadding = false
        gravity = Gravity.CENTER
        minWidth = dp(28)
        setTextColor(Palette.current.onAccent)
        setPadding(dp(7), 0, dp(7), 0)
        background = GradientDrawable().apply {
            cornerRadius = 6f * density
            setColor(Palette.current.accent)
        }
        setHapticClick {
            editorController.onAmendConfirmAction(currentAmendUi.isAmending)
            listener.onExitAmendCapsule()
        }
        visibility = GONE
    }

    private val compactCancelBtn = TextView(context).apply {
        text = "×"
        contentDescription = "取消改字"
        setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13f)
        includeFontPadding = false
        gravity = Gravity.CENTER
        minWidth = dp(28)
        setTextColor(Palette.current.text)
        setPadding(dp(7), 0, dp(7), 0)
        background = GradientDrawable().apply {
            cornerRadius = 6f * density
            setColor(Palette.current.keySpecial)
        }
        setHapticClick {
            val wasAmending = currentAmendUi.isAmending
            editorController.onAmendCancelAction()
            if (wasAmending) {
                listener.onCancelAmend()
            } else {
                refreshVisibleState()
            }
        }
        visibility = GONE
    }

    private val compactTileBar = LinearLayout(context).apply {
        orientation = HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        layoutDirection = View.LAYOUT_DIRECTION_LTR
        setBackgroundColor(Palette.current.barBackground)
    }

    /** 候选栏（含展开钮）所在行：单手右手模式时将展开钮挪到最左、候选靠右 */
    private val candidateLine: LinearLayout

    /** 当前单手方向（off / left / right） */
    private var oneHandMode: String = OneHandStrip.OFF

    /** 候选栏排布模式（smart / horizontal / vertical） */
    var candidateBarMode: String
        get() = requestedCandidateBarMode
        set(value) {
            requestedCandidateBarMode = CandidateBarLayout.normalizeMode(value)
            candidateBar.barMode = if (compactOneHandBar) {
                CandidateBarLayout.MODE_HORIZONTAL
            } else {
                requestedCandidateBarMode
            }
        }

    /** 同步侧边竖排候选箱状态：配置启用时顶栏走单行 `42dp`，窄栏折叠时原地切单行横向候选兜底 */
    fun setVerticalRailState(configured: Boolean, collapsed: Boolean) {
        if (compactOneHandBar == configured && verticalRailCollapsed == collapsed) return
        compactOneHandBar = configured
        verticalRailCollapsed = collapsed
        candidateBar.barMode = if (configured) {
            CandidateBarLayout.MODE_HORIZONTAL
        } else {
            requestedCandidateBarMode
        }
        applyOneHandLayout(oneHandMode)
        if (configured && !collapsed && currentPreedit.isNotEmpty()) {
            compactTileStrip.update(currentPreedit, currentPreeditSegments, currentAmendUi)
            updateCompactActions(currentAmendUi, hasCandidates)
        }
        if (!expanded) {
            refreshVisibleState()
        }
    }

    /**
     * 同步单手模式：
     * - 右手模式：展开钮移到最左、第一候选与「改字」芯片靠右（紧贴右拇指）；句中改字编辑器顶行大字瓦片、
     *   底行单字候选与 `✓`/`×` 均贴右拇指侧；
     * - 左手模式：镜像左贴左拇指；
     * - 关闭：常规双手 LTR 排布。
     */
    fun setOneHandMode(mode: String) {
        if (oneHandMode == mode) return
        oneHandMode = mode
        applyOneHandLayout(mode)
    }

    private fun applyOneHandLayout(mode: String) {
        val plan = SentenceEditorLayout.alignmentFor(mode)
        val compactPlan = SentenceEditorLayout.compactTileBarPlan(mode)
        candidateBar.rightAligned = plan.candidatesRightAligned
        editorCandidateBar.rightAligned = plan.candidatesRightAligned
        sentenceTileStrip.rightAligned = plan.tilesRightAligned
        compactTileStrip.rightAligned = compactPlan.tilesRightAligned
        applyCandidateLineOrder(mode)
        applyPreeditOrder(mode)
        applyEditorTopOrder(plan)
        applyCompactTileBarOrder(compactPlan)
        applyClipboardOrder(mode)
    }

    private fun applyCompactTileBarOrder(plan: SentenceEditorLayout.CompactTileBarPlan) {
        compactTileBar.removeAllViews()
        val btnH = dp(28)
        val expandW = dp(40)
        val gap = dp(4)
        val sidePad = dp(6)
        compactTileBar.setPadding(
            if (plan.expandOnLeft && !plan.controlsOnRight) sidePad else if (plan.expandOnLeft) 0 else sidePad,
            0,
            if (!plan.expandOnLeft && !plan.controlsOnRight) 0 else sidePad,
            0,
        )
        if (plan.expandOnLeft) {
            compactTileBar.addView(compactExpandButton, LayoutParams(expandW, LayoutParams.MATCH_PARENT))
        }
        if (!plan.controlsOnRight) {
            compactTileBar.addView(compactCancelBtn, LayoutParams(LayoutParams.WRAP_CONTENT, btnH))
            compactTileBar.addView(
                compactConfirmBtn,
                LayoutParams(LayoutParams.WRAP_CONTENT, btnH).apply { marginStart = gap },
            )
            compactTileBar.addView(
                compactWarningBadge,
                LayoutParams(LayoutParams.WRAP_CONTENT, btnH).apply { marginStart = gap },
            )
        }
        compactTileBar.addView(compactTileStrip, LayoutParams(0, LayoutParams.MATCH_PARENT, 1f))
        if (plan.controlsOnRight) {
            compactTileBar.addView(
                compactWarningBadge,
                LayoutParams(LayoutParams.WRAP_CONTENT, btnH).apply { marginStart = gap },
            )
            compactTileBar.addView(
                compactConfirmBtn,
                LayoutParams(LayoutParams.WRAP_CONTENT, btnH).apply { marginStart = gap },
            )
            compactTileBar.addView(
                compactCancelBtn,
                LayoutParams(LayoutParams.WRAP_CONTENT, btnH).apply { marginStart = gap },
            )
        }
        if (!plan.expandOnLeft) {
            compactTileBar.addView(compactExpandButton, LayoutParams(expandW, LayoutParams.MATCH_PARENT))
        }
    }

    private fun applyCandidateLineOrder(mode: String) {
        candidateLine.removeAllViews()
        if (inlinePreeditOnly) {
            (amendControls.parent as? ViewGroup)?.removeView(amendControls)
        }
        when (mode) {
            OneHandStrip.RIGHT -> {
                candidateLine.addView(expandButton, LayoutParams(dp(44), LayoutParams.MATCH_PARENT))
                candidateLine.addView(candidateBar, LayoutParams(0, LayoutParams.MATCH_PARENT, 1f))
                if (inlinePreeditOnly) {
                    candidateLine.addView(amendControls, LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.MATCH_PARENT))
                }
            }
            OneHandStrip.LEFT -> {
                if (inlinePreeditOnly) {
                    candidateLine.addView(amendControls, LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.MATCH_PARENT))
                }
                candidateLine.addView(candidateBar, LayoutParams(0, LayoutParams.MATCH_PARENT, 1f))
                candidateLine.addView(expandButton, LayoutParams(dp(44), LayoutParams.MATCH_PARENT))
            }
            else -> {
                candidateLine.addView(candidateBar, LayoutParams(0, LayoutParams.MATCH_PARENT, 1f))
                if (inlinePreeditOnly) {
                    candidateLine.addView(amendControls, LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.MATCH_PARENT))
                }
                candidateLine.addView(expandButton, LayoutParams(dp(44), LayoutParams.MATCH_PARENT))
            }
        }
    }

    private fun applyPreeditOrder(mode: String) {
        val right = mode == OneHandStrip.RIGHT
        val compact = KeyboardDimens.barPreeditDp < 20f
        val modeH = dp(if (compact) 13 else 15)
        preeditStrip.rightAligned = right
        if (inlinePreeditOnly) return
        preeditRow.removeAllViews()
        (amendControls.parent as? ViewGroup)?.removeView(amendControls)
        when (mode) {
            OneHandStrip.RIGHT -> {
                preeditRow.setPadding(0, 0, dp(6), 0)
                pagerText.setPadding(dp(8), 0, dp(6), 0)
                preeditRow.addView(pagerText, LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.MATCH_PARENT))
                preeditRow.addView(preeditStrip, LayoutParams(0, LayoutParams.MATCH_PARENT, 1f))
                preeditRow.addView(modeLabel, LayoutParams(LayoutParams.WRAP_CONTENT, modeH))
                preeditRow.addView(amendControls, LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.MATCH_PARENT))
            }
            OneHandStrip.LEFT -> {
                preeditRow.setPadding(dp(6), 0, 0, 0)
                pagerText.setPadding(dp(6), 0, dp(8), 0)
                preeditRow.addView(amendControls, LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.MATCH_PARENT))
                preeditRow.addView(modeLabel, LayoutParams(LayoutParams.WRAP_CONTENT, modeH))
                preeditRow.addView(preeditStrip, LayoutParams(0, LayoutParams.MATCH_PARENT, 1f))
                preeditRow.addView(pagerText, LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.MATCH_PARENT))
            }
            else -> {
                preeditRow.setPadding(dp(10), 0, 0, 0)
                pagerText.setPadding(dp(6), 0, dp(8), 0)
                preeditRow.addView(modeLabel, LayoutParams(LayoutParams.WRAP_CONTENT, modeH))
                preeditRow.addView(preeditStrip, LayoutParams(0, LayoutParams.MATCH_PARENT, 1f))
                preeditRow.addView(amendControls, LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.MATCH_PARENT))
                preeditRow.addView(pagerText, LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.MATCH_PARENT))
            }
        }
    }

    private fun applyEditorTopOrder(plan: SentenceEditorLayout.AlignmentPlan) {
        editorTopRow.removeAllViews()
        val btnH = dp((editorTopHeightDp - 4f).coerceIn(16f, 26f))
        val gap = dp(4)
        val sidePad = dp(6)
        if (plan.controlsOnLeft) {
            editorTopRow.setPadding(sidePad, 0, 0, 0)
            editorTopRow.addView(editorCancelBtn, LayoutParams(LayoutParams.WRAP_CONTENT, btnH))
            editorTopRow.addView(
                editorConfirmBtn,
                LayoutParams(LayoutParams.WRAP_CONTENT, btnH).apply { marginStart = gap },
            )
            editorTopRow.addView(
                editorWarningBadge,
                LayoutParams(LayoutParams.WRAP_CONTENT, btnH).apply { marginStart = gap },
            )
            editorTopRow.addView(sentenceTileStrip, LayoutParams(0, LayoutParams.MATCH_PARENT, 1f))
        } else {
            editorTopRow.setPadding(0, 0, sidePad, 0)
            editorTopRow.addView(sentenceTileStrip, LayoutParams(0, LayoutParams.MATCH_PARENT, 1f))
            editorTopRow.addView(
                editorWarningBadge,
                LayoutParams(LayoutParams.WRAP_CONTENT, btnH).apply { marginStart = gap },
            )
            editorTopRow.addView(
                editorConfirmBtn,
                LayoutParams(LayoutParams.WRAP_CONTENT, btnH).apply { marginStart = gap },
            )
            editorTopRow.addView(
                editorCancelBtn,
                LayoutParams(LayoutParams.WRAP_CONTENT, btnH).apply { marginStart = gap },
            )
        }
    }

    /** 核心构造期 / 切方案现编词库时的提示（显示在工具栏中间，见 [refreshCenterNote]） */
    private var preparing = false

    /** 当前编码（展开态下候选行让位给工具栏，编码改在工具栏中间显示） */
    private var currentPreedit = ""

    private var incognito = false

    // ── 剪贴板建议胶囊（State.CLIPBOARD，严格复用 TOTAL_DP 恒定高度） ──
    private var clipboardFullText: String? = null
    private var clipboardVisible = false
    private val clipboardTimeoutRunnable = Runnable {
        if (clipboardVisible || state == State.CLIPBOARD) {
            hideClipboardInternal(notifyDismiss = true)
        }
    }

    private val clipboardIconDrawable = ClipboardIconDrawable(density, Palette.current.accentText)

    private val clipboardPill = TextView(context).apply {
        setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13.5f)
        includeFontPadding = false
        maxLines = 1
        ellipsize = TextUtils.TruncateAt.END
        gravity = Gravity.CENTER_VERTICAL
        setTextColor(Palette.current.text)
        setCompoundDrawablesRelative(clipboardIconDrawable, null, null, null)
        compoundDrawablePadding = dp(6)
        setPadding(dp(12), 0, dp(14), 0)
        background = makeClipboardPillBackground()
        setHapticClick {
            val text = clipboardFullText
            cancelClipboardTimer()
            clipboardFullText = null
            clipboardVisible = false
            if (state == State.CLIPBOARD) {
                applyState(State.TOOLBAR)
            }
            if (text != null) {
                listener.onClipboardPaste(text)
            }
        }
    }

    private val clipboardPillSlot = FrameLayout(context).apply {
        addView(
            clipboardPill,
            FrameLayout.LayoutParams(
                LayoutParams.WRAP_CONTENT,
                dp(CLIPBOARD_PILL_HEIGHT_DP),
                Gravity.CENTER,
            ).apply {
                marginStart = dp(4)
                marginEnd = dp(4)
            },
        )
    }

    private val clipboardDismissBtn = TextView(context).apply {
        text = "×"
        contentDescription = "关闭剪贴板建议"
        setTextSize(TypedValue.COMPLEX_UNIT_DIP, 18f)
        includeFontPadding = false
        gravity = Gravity.CENTER
        setTextColor(Palette.current.hint)
        background = makeClipboardDismissBackground()
        setHapticClick { hideClipboardInternal(notifyDismiss = true) }
    }

    private val clipboardRow = LinearLayout(context).apply {
        orientation = HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        layoutDirection = View.LAYOUT_DIRECTION_LTR
        setBackgroundColor(Palette.current.barBackground)
    }

    private fun clipboardPillHeightDp(): Float =
        minOf(CLIPBOARD_PILL_HEIGHT_DP, TOTAL_DP - 6f).coerceAtLeast(24f)

    private fun applyClipboardOrder(mode: String) {
        clipboardRow.removeAllViews()
        val pillH = dp(clipboardPillHeightDp())
        val dismissW = dp(CLIPBOARD_DISMISS_WIDTH_DP)
        val pillGravity = when (mode) {
            OneHandStrip.RIGHT -> Gravity.END or Gravity.CENTER_VERTICAL
            OneHandStrip.LEFT -> Gravity.START or Gravity.CENTER_VERTICAL
            else -> Gravity.CENTER
        }
        (clipboardPill.layoutParams as? FrameLayout.LayoutParams)?.let { lp ->
            lp.gravity = pillGravity
            lp.height = pillH
            clipboardPill.layoutParams = lp
        } ?: run {
            clipboardPill.layoutParams = FrameLayout.LayoutParams(
                LayoutParams.WRAP_CONTENT,
                pillH,
                pillGravity,
            ).apply {
                marginStart = dp(4)
                marginEnd = dp(4)
            }
        }
        when (mode) {
            OneHandStrip.RIGHT -> {
                clipboardRow.setPadding(dp(4), 0, dp(TOOLBAR_SIDE_PAD_DP), 0)
                clipboardRow.addView(clipboardDismissBtn, LayoutParams(dismissW, LayoutParams.MATCH_PARENT))
                clipboardRow.addView(clipboardPillSlot, LayoutParams(0, LayoutParams.MATCH_PARENT, 1f))
            }
            OneHandStrip.LEFT -> {
                clipboardRow.setPadding(dp(TOOLBAR_SIDE_PAD_DP), 0, dp(4), 0)
                clipboardRow.addView(clipboardPillSlot, LayoutParams(0, LayoutParams.MATCH_PARENT, 1f))
                clipboardRow.addView(clipboardDismissBtn, LayoutParams(dismissW, LayoutParams.MATCH_PARENT))
            }
            else -> {
                clipboardRow.setPadding(dp(TOOLBAR_SIDE_PAD_DP), 0, dp(4), 0)
                clipboardRow.addView(clipboardPillSlot, LayoutParams(0, LayoutParams.MATCH_PARENT, 1f))
                clipboardRow.addView(clipboardDismissBtn, LayoutParams(dismissW, LayoutParams.MATCH_PARENT))
            }
        }
    }

    private fun makeClipboardPillBackground(): StateListDrawable {
        val p = Palette.current
        val radius = (clipboardPillHeightDp() / 2f) * density
        val strokePx = dp(1f).coerceAtLeast(1)
        val normal = GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = radius
            setColor(p.surface)
            setStroke(strokePx, p.border)
        }
        val pressed = GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = radius
            setColor(p.keyPressed)
            setStroke(strokePx, p.border)
        }
        return StateListDrawable().apply {
            addState(intArrayOf(android.R.attr.state_pressed), pressed)
            addState(intArrayOf(), normal)
        }
    }

    private fun makeClipboardDismissBackground(): StateListDrawable {
        val pressedShape = GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = 8f * density
            setColor(Palette.current.keyPressed)
        }
        val pressed = InsetDrawable(pressedShape, dp(5), dp(6), dp(5), dp(6))
        return StateListDrawable().apply {
            addState(intArrayOf(android.R.attr.state_pressed), pressed)
            addState(intArrayOf(), GradientDrawable().apply { setColor(0) })
        }
    }

    // ── 主行 ─────────────────────────────────────────────────────
    private val mainRow: FrameLayout
    private val candidateRow: View
    private val toolbar: View

    private var state = State.TOOLBAR
    private var hasCandidates = false

    /**
     * 条区该停在候选态吗：有候选，或者有编码（生僻码、打错码零候选时编码行也要让人看到）。
     * 所有「回候选态还是回工具栏」的判断都用它，别再单看 [hasCandidates]。
     * 准备词库时例外：提示写在工具栏中间，候选态会把它藏住。
     */
    private val wantsCandidateRow: Boolean
        get() = !preparing && (hasCandidates || currentPreedit.isNotEmpty())

    private val wantsSentenceEditor: Boolean
        get() = !preparing &&
            currentPreedit.isNotEmpty() &&
            (currentAmendUi.isAmending || editorController.dockedEditorStrip)

    /** 候选是否已在下方面板铺开（见 [setExpanded]） */
    private var expanded = false

    /** 候选态尾格：展开全部候选 */
    private val expandButton = PanelIcon(context).apply {
        glyph = PanelIcon.Glyph.EXPAND
        setHapticClick { listener.onToggleExpanded() }
    }

    /**
     * 工具栏尾格：与 [expandButton] 同一个屏幕位置（条区最右）。
     *
     * 常态是「收起键盘」；候选展开时变「返回」——用户看到的就是「原下拉钮的位置
     * 变成了返回」。两个动作共用一格而不是并排两格：这一格的语义恒为
     * 「离开当前这层」，并排反而要用户分辨两个下箭头。
     */
    /**
     * 无痕标记：放在空闲工具栏中间那块空地上。无痕是「看不见的状态」，忘了关就一直学不会，
     * 必须常驻可见；只在工具栏态显示（打字时条区归候选）。
     */
    private val incognitoLabel = TextView(context).apply {
        gravity = Gravity.CENTER_VERTICAL
        textSize = 13f
        maxLines = 1
        ellipsize = TextUtils.TruncateAt.END
        setTextColor(Palette.current.hint)
    }

    /** 无痕时写在字前面的图标（与快捷面板「无痕」格同一个矢量图标，不用 emoji） */
    private val incognitoIcon = PanelIcon(context).apply {
        glyph = PanelIcon.Glyph.INCOGNITO
        tint = Palette.current.hint
        scale = 0.9f
        decorative = true
        visibility = GONE
    }

    /**
     * 中间那一格（图标 + 字）。INVISIBLE 不是 GONE：它兼做中间的弹性占位，GONE 掉尾格就挤到左边去了
     */
    private val centerNote = LinearLayout(context).apply {
        orientation = HORIZONTAL
        gravity = Gravity.CENTER
        addView(incognitoIcon, LayoutParams(dp(18), dp(18)).apply { marginEnd = dp(4) })
        addView(incognitoLabel, LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.MATCH_PARENT))
        visibility = INVISIBLE
    }

    /** 工具栏上常驻的功能按钮，排在「快捷功能」之后 */
    private val pinnedRow = LinearLayout(context).apply { orientation = HORIZONTAL }

    /** 设置常驻按钮（顺序即排列顺序）。快捷面板里编辑完、每次弹键盘时由 Service 调 */
    fun setPinned(items: List<ToolbarItem>) {
        pinnedRow.removeAllViews()
        for (item in items) {
            val glyph = item.glyph
            val view: View = if (glyph != null) {
                icon(glyph) { listener.onToolbarItem(item) }.apply {
                    boxDp = TOOLBAR_ICON_BOX_DP
                    chipDp = if (iconChip) TOOLBAR_CHIP_DP else 0f
                }
            } else {
                TextView(context).apply {
                    text = item.text
                    textSize = 17f
                    gravity = Gravity.CENTER
                    setTextColor(Palette.current.icon)
                    setOnClickListener {
                        KeyHaptics.tap(it, KeyHaptics.FeedbackKind.TICK)
                        listener.onToolbarItem(item)
                    }
                }
            }
            view.contentDescription = item.label
            pinnedRow.addView(view, LayoutParams(dp(TOOLBAR_ICON_DP), LayoutParams.MATCH_PARENT))
        }
    }

    /** 学习是否暂停（手动无痕或输入框要求），见 [incognitoLabel] */
    fun setIncognito(on: Boolean) {
        incognito = on
        refreshCenterNote()
    }

    /**
     * 工具栏中间那一格写什么：准备词库 > 展开态的编码 > 无痕。
     * 三者都只在工具栏态可见，共用一格免得互相挤。
     */
    private fun refreshCenterNote() {
        val text = when {
            preparing -> PREPARING_TEXT
            expanded && currentPreedit.isNotEmpty() ->
                AmendUiPresenter.expandedSummary(currentPreedit, currentAmendUi)
            incognito -> "无痕"
            else -> ""
        }
        incognitoLabel.text = text
        incognitoLabel.setTextColor(if (preparing) Palette.current.preedit else Palette.current.hint)
        incognitoIcon.visibility = if (text == "无痕" && !preparing) VISIBLE else GONE
        centerNote.visibility = if (text.isEmpty()) INVISIBLE else VISIBLE
    }

    private val trailingIcon = PanelIcon(context).apply {
        glyph = PanelIcon.Glyph.COLLAPSE
        boxDp = TOOLBAR_COLLAPSE_BOX_DP
        setHapticClick {
            if (expanded) listener.onToggleExpanded() else listener.onToolbarAction(ToolbarAction.HIDE_IME)
        }
    }

    private val gridIcon = icon(PanelIcon.Glyph.GRID) { listener.onToolbarAction(ToolbarAction.QUICK_PANEL) }
        .apply { boxDp = TOOLBAR_ICON_BOX_DP }

    init {
        orientation = VERTICAL

        // ── 候选态：编码行 + 候选行（含展开钮；inline_preedit 时补码芯片折叠进候选行尾） ──
        candidateLine = LinearLayout(context).apply {
            orientation = HORIZONTAL
            layoutDirection = View.LAYOUT_DIRECTION_LTR
            addView(
                candidateBar,
                LayoutParams(0, LayoutParams.MATCH_PARENT, 1f),
            )
            if (inlinePreeditOnly) {
                addView(amendControls, LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.MATCH_PARENT))
            }
            addView(
                expandButton,
                LayoutParams(dp(44), LayoutParams.MATCH_PARENT),
            )
        }
        candidateRow = LinearLayout(context).apply {
            orientation = VERTICAL
            setBackgroundColor(Palette.current.barBackground)
            addView(preeditRow, LayoutParams(MATCH, dp(KeyboardDimens.barPreeditDp)))
            addView(candidateLine, LayoutParams(MATCH, 0, 1f))
        }

        // ── 句中改字态：上行大汉字瓦片条（~48%） + 下行单行候选条（~52%），严格复用 TOTAL_DP ──
        applyEditorTopOrder(SentenceEditorLayout.alignmentFor(oneHandMode))
        sentenceEditorRow = LinearLayout(context).apply {
            orientation = VERTICAL
            setBackgroundColor(Palette.current.barBackground)
            addView(editorTopRow, LayoutParams(MATCH, dp(editorTopHeightDp)))
            addView(editorCandidateBar, LayoutParams(MATCH, 0, 1f))
        }

        // ── 方案 A 单行 `42dp` 瓦片条 ──
        applyCompactTileBarOrder(SentenceEditorLayout.compactTileBarPlan(oneHandMode))

        // ── 剪贴板建议态 ──
        applyClipboardOrder(oneHandMode)

        // ── 主行：工具栏 ──
        toolbar = buildToolbar()

        mainRow = FrameLayout(context).apply {
            addView(toolbar, FrameLayout.LayoutParams(MATCH, MATCH))
            addView(candidateRow, FrameLayout.LayoutParams(MATCH, MATCH))
            addView(sentenceEditorRow, FrameLayout.LayoutParams(MATCH, MATCH))
            addView(compactTileBar, FrameLayout.LayoutParams(MATCH, MATCH))
            addView(clipboardRow, FrameLayout.LayoutParams(MATCH, MATCH))
        }

        addView(mainRow, LayoutParams(MATCH, MATCH))
        applyState(State.TOOLBAR)
    }

    override fun onDetachedFromWindow() {
        cancelClipboardTimer()
        if (clipboardVisible || state == State.CLIPBOARD) {
            clipboardFullText = null
            clipboardVisible = false
            if (state == State.CLIPBOARD) {
                applyState(State.TOOLBAR)
            }
        }
        super.onDetachedFromWindow()
    }

    /** 条区自身高度写死为 [TOTAL_DP]——它是"总高恒定"这条规矩的落点 */
    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        super.onMeasure(
            widthMeasureSpec,
            MeasureSpec.makeMeasureSpec(KeyboardDimens.barHeightPx(density), MeasureSpec.EXACTLY),
        )
    }

    /**
     * 候选帧到达：更新编码栏与候选栏。
     *
     * 编码栏的显隐只看 [preedit] 是否为空，**不看候选是否为空**：有编码但零候选
     * （生僻码、打错码）时编码栏仍要显示，否则用户看不到自己打了什么。
     */
    fun setCandidateFrame(
        items: List<String>,
        preedit: String,
        modeLabel: String,
        page: Int,
        totalPages: Int,
        comments: List<String> = emptyList(),
        segments: List<List<TextSegment>> = emptyList(),
        allowExpand: Boolean = true,
        preeditSegments: List<PreeditSegment> = emptyList(),
        amendUi: AmendUiState = AmendUiState.NONE,
        highlightFirst: Boolean = true,
    ) {
        candidateBar.setCandidates(items, comments, segments, highlightFirst = highlightFirst)
        hasCandidates = items.isNotEmpty()
        expandButton.visibility = if (allowExpand) VISIBLE else GONE
        compactExpandButton.visibility = if (allowExpand) VISIBLE else GONE

        currentPreedit = preedit
        currentPreeditSegments = preeditSegments
        currentAmendUi = amendUi
        if (preedit.isNotEmpty()) preparing = false
        val showEditor = editorController.onCandidateFrame(preedit.isNotEmpty(), amendUi)
        preeditStrip.update(preedit, preeditSegments, amendUi)
        updateAmendControls(preedit.isNotEmpty(), amendUi, hasCandidates)
        if (compactOneHandBar && preedit.isNotEmpty() && (!verticalRailCollapsed || !hasCandidates)) {
            compactTileStrip.update(preedit, preeditSegments, amendUi)
            updateCompactActions(amendUi, hasCandidates)
            editorCandidateBar.setCandidates(emptyList())
        } else if (showEditor && !compactOneHandBar) {
            sentenceTileStrip.update(preedit, preeditSegments, amendUi)
            editorCandidateBar.setCandidates(items, comments, segments, highlightFirst = true)
            updateEditorActions(amendUi, hasCandidates)
        } else {
            editorCandidateBar.setCandidates(emptyList())
        }
        this.modeLabel.text = modeLabel
        this.modeLabel.visibility = if (modeLabel.isEmpty() || preedit.isEmpty()) GONE else VISIBLE
        pagerText.text = if (showPageNo && preedit.isNotEmpty() && totalPages > 1) "$page/$totalPages" else ""
        refreshCenterNote()

        // 展开态下主行归工具栏管：候选正在下方网格里铺开，条上不再重复一份
        if (expanded) {
            // 但 hasCandidates 已更新——收起时要据此决定回候选态还是工具栏态
            return
        }
        refreshVisibleState()
    }

    /** 续取到货：只把新的一段交给候选栏（不重量已有项，见 CandidateBarView 的说明） */
    /** 核心扩容重建后整份替换（保留滚动位置），见 [CandidateBarView.replaceCandidates] */
    fun replaceCandidates(
        items: List<String>,
        comments: List<String>,
        segments: List<List<TextSegment>> = emptyList(),
    ) {
        candidateBar.replaceCandidates(items, comments, segments)
        if (state == State.SENTENCE_EDITOR) {
            editorCandidateBar.replaceCandidates(items, comments, segments)
        }
        hasCandidates = items.isNotEmpty()
    }

    fun appendCandidates(
        more: List<String>,
        moreComments: List<String> = emptyList(),
        moreSegments: List<List<TextSegment>> = emptyList(),
    ) {
        if (more.isEmpty()) return
        candidateBar.appendCandidates(more, moreComments, moreSegments)
        if (state == State.SENTENCE_EDITOR) {
            editorCandidateBar.appendCandidates(more, moreComments, moreSegments)
        }
        hasCandidates = true
    }

    /**
     * 候选全览面板的开合：条区随之在「候选行」与「工具栏（快捷模式）」之间切换，
     * 尾格同步在「收起键盘」与「返回」之间切换。
     */
    fun setExpanded(expanded: Boolean) {
        this.expanded = expanded
        trailingIcon.glyph =
            if (expanded) PanelIcon.Glyph.BACK else PanelIcon.Glyph.COLLAPSE
        refreshCenterNote()
        refreshVisibleState()
    }

    /**
     * 核心尚在后台构造 / 切方案现编词库：工具栏中间写一行提示。
     *
     * 不弹 Toast、不禁用键盘——用户此时按键会直接上屏英文（宿主默认行为），
     * 键盘照常可用，只是没有中文候选。给一行静态提示即可，别打断输入。
     */
    fun setPreparing(preparing: Boolean) {
        this.preparing = preparing
        refreshCenterNote()
        if (!expanded) {
            refreshVisibleState()
        }
    }

    private fun updateEditorActions(ui: AmendUiState, hasCandidates: Boolean) {
        val showConfirm = AmendUiPresenter.canConfirm(ui, hasCandidates)
        editorConfirmBtn.visibility = if (showConfirm) VISIBLE else GONE
        val warn = ui.warning.orEmpty()
        editorWarningBadge.text = warn
        editorWarningBadge.visibility = if (warn.isNotEmpty()) VISIBLE else GONE
    }

    private fun updateCompactActions(ui: AmendUiState, hasCandidates: Boolean) {
        val amending = ui.isAmending
        val showConfirm = AmendUiPresenter.canConfirm(ui, hasCandidates)
        compactConfirmBtn.visibility = if (amending && showConfirm) VISIBLE else GONE
        compactCancelBtn.visibility = if (amending) VISIBLE else GONE
        val warn = if (amending) ui.warning.orEmpty() else ""
        compactWarningBadge.text = warn
        compactWarningBadge.visibility = if (warn.isNotEmpty()) VISIBLE else GONE
    }

    private fun refreshVisibleState() {
        val target = when {
            expanded -> State.TOOLBAR
            compactOneHandBar -> when {
                preparing -> State.TOOLBAR
                currentPreedit.isNotEmpty() && (!verticalRailCollapsed || !hasCandidates) -> State.TILE_BAR
                hasCandidates || currentPreedit.isNotEmpty() -> State.CANDIDATES
                clipboardVisible -> State.CLIPBOARD
                else -> State.TOOLBAR
            }
            wantsSentenceEditor -> State.SENTENCE_EDITOR
            wantsCandidateRow -> State.CANDIDATES
            else -> if (clipboardVisible) State.CLIPBOARD else State.TOOLBAR
        }
        applyState(target)
    }

    private fun updateAmendControls(hasPreedit: Boolean, ui: AmendUiState, hasCandidates: Boolean) {
        val pres = AmendUiPresenter.present(ui, hasPreedit, hasCandidates)
        currentChipAction = pres.chipAction
        if (!pres.visible) {
            amendControls.visibility = GONE
            return
        }
        amendChip.text = pres.chipText
        amendChip.contentDescription = pres.contentDescription
        amendChip.background = makeAmendPillDrawable(
            isWarning = pres.isWarning,
            stroked = ui.isAmending,
        )
        amendConfirmBtn.visibility = if (pres.showConfirm) VISIBLE else GONE
        amendCancelBtn.visibility = if (pres.showCancel) VISIBLE else GONE
        amendControls.visibility = VISIBLE
    }

    /**
     * 在主行展示剪贴板粘贴胶囊；若当前处于 `CANDIDATES` / `SENTENCE_EDITOR`（或候选展开态）
     * 则不打断。若处于 `TOOLBAR` 或 `CLIPBOARD`，展示胶囊并启动自动隐藏定时器。
     */
    fun showClipboardSuggestion(
        preview: String,
        fullText: String,
        isSensitive: Boolean,
        timeoutMs: Long = DEFAULT_CLIPBOARD_TIMEOUT_MS,
    ) {
        if (expanded || (state != State.TOOLBAR && state != State.CLIPBOARD)) return
        cancelClipboardTimer()
        clipboardFullText = fullText
        clipboardVisible = true
        val displayText = if (isSensitive) "密码 ••••" else preview
        clipboardPill.text = displayText
        clipboardPill.contentDescription = if (isSensitive) "粘贴敏感内容" else "粘贴：$displayText"
        applyState(State.CLIPBOARD)
        if (timeoutMs > 0L) {
            postDelayed(clipboardTimeoutRunnable, timeoutMs)
        }
    }

    /** 主动收起剪贴板建议胶囊并取消定时器（不触发 [Listener.onClipboardDismiss]）。 */
    fun dismissClipboardSuggestion() {
        cancelClipboardTimer()
        val wasClipboard = clipboardVisible || state == State.CLIPBOARD
        clipboardFullText = null
        clipboardVisible = false
        if (wasClipboard && state == State.CLIPBOARD) {
            refreshVisibleState()
        }
    }

    /** 同步当前 [Palette.current] 配色（含剪贴板建议胶囊与关闭按钮）。 */
    fun applyTheme() {
        val p = Palette.current
        preeditRow.setBackgroundColor(p.barBackground)
        modeLabel.setTextColor(p.onAccent)
        (modeLabel.background as? GradientDrawable)?.setColor(p.accent)
        pagerText.setTextColor(p.hint)
        amendChip.setTextColor(p.accentText)
        amendChip.background = makeAmendPillDrawable(
            isWarning = !currentAmendUi.warning.isNullOrEmpty(),
            stroked = currentAmendUi.isAmending,
        )
        amendConfirmBtn.setTextColor(p.onAccent)
        (amendConfirmBtn.background as? GradientDrawable)?.setColor(p.accent)
        amendCancelBtn.setTextColor(p.hint)
        (amendCancelBtn.background as? GradientDrawable)?.setColor(p.keySpecial)
        editorTopRow.setBackgroundColor(p.barBackground)
        editorConfirmBtn.setTextColor(p.onAccent)
        (editorConfirmBtn.background as? GradientDrawable)?.setColor(p.accent)
        editorCancelBtn.setTextColor(p.text)
        (editorCancelBtn.background as? GradientDrawable)?.setColor(p.keySpecial)
        editorWarningBadge.setTextColor(p.accentText)
        (editorWarningBadge.background as? GradientDrawable)?.setColor(
            AmendUiPresenter.withAlpha(p.accent, 36),
        )
        candidateRow.setBackgroundColor(p.barBackground)
        sentenceEditorRow.setBackgroundColor(p.barBackground)
        sentenceTileStrip.applyTheme()
        compactTileBar.setBackgroundColor(p.barBackground)
        compactTileStrip.applyTheme()
        compactExpandButton.tint = p.icon
        compactConfirmBtn.setTextColor(p.onAccent)
        (compactConfirmBtn.background as? GradientDrawable)?.setColor(p.accent)
        compactCancelBtn.setTextColor(p.text)
        (compactCancelBtn.background as? GradientDrawable)?.setColor(p.keySpecial)
        compactWarningBadge.setTextColor(p.accentText)
        (compactWarningBadge.background as? GradientDrawable)?.setColor(
            AmendUiPresenter.withAlpha(p.accent, 36),
        )
        toolbar.setBackgroundColor(p.barBackground)
        incognitoLabel.setTextColor(if (preparing) p.preedit else p.hint)
        incognitoIcon.tint = p.hint
        gridIcon.tint = p.icon
        trailingIcon.tint = p.icon
        expandButton.tint = p.icon
        for (i in 0 until pinnedRow.childCount) {
            when (val child = pinnedRow.getChildAt(i)) {
                is PanelIcon -> child.tint = p.icon
                is TextView -> child.setTextColor(p.icon)
            }
        }
        clipboardRow.setBackgroundColor(p.barBackground)
        clipboardIconDrawable.setTintColor(p.accentText)
        clipboardPill.setTextColor(p.text)
        clipboardPill.background = makeClipboardPillBackground()
        clipboardDismissBtn.setTextColor(p.hint)
        clipboardDismissBtn.background = makeClipboardDismissBackground()
    }

    private fun cancelClipboardTimer() {
        removeCallbacks(clipboardTimeoutRunnable)
    }

    private fun hideClipboardInternal(notifyDismiss: Boolean) {
        cancelClipboardTimer()
        clipboardFullText = null
        clipboardVisible = false
        if (state == State.CLIPBOARD) {
            applyState(State.TOOLBAR)
        }
        if (notifyDismiss) {
            listener.onClipboardDismiss()
        }
    }

    private fun applyState(newState: State) {
        if (newState != State.CLIPBOARD) {
            cancelClipboardTimer()
            clipboardFullText = null
            clipboardVisible = false
        }
        state = newState
        toolbar.visibility = if (newState == State.TOOLBAR) VISIBLE else GONE
        candidateRow.visibility = if (newState == State.CANDIDATES) VISIBLE else GONE
        sentenceEditorRow.visibility = if (newState == State.SENTENCE_EDITOR) VISIBLE else GONE
        compactTileBar.visibility = if (newState == State.TILE_BAR) VISIBLE else GONE
        clipboardRow.visibility = if (newState == State.CLIPBOARD) VISIBLE else GONE
    }

    private fun dp(value: Float): Int = (value * density).toInt()

    private fun dp(value: Int): Int = (value * density).toInt()

    /**
     * 空闲工具栏，按大众布局（豆包 / 微信，docs/android-ime-features.md §14.1）只放两格：
     * 左端是快捷面板入口（表情、剪贴板、文本编辑、设置都在面板里），右端是尾格
     * （见 [trailingIcon]），中间留空。此前常驻 6 个等宽图标，空闲时满屏是按钮。
     */
    private fun buildToolbar(): View = LinearLayout(context).apply {
        orientation = HORIZONTAL
        setBackgroundColor(Palette.current.barBackground)
        setPadding(dp(TOOLBAR_SIDE_PAD_DP), 0, dp(TOOLBAR_SIDE_PAD_DP), 0)
        addView(gridIcon, LayoutParams(dp(TOOLBAR_ICON_DP), LayoutParams.MATCH_PARENT))
        addView(pinnedRow, LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.MATCH_PARENT))
        addView(centerNote, LayoutParams(0, LayoutParams.MATCH_PARENT, 1f))
        addView(trailingIcon, LayoutParams(dp(TOOLBAR_ICON_DP), LayoutParams.MATCH_PARENT))
    }

    private fun icon(glyph: PanelIcon.Glyph, onClick: () -> Unit): PanelIcon =
        PanelIcon(context).apply {
            this.glyph = glyph
            setHapticClick { onClick() }
        }

    /** 24×24 网格下的线性剪贴板图标，避免依赖额外 SVG 资源。 */
    private class ClipboardIconDrawable(
        density: Float,
        tintColor: Int,
    ) : Drawable() {
        private val sizePx = (16f * density).toInt().coerceAtLeast(1)
        private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeCap = Paint.Cap.ROUND
            strokeJoin = Paint.Join.ROUND
            strokeWidth = 2f
            color = tintColor
        }
        private val boardPath = Path().apply {
            moveTo(16f, 4f)
            lineTo(17f, 4f)
            quadTo(19f, 4f, 19f, 6f)
            lineTo(19f, 19f)
            quadTo(19f, 21f, 17f, 21f)
            lineTo(7f, 21f)
            quadTo(5f, 21f, 5f, 19f)
            lineTo(5f, 6f)
            quadTo(5f, 4f, 7f, 4f)
            lineTo(8f, 4f)
        }
        private val clipRect = RectF(8f, 2f, 16f, 6f)

        init {
            setBounds(0, 0, sizePx, sizePx)
        }

        fun setTintColor(color: Int) {
            paint.color = color
            invalidateSelf()
        }

        override fun getIntrinsicWidth(): Int = sizePx

        override fun getIntrinsicHeight(): Int = sizePx

        override fun draw(canvas: Canvas) {
            val b = bounds
            val side = minOf(b.width(), b.height()).toFloat()
            if (side <= 0f) return
            val scale = side / 24f
            canvas.save()
            canvas.translate(b.left + (b.width() - side) / 2f, b.top + (b.height() - side) / 2f)
            canvas.scale(scale, scale)
            canvas.drawRoundRect(clipRect, 1.2f, 1.2f, paint)
            canvas.drawPath(boardPath, paint)
            canvas.restore()
        }

        override fun setAlpha(alpha: Int) {
            paint.alpha = alpha
            invalidateSelf()
        }

        override fun setColorFilter(colorFilter: ColorFilter?) {
            paint.colorFilter = colorFilter
            invalidateSelf()
        }

        @Deprecated("Deprecated in Java")
        override fun getOpacity(): Int = PixelFormat.TRANSLUCENT
    }
}
