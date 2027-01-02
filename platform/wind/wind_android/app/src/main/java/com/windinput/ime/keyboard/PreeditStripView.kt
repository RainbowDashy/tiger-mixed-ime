package com.windinput.ime.keyboard

import android.content.Context
import android.graphics.Canvas
import android.graphics.DashPathEffect
import android.graphics.Paint
import android.graphics.RectF
import android.text.TextPaint
import android.text.TextUtils
import android.view.MotionEvent
import android.view.View
import android.view.ViewConfiguration
import com.windinput.ime.core.AmendPhase
import com.windinput.ime.core.AmendUiState
import com.windinput.ime.core.PreeditFocusKind
import com.windinput.ime.core.PreeditSegment
import kotlin.math.abs

/** 补码芯片主按钮的点击动作语义 */
enum class AmendChipAction {
    NONE,
    TRIGGER,
    CONFIRM,
}

/**
 * 2-态字位放大镜补码芯片与预编辑段的纯状态投影（可在 JVM 上直接单测，无 Android View 依赖）。
 *
 * - `NORMAL`（`canAmend == true`）：轻量「改字」芯片；
 * - `SLOT_FOCUS` + `editingRaw == true`：`✎ 码|`（或 `✎ |`）+ 草稿可确认时显 `✓` + `×`；
 * - `SLOT_FOCUS` + `auxKeys.isNotEmpty()`：`[+${aux}_]` + `✓` + `×`；
 * - `SLOT_FOCUS`（无辅码、非改码）：`改·字`（或 `改字`）+ `×`。
 */
data class AmendChipPresentation(
    val visible: Boolean = false,
    val chipText: String = "",
    val chipAction: AmendChipAction = AmendChipAction.NONE,
    val showConfirm: Boolean = false,
    val showCancel: Boolean = false,
    val isWarning: Boolean = false,
    val contentDescription: String = "",
)

/** 2-态句中改字预编辑段、瓦片与芯片展示纯逻辑（JVM 可单测） */
object AmendUiPresenter {

    /**
     * 当前 `SlotFocus` 状态是否真正具备可确认目标（用于统一驱动 `BarView` 与 `PreeditStripView` 的 `✓` 显隐）：
     * - 辅码筛选态（`auxKeys.isNotEmpty()`）始终可确认；
     * - 原码编辑态（`editingRaw`）仅在草稿非空且满足以下任一条件时可确认：
     *   1. 核心已产出候选（如虎码 1 码 `Single1` 或 `>=2` 码汉字草稿）；
     *   2. 非 CJK 非空草稿（核心固定置 `focusSurface == focusRawCode` 且候选为空）；
     *   3. 草稿长度 `>= 2`。
     *   魔虎自然码 1 码残缺汉字草稿（0 候选、`focusSurface == ""`）返回 `false`，隐藏 `✓`。
     */
    fun canConfirm(ui: AmendUiState, hasCandidates: Boolean): Boolean {
        if (!ui.isAmending) return false
        if (ui.auxKeys.isNotEmpty()) return true
        if (!ui.editingRaw || ui.focusRawCode.isEmpty()) return false
        return hasCandidates ||
            (ui.focusSurface.isNotEmpty() && ui.focusSurface == ui.focusRawCode) ||
            ui.focusRawCode.length >= 2
    }

    fun present(
        ui: AmendUiState,
        hasPreedit: Boolean,
        hasCandidates: Boolean = false,
    ): AmendChipPresentation {
        if (!hasPreedit) return AmendChipPresentation(visible = false)
        return when (ui.phase) {
            AmendPhase.NORMAL -> if (ui.canAmend) {
                AmendChipPresentation(
                    visible = true,
                    chipText = "改字",
                    chipAction = AmendChipAction.TRIGGER,
                    showConfirm = false,
                    showCancel = false,
                    isWarning = false,
                    contentDescription = "句中改字",
                )
            } else {
                AmendChipPresentation(visible = false)
            }
            AmendPhase.SLOT_FOCUS -> when {
                ui.editingRaw -> {
                    val hasDraft = ui.focusRawCode.isNotEmpty()
                    val confirmable = canConfirm(ui, hasCandidates)
                    AmendChipPresentation(
                        visible = true,
                        chipText = if (hasDraft) "✎ ${ui.focusRawCode}|" else "✎ |",
                        chipAction = when {
                            confirmable -> AmendChipAction.CONFIRM
                            hasDraft -> AmendChipAction.NONE
                            else -> AmendChipAction.TRIGGER
                        },
                        showConfirm = confirmable,
                        showCancel = true,
                        isWarning = ui.warning != null,
                        contentDescription = when {
                            confirmable -> "确认改码草稿"
                            hasDraft -> "继续输入编码"
                            else -> "原码编辑中"
                        },
                    )
                }
                ui.auxKeys.isNotEmpty() -> AmendChipPresentation(
                    visible = true,
                    chipText = "[+${ui.auxKeys}_]",
                    chipAction = AmendChipAction.CONFIRM,
                    showConfirm = true,
                    showCancel = true,
                    isWarning = ui.warning != null,
                    contentDescription = "确认辅码并钉住当前字",
                )
                else -> AmendChipPresentation(
                    visible = true,
                    chipText = if (ui.focusSurface.isNotEmpty()) "改·${ui.focusSurface}" else "改字",
                    chipAction = AmendChipAction.TRIGGER,
                    showConfirm = false,
                    showCancel = true,
                    isWarning = ui.warning != null,
                    contentDescription = "已聚焦当前字位，点按跳转下一词块",
                )
            }
        }
    }

    /**
     * 常规预编辑条单个码段的展示文本：
     * - 常规态仅显示码串（`wf`），保持高密度不拥挤；
     * - `SLOT_FOCUS` 显示 `字·码|`；`EDITING_RAW` 显示 `✎ 码|`（空草稿 `✎ |`）；`PINNED` 显示 `字·码`。
     */
    fun segmentLabel(segment: PreeditSegment): String = when (segment.focusKind) {
        PreeditFocusKind.EDITING_RAW ->
            if (segment.display.isEmpty()) "✎ |" else "✎ ${segment.display}|"
        PreeditFocusKind.SLOT_FOCUS ->
            if (segment.surface.isNotEmpty() && segment.surface != segment.display) {
                "${segment.surface}·${segment.display}|"
            } else {
                "${segment.display}|"
            }
        PreeditFocusKind.PINNED ->
            if (segment.surface.isNotEmpty() && segment.surface != segment.display) {
                "${segment.surface}·${segment.display}"
            } else {
                segment.display
            }
        PreeditFocusKind.NONE -> segment.display
    }

    /**
     * 句中改字编辑器大字瓦片条的展示文本：
     * - 非焦点瓦片优先显示中文 `surface`（回落 `display`）；
     * - `SLOT_FOCUS` 展开为放大镜药丸 `字·码|`；
     * - `EDITING_RAW` 展开为暖色改码药丸 `✎ 码|`（空草稿 `✎ |`）。
     */
    fun tileLabel(segment: PreeditSegment, ui: AmendUiState): String = when (segment.focusKind) {
        PreeditFocusKind.EDITING_RAW -> {
            val raw = segment.display.ifEmpty { ui.focusRawCode }
            if (raw.isEmpty()) "✎ |" else "✎ $raw|"
        }
        PreeditFocusKind.SLOT_FOCUS -> {
            val surf = segment.surface.ifEmpty { ui.focusSurface }
            val code = segment.display.ifEmpty { ui.focusRawCode + ui.auxKeys }
            if (surf.isNotEmpty() && surf != code) "$surf·$code|" else "$code|"
        }
        PreeditFocusKind.PINNED, PreeditFocusKind.NONE ->
            segment.surface.ifEmpty { segment.display }
    }

    /** 工具栏展开态中心摘要文案（含改字状态） */
    fun expandedSummary(preedit: String, ui: AmendUiState): String {
        if (preedit.isEmpty()) return ""
        val pres = present(ui, hasPreedit = true)
        return if (ui.isAmending && pres.chipText.isNotEmpty()) {
            "$preedit  ${pres.chipText}"
        } else {
            preedit
        }
    }

    /** 为颜色值覆写 Alpha 通道（0..255），零外部依赖 */
    fun withAlpha(color: Int, alpha: Int): Int =
        (color and 0x00FFFFFF) or (alpha.coerceIn(0, 255) shl 24)
}

/**
 * 交互式段式预编辑条（取代原静态 `preeditText`，严格保持 `KeyboardDimens.barPreeditDp` 恒定高度）：
 *
 * - 常规态：每段编码可直接轻点进入该字 `SlotFocus`；稳态低置信段（`suspectLevel >= 1`）下方绘
 *   `1.5dp` 虚线弱下划线；
 * - 改字态：按 [PreeditFocusKind] 渲染 `SlotFocus` 实线焦点框、`EditingRaw` 虚线原码编辑框与
 *   `Pinned` 已钉死柔和底块，并在尾部紧凑展示 [AmendUiState.warning]；
 * - 兼容长编码横向拖动滚动、自动跟随焦点段或末尾段，以及右手单手模式右对齐；
 * - 无结构化分段时（如反查 `` `hu ``、快捷符号 `/rq`、占位会话）平滑退回纯文本预编辑绘制。
 */
class PreeditStripView(context: Context) : View(context) {

    interface Listener {
        fun onSegmentTapped(spanIndex: Int)
    }

    var listener: Listener? = null

    var rightAligned: Boolean = false
        set(value) {
            if (field == value) return
            field = value
            recomputeLayout()
            invalidate()
        }

    private val density = resources.displayMetrics.density
    private val touchSlop = ViewConfiguration.get(context).scaledTouchSlop

    private val padH = 6f * density
    private val segGap = 4f * density
    private val segPadH = 3.5f * density
    private val pillRadius = 4f * density

    private val normalPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Palette.current.preedit
        textSize = fitTextSizePx(15f)
    }
    private val accentPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Palette.current.accentText
        textSize = normalPaint.textSize
        isFakeBoldText = true
    }
    private val pinnedPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Palette.current.accentText
        textSize = normalPaint.textSize
    }
    private val warningPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Palette.current.accentText
        textSize = (normalPaint.textSize * 0.85f).coerceAtLeast(9f * density)
    }

    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val solidStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1f * density
        color = Palette.current.accent
    }
    private val dashedStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1f * density
        color = AmendUiPresenter.withAlpha(Palette.current.accent, 190)
        pathEffect = DashPathEffect(floatArrayOf(3f * density, 2f * density), 0f)
    }
    private val suspectUnderlinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.5f * density
        color = AmendUiPresenter.withAlpha(Palette.current.accent, 165)
        pathEffect = DashPathEffect(floatArrayOf(2.5f * density, 2f * density), 0f)
    }

    private val pillRect = RectF()

    private var rawPreedit: String = ""
    private var segments: List<PreeditSegment> = emptyList()
    private var amendUi: AmendUiState = AmendUiState.NONE

    private data class LaidOutSegment(
        val segment: PreeditSegment,
        val label: String,
        val left: Float,
        val right: Float,
    )

    private val laidOut = mutableListOf<LaidOutSegment>()
    private var warningX = 0f
    private var contentWidth = 0f
    private var scrollXOffset = 0f

    private var downX = 0f
    private var lastX = 0f
    private var dragging = false
    private var pressedSegmentIdx = -1

    /** 按编码行高与实际字体 ascent+descent 自适应字号，防止 g/j/p/q/y 下伸在 16–19dp 行高内被裁切 */
    private fun fitTextSizePx(maxDp: Float): Float {
        val barDp = KeyboardDimens.barPreeditDp.takeIf { it > 0f } ?: 17f
        val probe = TextPaint(Paint.ANTI_ALIAS_FLAG).apply { textSize = maxDp * density }
        val fm = probe.fontMetrics
        val lineEm = ((fm.descent - fm.ascent) / probe.textSize).coerceAtLeast(1f)
        val fitDp = ((barDp - 2.5f) / lineEm).coerceIn(9f, maxDp)
        return fitDp * density
    }

    fun update(preedit: String, newSegments: List<PreeditSegment>, newAmendUi: AmendUiState) {
        if (rawPreedit == preedit && segments == newSegments && amendUi == newAmendUi) return
        rawPreedit = preedit
        segments = newSegments
        amendUi = newAmendUi
        pressedSegmentIdx = -1
        dragging = false
        recomputeLayout()
        autoScrollToFocusOrEnd()
        invalidate()
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        if (w != oldw || h != oldh) {
            recomputeLayout()
            autoScrollToFocusOrEnd()
        }
    }

    private fun recomputeLayout() {
        laidOut.clear()
        contentWidth = 0f
        warningX = 0f
        if (segments.isEmpty()) {
            scrollXOffset = 0f
            return
        }
        var x = padH
        for (seg in segments) {
            val label = AmendUiPresenter.segmentLabel(seg)
            val paint = paintForSegment(seg)
            val hasBox = seg.focusKind != PreeditFocusKind.NONE
            val textW = paint.measureText(label)
            val segW = if (hasBox) textW + segPadH * 2f else textW + 2f * density
            laidOut += LaidOutSegment(seg, label, x, x + segW)
            x += segW + segGap
        }
        val warning = amendUi.warning.orEmpty()
        if (warning.isNotEmpty()) {
            warningX = x + 2f * density
            x = warningX + warningPaint.measureText(warning) + padH
        } else {
            x = (x - segGap + padH).coerceAtLeast(0f)
        }
        contentWidth = x
        scrollXOffset = scrollXOffset.coerceIn(0f, maxScroll())
    }

    private fun autoScrollToFocusOrEnd() {
        val max = maxScroll()
        if (max <= 0f) {
            scrollXOffset = 0f
            return
        }
        val focused = laidOut.firstOrNull {
            it.segment.focusKind == PreeditFocusKind.SLOT_FOCUS ||
                it.segment.focusKind == PreeditFocusKind.EDITING_RAW
        }
        scrollXOffset = if (focused != null) {
            val center = (focused.left + focused.right) / 2f
            (center - width / 2f).coerceIn(0f, max)
        } else {
            max
        }
    }

    private fun maxScroll(): Float = (contentWidth - width.toFloat()).coerceAtLeast(0f)

    private fun contentOriginOffset(): Float {
        if (!rightAligned || contentWidth >= width.toFloat()) return -scrollXOffset
        return (width.toFloat() - contentWidth)
    }

    private fun paintForSegment(seg: PreeditSegment): TextPaint = when (seg.focusKind) {
        PreeditFocusKind.SLOT_FOCUS, PreeditFocusKind.EDITING_RAW -> accentPaint
        PreeditFocusKind.PINNED -> pinnedPaint
        PreeditFocusKind.NONE -> normalPaint
    }

    override fun onDraw(canvas: Canvas) {
        if (rawPreedit.isEmpty() && segments.isEmpty()) return
        val h = height.toFloat()
        if (h <= 0f || width <= 0) return

        val baseline = h / 2f - (normalPaint.ascent() + normalPaint.descent()) / 2f

        if (segments.isEmpty()) {
            val avail = (width - padH * 2f).coerceAtLeast(1f)
            val display = TextUtils.ellipsize(rawPreedit, normalPaint, avail, TextUtils.TruncateAt.START).toString()
            val x = if (rightAligned) {
                (width - padH - normalPaint.measureText(display)).coerceAtLeast(padH)
            } else {
                padH
            }
            canvas.drawText(display, x, baseline, normalPaint)
            return
        }

        val origin = contentOriginOffset()
        val vw = width.toFloat()
        val pillTop = (1f * density).coerceAtMost(h * 0.12f)
        val pillBottom = (h - 1f * density).coerceAtLeast(pillTop + 1f)
        val underlineY = (h - 1.5f * density).coerceAtLeast(baseline + 1f)

        laidOut.forEachIndexed { idx, item ->
            val left = item.left + origin
            val right = item.right + origin
            if (right < 0f || left > vw) return@forEachIndexed
            val seg = item.segment
            val paint = paintForSegment(seg)

            when (seg.focusKind) {
                PreeditFocusKind.SLOT_FOCUS -> {
                    pillRect.set(left, pillTop, right, pillBottom)
                    fillPaint.color = Palette.current.accentSoft
                    canvas.drawRoundRect(pillRect, pillRadius, pillRadius, fillPaint)
                    canvas.drawRoundRect(pillRect, pillRadius, pillRadius, solidStrokePaint)
                }
                PreeditFocusKind.EDITING_RAW -> {
                    pillRect.set(left, pillTop, right, pillBottom)
                    fillPaint.color = AmendUiPresenter.withAlpha(Palette.current.accentSoft, 190)
                    canvas.drawRoundRect(pillRect, pillRadius, pillRadius, fillPaint)
                    canvas.drawRoundRect(pillRect, pillRadius, pillRadius, dashedStrokePaint)
                }
                PreeditFocusKind.PINNED -> {
                    pillRect.set(left, pillTop, right, pillBottom)
                    fillPaint.color = AmendUiPresenter.withAlpha(Palette.current.accentSoft, 150)
                    canvas.drawRoundRect(pillRect, pillRadius, pillRadius, fillPaint)
                }
                PreeditFocusKind.NONE -> {
                    if (idx == pressedSegmentIdx) {
                        pillRect.set(left, pillTop, right, pillBottom)
                        fillPaint.color = Palette.current.accentSoft
                        canvas.drawRoundRect(pillRect, pillRadius, pillRadius, fillPaint)
                    }
                    if (seg.suspectLevel >= 1) {
                        canvas.drawLine(left + 1f * density, underlineY, right - 1f * density, underlineY, suspectUnderlinePaint)
                    }
                }
            }

            val textPad = if (seg.focusKind != PreeditFocusKind.NONE) segPadH else 1f * density
            canvas.drawText(item.label, left + textPad, baseline, paint)
        }

        val warning = amendUi.warning.orEmpty()
        if (warning.isNotEmpty()) {
            val wx = warningX + origin
            if (wx < vw) {
                val warnBaseline = h / 2f - (warningPaint.ascent() + warningPaint.descent()) / 2f
                canvas.drawText(warning, wx, warnBaseline, warningPaint)
            }
        }
    }

    private fun hitSegmentIndex(viewX: Float): Int {
        if (laidOut.isEmpty()) return -1
        val contentX = viewX - contentOriginOffset()
        val slop = 3f * density
        return laidOut.indexOfFirst { contentX >= it.left - slop && contentX <= it.right + slop }
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (laidOut.isEmpty()) return false
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                downX = event.x
                lastX = event.x
                dragging = false
                val idx = hitSegmentIndex(event.x)
                pressedSegmentIdx = if (idx >= 0 && laidOut[idx].segment.spanIndex != null) idx else -1
                if (pressedSegmentIdx >= 0) invalidate()
                parent?.requestDisallowInterceptTouchEvent(maxScroll() > 0f)
                return true
            }
            MotionEvent.ACTION_MOVE -> {
                if (!dragging && abs(event.x - downX) > touchSlop && maxScroll() > 0f) {
                    dragging = true
                    pressedSegmentIdx = -1
                }
                if (dragging) {
                    scrollXOffset = (scrollXOffset - (event.x - lastX)).coerceIn(0f, maxScroll())
                    lastX = event.x
                    invalidate()
                }
                return true
            }
            MotionEvent.ACTION_UP -> {
                val pressed = pressedSegmentIdx
                pressedSegmentIdx = -1
                if (!dragging && pressed >= 0) {
                    val upIdx = hitSegmentIndex(event.x)
                    if (upIdx == pressed) {
                        val spanIdx = laidOut[pressed].segment.spanIndex
                        if (spanIdx != null) {
                            KeyHaptics.tap(this, KeyHaptics.FeedbackKind.TICK)
                            listener?.onSegmentTapped(spanIdx)
                        }
                    }
                }
                dragging = false
                invalidate()
                return true
            }
            MotionEvent.ACTION_CANCEL -> {
                pressedSegmentIdx = -1
                dragging = false
                invalidate()
                return true
            }
        }
        return super.onTouchEvent(event)
    }
}
