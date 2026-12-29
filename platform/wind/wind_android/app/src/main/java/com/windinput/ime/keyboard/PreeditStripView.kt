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
 * 补码芯片 + 胶囊控件的纯状态投影（可在 JVM 上直接单测，无 Android View 依赖）。
 *
 * 严格遵循 `docs/SHELL_ANDROID.md` §2.3：
 * - `NORMAL`（`canAmend == true`）：轻量「补码」芯片；
 * - `SLOT_EMPTY`：`[+__]` + `×`；
 * - `CAPSULE_AUX1`：`[+${aux}_]` + `✓` + `×`；
 * - `CAPSULE_AUX2_HOLD`：`[+${aux1}·${aux2}?]` + `✓` + `×`（警示色）；
 * - `LOCKED_FOCUS`：有局部辅码显 `[+${aux}_]` + `✓` + `×`，否则显 `锁格` + `×`。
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

/** 智能补码预编辑段与胶囊展示纯逻辑（JVM 可单测） */
object AmendUiPresenter {

    fun present(ui: AmendUiState, hasPreedit: Boolean): AmendChipPresentation {
        if (!hasPreedit) return AmendChipPresentation(visible = false)
        return when (ui.phase) {
            AmendPhase.NORMAL -> if (ui.canAmend) {
                AmendChipPresentation(
                    visible = true,
                    chipText = "补码",
                    chipAction = AmendChipAction.TRIGGER,
                    showConfirm = false,
                    showCancel = false,
                    isWarning = false,
                    contentDescription = "智能补码",
                )
            } else {
                AmendChipPresentation(visible = false)
            }
            AmendPhase.SLOT_EMPTY -> AmendChipPresentation(
                visible = true,
                chipText = "[+__]",
                chipAction = AmendChipAction.TRIGGER,
                showConfirm = false,
                showCancel = true,
                isWarning = false,
                contentDescription = "隔空补码，点按切换下一疑点",
            )
            AmendPhase.CAPSULE_AUX1 -> AmendChipPresentation(
                visible = true,
                chipText = "[+${ui.auxKeys}_]",
                chipAction = AmendChipAction.CONFIRM,
                showConfirm = true,
                showCancel = true,
                isWarning = false,
                contentDescription = "确认 1 码补码并续打",
            )
            AmendPhase.CAPSULE_AUX2_HOLD -> {
                val aux1 = ui.auxKeys.take(1)
                val aux2 = ui.auxKeys.drop(1)
                val label = if (aux2.isNotEmpty()) "[+$aux1·$aux2?]" else "[+${ui.auxKeys}?]"
                AmendChipPresentation(
                    visible = true,
                    chipText = label,
                    chipAction = AmendChipAction.CONFIRM,
                    showConfirm = true,
                    showCancel = true,
                    isWarning = true,
                    contentDescription = "低置信跨位提示，点按保 1 码确认",
                )
            }
            AmendPhase.LOCKED_FOCUS -> if (ui.auxKeys.isNotEmpty()) {
                AmendChipPresentation(
                    visible = true,
                    chipText = "[+${ui.auxKeys}_]",
                    chipAction = AmendChipAction.CONFIRM,
                    showConfirm = true,
                    showCancel = true,
                    isWarning = false,
                    contentDescription = "确认当前锁格补码",
                )
            } else {
                AmendChipPresentation(
                    visible = true,
                    chipText = "锁格",
                    chipAction = AmendChipAction.TRIGGER,
                    showConfirm = false,
                    showCancel = true,
                    isWarning = false,
                    contentDescription = "已锁定当前字位",
                )
            }
        }
    }

    /**
     * 预编辑段的触屏展示文本：
     * - 常规态仅显示码串（`wf`），保持高密度不拥挤；
     * - 进入疑点/锁格/预览/已钉死态且 `#1` 对应字面可用时，拼成 `字·码`（如 `写·wf`），
     *   方便手机触屏一眼对应目标字位。
     */
    fun segmentLabel(segment: PreeditSegment): String =
        if (segment.focusKind != PreeditFocusKind.NONE &&
            segment.surface.isNotEmpty() &&
            segment.surface != segment.display
        ) {
            "${segment.surface}·${segment.display}"
        } else {
            segment.display
        }

    /** 工具栏展开态中心摘要文案（含补码胶囊状态） */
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
 * - 常规态：每段编码可直接轻点进入该字 `LockedFocus`；稳态低置信段（`suspectLevel >= 1`）下方绘
 *   `1.5dp` 虚线弱下划线；
 * - 补码态：按 [PreeditFocusKind] 渲染 `SoftSuspect` 虚线框、`LockedSolid` 实心锁格、
 *   `AmendPreview` 飞跃落点、`Pinned` 已钉死柔和角标，并在尾部紧凑展示 [AmendUiState.warning]；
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
            it.segment.focusKind == PreeditFocusKind.LOCKED_SOLID ||
                it.segment.focusKind == PreeditFocusKind.SOFT_SUSPECT ||
                it.segment.focusKind == PreeditFocusKind.AMEND_PREVIEW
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
        PreeditFocusKind.LOCKED_SOLID, PreeditFocusKind.AMEND_PREVIEW -> accentPaint
        PreeditFocusKind.SOFT_SUSPECT, PreeditFocusKind.PINNED -> pinnedPaint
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
                PreeditFocusKind.LOCKED_SOLID -> {
                    pillRect.set(left, pillTop, right, pillBottom)
                    fillPaint.color = Palette.current.accentSoft
                    canvas.drawRoundRect(pillRect, pillRadius, pillRadius, fillPaint)
                    canvas.drawRoundRect(pillRect, pillRadius, pillRadius, solidStrokePaint)
                }
                PreeditFocusKind.SOFT_SUSPECT -> {
                    pillRect.set(left, pillTop, right, pillBottom)
                    fillPaint.color = AmendUiPresenter.withAlpha(Palette.current.accentSoft, 140)
                    canvas.drawRoundRect(pillRect, pillRadius, pillRadius, fillPaint)
                    canvas.drawRoundRect(pillRect, pillRadius, pillRadius, dashedStrokePaint)
                }
                PreeditFocusKind.AMEND_PREVIEW -> {
                    pillRect.set(left, pillTop, right, pillBottom)
                    fillPaint.color = Palette.current.accentSoft
                    canvas.drawRoundRect(pillRect, pillRadius, pillRadius, fillPaint)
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
                            KeyHaptics.tap(this)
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
