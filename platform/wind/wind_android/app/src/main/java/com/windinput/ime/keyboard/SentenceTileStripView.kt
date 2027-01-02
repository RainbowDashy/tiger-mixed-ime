package com.windinput.ime.keyboard

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.DashPathEffect
import android.graphics.Paint
import android.graphics.RectF
import android.text.TextPaint
import android.text.TextUtils
import android.view.MotionEvent
import android.view.View
import android.view.ViewConfiguration
import com.windinput.ime.core.AmendUiState
import com.windinput.ime.core.PreeditFocusKind
import com.windinput.ime.core.PreeditSegment
import kotlin.math.abs
import kotlin.math.round

/**
 * 句中改字编辑器（`BarView.State.SENTENCE_EDITOR`）的高度分配与单手对齐纯策略（JVM 可单测）。
 */
object SentenceEditorLayout {

    /**
     * 单手模式下的排布策略：
     * - [OneHandStrip.RIGHT]：上行大字瓦片右对齐（句尾紧贴右拇指）、下行候选右对齐、操作钮与「改字」芯片均放右侧；
     * - [OneHandStrip.LEFT]：左镜像，瓦片与候选左对齐、操作钮与「改字」芯片放左侧（紧贴左拇指）；
     * - [OneHandStrip.OFF]：常规双手 LTR，瓦片与候选左对齐、操作钮放右侧。
     */
    data class AlignmentPlan(
        val tilesRightAligned: Boolean,
        val candidatesRightAligned: Boolean,
        val controlsOnLeft: Boolean,
        val normalChipOnRight: Boolean,
    )

    /**
     * 在恒定条高 [totalDp] 内分配上行字位瓦片行（~48%）与下行单行候选行（~52%），
     * 保证 `topDp + bottomDp == totalDp` 且绝不引起 IME 窗口高度跳动：
     * - `69dp` (smart) -> `33dp + 36dp`
     * - `54dp` (smart + inline) -> `26dp + 28dp`
     * - `57dp` (horizontal) -> `28dp + 29dp`
     * - `42dp` (horizontal + inline) -> `20dp + 22dp`
     */
    fun rowHeightsDp(totalDp: Float): Pair<Float, Float> {
        if (totalDp <= 2f) return (totalDp / 2f) to (totalDp / 2f)
        val top = round(totalDp * 0.485f).coerceIn(1f, totalDp - 1f)
        val bottom = totalDp - top
        return top to bottom
    }

    /** 单行 `42dp` 方案 A 顶栏排布策略（不拆 `20+22` 双行）：`expand` 在远拇指侧，瓦片与 `✓`/`×` 贴近拇指侧 */
    data class CompactTileBarPlan(
        val totalHeightDp: Float,
        val tilesRightAligned: Boolean,
        val controlsOnRight: Boolean,
        val expandOnLeft: Boolean,
    )

    fun compactTileBarPlan(oneHandMode: String): CompactTileBarPlan = when (oneHandMode) {
        OneHandStrip.RIGHT -> CompactTileBarPlan(
            totalHeightDp = VerticalCandidateLayout.COMPACT_BAR_TOTAL_DP,
            tilesRightAligned = true,
            controlsOnRight = true,
            expandOnLeft = true,
        )
        OneHandStrip.LEFT -> CompactTileBarPlan(
            totalHeightDp = VerticalCandidateLayout.COMPACT_BAR_TOTAL_DP,
            tilesRightAligned = false,
            controlsOnRight = false,
            expandOnLeft = false,
        )
        else -> CompactTileBarPlan(
            totalHeightDp = VerticalCandidateLayout.COMPACT_BAR_TOTAL_DP,
            tilesRightAligned = false,
            controlsOnRight = true,
            expandOnLeft = false,
        )
    }

    fun alignmentFor(oneHandMode: String): AlignmentPlan = when (oneHandMode) {
        OneHandStrip.RIGHT -> AlignmentPlan(
            tilesRightAligned = true,
            candidatesRightAligned = true,
            controlsOnLeft = false,
            normalChipOnRight = true,
        )
        OneHandStrip.LEFT -> AlignmentPlan(
            tilesRightAligned = false,
            candidatesRightAligned = false,
            controlsOnLeft = true,
            normalChipOnRight = false,
        )
        else -> AlignmentPlan(
            tilesRightAligned = false,
            candidatesRightAligned = false,
            controlsOnLeft = false,
            normalChipOnRight = true,
        )
    }
}

/**
 * 句中改字停靠条（`dockedEditorStrip`）生命周期状态机（纯 JVM，无 Android 依赖）。
 *
 * - 进入 `SLOT_FOCUS` 时编辑器展开；
 * - 在 `SLOT_FOCUS` 中点选替换字 / 点击 `✓` / 补满 2 码自动钉死回到 `NORMAL` 且仍有预编辑时，
 *   保留顶部大字瓦片停靠（`dockedEditorStrip = true`），底部显示最新整句候选，支持 1 点连改下一字或直接点 `#1` 上屏；
 * - 一旦用户在 `NORMAL` 态键入新字母、点选常规候选、退格、点击 `×`、按 `Esc` 或预编辑清空，立即自动收起停靠条。
 */
class SentenceEditorController {

    var dockedEditorStrip: Boolean = false
        private set

    private var wasAmending: Boolean = false
    private var prevPinnedCount: Int = 0
    private var armDockOnReturnToNormal: Boolean = false
    private var suppressDockOnce: Boolean = false

    /** 点选候选（在 `SlotFocus` 中钉字则武装停靠；在 `Normal` 中选词则自动收起停靠） */
    fun onCandidateTapped(currentlyAmending: Boolean) {
        if (currentlyAmending) {
            armDockOnReturnToNormal = true
            suppressDockOnce = false
        } else {
            dockedEditorStrip = false
            armDockOnReturnToNormal = false
        }
    }

    /** 点击 `✓` 确认辅码/草稿 */
    fun onAmendConfirmAction(currentlyAmending: Boolean) {
        if (currentlyAmending) {
            armDockOnReturnToNormal = true
            suppressDockOnce = false
        }
    }

    /** 点击 `×` 或按 `Esc` 取消改字 / 收起停靠条 */
    fun onAmendCancelAction() {
        dockedEditorStrip = false
        armDockOnReturnToNormal = false
        suppressDockOnce = true
    }

    /** 常规态（非 `SlotFocus`）键入新字符或退格：立即自动收起停靠条，零模式误触 */
    fun onNormalInputOrBackspace(currentlyAmending: Boolean) {
        if (!currentlyAmending) {
            dockedEditorStrip = false
            armDockOnReturnToNormal = false
        }
    }

    /** 上屏、清组合或切焦点时彻底复位 */
    fun reset() {
        dockedEditorStrip = false
        wasAmending = false
        prevPinnedCount = 0
        armDockOnReturnToNormal = false
        suppressDockOnce = false
    }

    /**
     * 消费一帧候选状态，返回当前是否应停留在 `BarView.State.SENTENCE_EDITOR`。
     */
    fun onCandidateFrame(hasPreedit: Boolean, amendUi: AmendUiState): Boolean {
        if (!hasPreedit) {
            reset()
            return false
        }
        val nowAmending = amendUi.isAmending
        if (nowAmending) {
            suppressDockOnce = false
            armDockOnReturnToNormal = false
        } else if (wasAmending) {
            val pinnedOrHotRelay =
                amendUi.pinnedCount > prevPinnedCount || amendUi.resumeNextSurface != null
            dockedEditorStrip = !suppressDockOnce && (armDockOnReturnToNormal || pinnedOrHotRelay)
            armDockOnReturnToNormal = false
            suppressDockOnce = false
        }
        wasAmending = nowAmending
        prevPinnedCount = amendUi.pinnedCount
        return nowAmending || dockedEditorStrip
    }
}

/**
 * 句中改字编辑器顶行：可横向滚动的大汉字瓦片条（单字瓦片宽 `>= 28dp`）。
 *
 * - 普通段显示中文 `surface`（空则退回 `display`），`PINNED` 段带柔和底色 + 细强调底条与角点；
 * - 活跃 `SLOT_FOCUS` 段放大为高亮药丸：**`字·码|`**（实心强调底 + 强调描边 + 反白粗体）；
 * - 活跃 `EDITING_RAW` 段放大为暖色改码药丸：**`✎ 码|`**（空草稿显 **`✎ |`**）；
 * - 任意瓦片一点即跳（`onSegmentTapped(spanIndex)`），自动滚入视野，右手单手模式整体右对齐贴近右拇指。
 */
class SentenceTileStripView(context: Context) : View(context) {

    interface Listener {
        fun onSegmentTapped(spanIndex: Int)
    }

    var listener: Listener? = null

    var rightAligned: Boolean = false
        set(value) {
            if (field == value) return
            field = value
            recomputeLayout()
            autoScrollToFocusOrTail()
            invalidate()
        }

    /** 单行 `42dp` 模式：瓦片底部绘细编码线（约 `8–9dp`），上方大汉字主区约 `26–28dp` */
    var compactCodeLine: Boolean = false
        set(value) {
            if (field == value) return
            field = value
            updateTextSizesForHeight(height)
            recomputeLayout()
            autoScrollToFocusOrTail()
            invalidate()
        }

    private val density = resources.displayMetrics.density
    private val touchSlop = ViewConfiguration.get(context).scaledTouchSlop

    private val edgePadH = 6f * density
    private val tileGap = 4f * density
    private val minTileWidthPx = 28f * density
    private val tilePadH = 6f * density
    private val magnifierPadH = 8f * density
    private val tileRadius = 6f * density

    private val isDarkPalette: Boolean
        get() {
            val bg = Palette.current.barBackground
            val lum = (Color.red(bg) * 299 + Color.green(bg) * 587 + Color.blue(bg) * 114) / 1000
            return lum < 128
        }

    private val editFillColor: Int
        get() = if (isDarkPalette) 0x3DF59E0B else 0x33D97706

    private val editStrokeColor: Int
        get() = if (isDarkPalette) 0xFFF59E0B.toInt() else 0xFFD97706.toInt()

    private val editTextColor: Int
        get() = if (isDarkPalette) 0xFFFCD34D.toInt() else 0xFFB45309.toInt()

    private val normalTextPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Palette.current.text
        textSize = 15f * density
    }
    private val pinnedTextPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Palette.current.accentText
        textSize = 15f * density
        isFakeBoldText = true
    }
    private val focusTextPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Palette.current.onAccent
        textSize = 14.5f * density
        isFakeBoldText = true
    }
    private val editTextPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        color = editTextColor
        textSize = 14.5f * density
        isFakeBoldText = true
    }
    private val codeLinePaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Palette.current.hint
        textSize = 8f * density
    }
    private val pinnedCodeLinePaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Palette.current.accentText
        textSize = 8f * density
    }

    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
    }
    private val suspectUnderlinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.5f * density
        color = AmendUiPresenter.withAlpha(Palette.current.accent, 175)
        pathEffect = DashPathEffect(floatArrayOf(2.5f * density, 2f * density), 0f)
    }

    private val tileRect = RectF()

    private var rawPreedit: String = ""
    private var segments: List<PreeditSegment> = emptyList()
    private var amendUi: AmendUiState = AmendUiState.NONE

    private data class LaidOutTile(
        val segment: PreeditSegment,
        val label: String,
        val codeLabel: String,
        val left: Float,
        val right: Float,
        val textWidth: Float,
        val codeWidth: Float,
    )

    private val laidOut = mutableListOf<LaidOutTile>()
    private var contentWidth = 0f
    private var scrollXOffset = 0f

    private var downX = 0f
    private var lastX = 0f
    private var dragging = false
    private var pressedTileIdx = -1

    fun applyTheme() {
        val p = Palette.current
        normalTextPaint.color = p.text
        pinnedTextPaint.color = p.accentText
        focusTextPaint.color = p.onAccent
        editTextPaint.color = editTextColor
        codeLinePaint.color = p.hint
        pinnedCodeLinePaint.color = p.accentText
        suspectUnderlinePaint.color = AmendUiPresenter.withAlpha(p.accent, 175)
        invalidate()
    }

    private fun updateTextSizesForHeight(h: Int) {
        val effH = if (h > 0) h.toFloat() else (if (compactCodeLine) 42f else 30f) * density
        if (compactCodeLine) {
            val codeZoneH = (9f * density).coerceAtMost(effH * 0.28f)
            val mainZoneH = (effH - codeZoneH).coerceAtLeast(16f * density)
            val normalPx = (mainZoneH * 0.62f).coerceIn(13f * density, 18f * density)
            val focusPx = (effH * 0.42f).coerceIn(12f * density, 16f * density)
            val codePx = (codeZoneH * 0.86f).coerceIn(7f * density, 8.8f * density)
            normalTextPaint.textSize = normalPx
            pinnedTextPaint.textSize = normalPx
            focusTextPaint.textSize = focusPx
            editTextPaint.textSize = focusPx
            codeLinePaint.textSize = codePx
            pinnedCodeLinePaint.textSize = codePx
        } else {
            val normalPx = (effH * 0.56f).coerceIn(11f * density, 16.5f * density)
            val focusPx = (effH * 0.52f).coerceIn(10.5f * density, 15.5f * density)
            normalTextPaint.textSize = normalPx
            pinnedTextPaint.textSize = normalPx
            focusTextPaint.textSize = focusPx
            editTextPaint.textSize = focusPx
        }
        editTextPaint.color = editTextColor
    }

    fun update(preedit: String, newSegments: List<PreeditSegment>, newAmendUi: AmendUiState) {
        if (rawPreedit == preedit && segments == newSegments && amendUi == newAmendUi) return
        rawPreedit = preedit
        segments = newSegments
        amendUi = newAmendUi
        pressedTileIdx = -1
        dragging = false
        updateTextSizesForHeight(height)
        recomputeLayout()
        autoScrollToFocusOrTail()
        invalidate()
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        if (w != oldw || h != oldh) {
            updateTextSizesForHeight(h)
            recomputeLayout()
            autoScrollToFocusOrTail()
        }
    }

    private fun paintFor(seg: PreeditSegment): TextPaint = when (seg.focusKind) {
        PreeditFocusKind.SLOT_FOCUS -> focusTextPaint
        PreeditFocusKind.EDITING_RAW -> editTextPaint
        PreeditFocusKind.PINNED -> pinnedTextPaint
        PreeditFocusKind.NONE -> normalTextPaint
    }

    private fun recomputeLayout() {
        laidOut.clear()
        contentWidth = 0f
        if (segments.isEmpty()) {
            scrollXOffset = 0f
            return
        }
        var x = edgePadH
        for (seg in segments) {
            val label = AmendUiPresenter.tileLabel(seg, amendUi)
            val paint = paintFor(seg)
            val textW = paint.measureText(label)
            val isMagnifier =
                seg.focusKind == PreeditFocusKind.SLOT_FOCUS ||
                    seg.focusKind == PreeditFocusKind.EDITING_RAW
            val codeLabel = if (compactCodeLine && !isMagnifier && seg.display.isNotEmpty() && seg.display != label) {
                seg.display
            } else {
                ""
            }
            val codePaint = if (seg.focusKind == PreeditFocusKind.PINNED) pinnedCodeLinePaint else codeLinePaint
            val codeW = if (codeLabel.isNotEmpty()) codePaint.measureText(codeLabel) else 0f
            val pad = if (isMagnifier) magnifierPadH else tilePadH
            val minW = if (isMagnifier) minTileWidthPx * 1.45f else minTileWidthPx
            val tileW = (maxOf(textW, codeW) + pad * 2f).coerceAtLeast(minW)
            laidOut += LaidOutTile(seg, label, codeLabel, x, x + tileW, textW, codeW)
            x += tileW + tileGap
        }
        contentWidth = (x - tileGap + edgePadH).coerceAtLeast(0f)
        scrollXOffset = scrollXOffset.coerceIn(0f, maxScroll())
    }

    private fun autoScrollToFocusOrTail() {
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
        return width.toFloat() - contentWidth
    }

    override fun onDraw(canvas: Canvas) {
        if (rawPreedit.isEmpty() && segments.isEmpty()) return
        val h = height.toFloat()
        val vw = width.toFloat()
        if (h <= 0f || vw <= 0f) return

        if (segments.isEmpty()) {
            val avail = (vw - edgePadH * 2f).coerceAtLeast(1f)
            val display = TextUtils.ellipsize(rawPreedit, normalTextPaint, avail, TextUtils.TruncateAt.START).toString()
            val x = if (rightAligned) {
                (vw - edgePadH - normalTextPaint.measureText(display)).coerceAtLeast(edgePadH)
            } else {
                edgePadH
            }
            val baseline = h / 2f - (normalTextPaint.ascent() + normalTextPaint.descent()) / 2f
            canvas.drawText(display, x, baseline, normalTextPaint)
            return
        }

        val origin = contentOriginOffset()
        val padV = (2f * density).coerceAtMost(h * 0.10f)
        val top = padV
        val bottom = (h - padV).coerceAtLeast(top + 2f)
        val radius = tileRadius.coerceAtMost((bottom - top) / 2f)

        laidOut.forEachIndexed { idx, item ->
            val left = item.left + origin
            val right = item.right + origin
            if (right < 0f || left > vw) return@forEachIndexed
            val seg = item.segment
            val paint = paintFor(seg)
            val tileH = bottom - top
            val tileW = right - left
            val hasCodeLine = compactCodeLine && item.codeLabel.isNotEmpty()
            val codeZoneH = if (hasCodeLine) (9f * density).coerceAtMost(tileH * 0.28f) else 0f
            val mainBottom = bottom - codeZoneH
            tileRect.set(left, top, right, bottom)

            when (seg.focusKind) {
                PreeditFocusKind.SLOT_FOCUS -> {
                    fillPaint.color = Palette.current.accent
                    canvas.drawRoundRect(tileRect, radius, radius, fillPaint)
                    strokePaint.strokeWidth = 1.5f * density
                    strokePaint.color = Palette.current.accentText
                    canvas.drawRoundRect(tileRect, radius, radius, strokePaint)
                }
                PreeditFocusKind.EDITING_RAW -> {
                    fillPaint.color = editFillColor
                    canvas.drawRoundRect(tileRect, radius, radius, fillPaint)
                    strokePaint.strokeWidth = 1.5f * density
                    strokePaint.color = editStrokeColor
                    canvas.drawRoundRect(tileRect, radius, radius, strokePaint)
                }
                PreeditFocusKind.PINNED -> {
                    fillPaint.color = Palette.current.accentSoft
                    canvas.drawRoundRect(tileRect, radius, radius, fillPaint)
                    // Subtle accent check underline sits above bottom code line in compact mode.
                    val barW = ((right - left) * 0.42f).coerceAtLeast(6f * density)
                    val barCx = (left + right) / 2f
                    fillPaint.color = Palette.current.accent
                    canvas.drawRoundRect(
                        barCx - barW / 2f,
                        mainBottom - 2.2f * density,
                        barCx + barW / 2f,
                        mainBottom - 0.6f * density,
                        density,
                        density,
                        fillPaint,
                    )
                    val dotR = (1.6f * density).coerceAtMost((bottom - top) * 0.08f)
                    canvas.drawCircle(right - 3.5f * density, top + 3.5f * density, dotR, fillPaint)
                }
                PreeditFocusKind.NONE -> {
                    fillPaint.color = if (idx == pressedTileIdx) {
                        Palette.current.accentSoft
                    } else {
                        AmendUiPresenter.withAlpha(Palette.current.key, 195)
                    }
                    canvas.drawRoundRect(tileRect, radius, radius, fillPaint)
                    strokePaint.strokeWidth = 0.75f * density
                    strokePaint.color = AmendUiPresenter.withAlpha(Palette.current.border, 180)
                    canvas.drawRoundRect(tileRect, radius, radius, strokePaint)
                    if (seg.suspectLevel >= 1) {
                        val underlineY = if (hasCodeLine) mainBottom - 0.8f * density else bottom - 1.5f * density
                        canvas.drawLine(
                            left + 3f * density,
                            underlineY,
                            right - 3f * density,
                            underlineY,
                            suspectUnderlinePaint,
                        )
                    }
                }
            }

            if (hasCodeLine) {
                val mainBaseline = (top + mainBottom) / 2f - (paint.ascent() + paint.descent()) / 2f
                val mainX = left + (tileW - item.textWidth) / 2f
                canvas.drawText(item.label, mainX, mainBaseline, paint)

                val cp = if (seg.focusKind == PreeditFocusKind.PINNED) pinnedCodeLinePaint else codeLinePaint
                val codeBaseline = (mainBottom + bottom) / 2f - (cp.ascent() + cp.descent()) / 2f - 0.5f * density
                val codeX = left + (tileW - item.codeWidth) / 2f
                canvas.drawText(item.codeLabel, codeX, codeBaseline, cp)
            } else {
                val baseline = (top + bottom) / 2f - (paint.ascent() + paint.descent()) / 2f
                val textX = left + (tileW - item.textWidth) / 2f
                canvas.drawText(item.label, textX, baseline, paint)
            }
        }
    }

    private fun hitTileIndex(viewX: Float): Int {
        if (laidOut.isEmpty()) return -1
        val contentX = viewX - contentOriginOffset()
        val slop = 2f * density
        return laidOut.indexOfFirst { contentX >= it.left - slop && contentX <= it.right + slop }
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (laidOut.isEmpty()) return false
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                downX = event.x
                lastX = event.x
                dragging = false
                val idx = hitTileIndex(event.x)
                pressedTileIdx = if (idx >= 0 && laidOut[idx].segment.spanIndex != null) idx else -1
                if (pressedTileIdx >= 0) invalidate()
                parent?.requestDisallowInterceptTouchEvent(maxScroll() > 0f)
                return true
            }
            MotionEvent.ACTION_MOVE -> {
                if (!dragging && abs(event.x - downX) > touchSlop && maxScroll() > 0f) {
                    dragging = true
                    pressedTileIdx = -1
                }
                if (dragging) {
                    scrollXOffset = (scrollXOffset - (event.x - lastX)).coerceIn(0f, maxScroll())
                    lastX = event.x
                    invalidate()
                }
                return true
            }
            MotionEvent.ACTION_UP -> {
                val pressed = pressedTileIdx
                pressedTileIdx = -1
                if (!dragging && pressed >= 0) {
                    val upIdx = hitTileIndex(event.x)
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
                pressedTileIdx = -1
                dragging = false
                invalidate()
                return true
            }
        }
        return super.onTouchEvent(event)
    }
}
