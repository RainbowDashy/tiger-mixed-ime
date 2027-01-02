package com.windinput.ime.keyboard

import android.content.Context
import android.graphics.Canvas
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.Shader
import android.os.Bundle
import android.text.TextPaint
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.VelocityTracker
import android.view.View
import android.view.ViewConfiguration
import android.widget.Button
import android.widget.OverScroller
import androidx.core.view.ViewCompat
import androidx.core.view.accessibility.AccessibilityNodeInfoCompat
import androidx.customview.widget.ExploreByTouchHelper
import com.windinput.ime.core.TextSegment
import com.windinput.ime.keyboard.VerticalCandidateLayout.RunKind
import com.windinput.ime.keyboard.VerticalCandidateLayout.VerticalRun
import kotlin.math.abs
import kotlin.math.max

/**
 * 侧边竖排候选箱（纯轻量原生 `View` + `Canvas`，直接复用 `Palette.current`）。
 *
 * - 右手单手（侧栏在左）：`#1` 贴最右靠键盘/右拇指，`#2..#N` 向左延展；
 * - 左手单手（侧栏在右）：镜像左贴靠键盘/左拇指；
 * - 靠键盘内侧留 `6dp`（窄栏 `< 72dp` 为 `4dp`）防误触缓冲区，忽略落入其中的 `ACTION_DOWN`；
 * - 支持双轴轴锁滚动（横向翻看更多候选并懒加载续取；纵向仅在按下所在列溢出时单列纵滚 + 底部柔和渐隐）；
 * - 完整复用 [CandidateBarView.Listener]（短按与长按 `Pin/Hide`），并支持防 Stage-2 跳变暂存与 M2 锁帧/高亮联动。
 */
class VerticalCandidateRailView(context: Context) : View(context) {

    var listener: CandidateBarView.Listener? = null
    var onNeedMore: (() -> Unit)? = null

    var rightAnchored: Boolean = true
        set(value) {
            if (field == value) return
            field = value
            scrollXOffset = 0f
            hScroller.forceFinished(true)
            invalidate()
            a11y.invalidateRoot()
        }

    var highlightFirst: Boolean = true
        set(value) {
            if (field == value) return
            field = value
            invalidate()
        }

    var showDividers: Boolean = true
        set(value) {
            if (field == value) return
            field = value
            invalidate()
        }

    var textSizeSp: Float = 17f
        set(value) {
            val clamped = value.coerceIn(13f, 22f)
            if (field == clamped) return
            field = clamped
            relayoutAll(preserveScroll = true)
        }

    private val density = resources.displayMetrics.density
    private val touchSlop = ViewConfiguration.get(context).scaledTouchSlop
    private val minFlingVelocity = ViewConfiguration.get(context).scaledMinimumFlingVelocity
    private val maxFlingVelocity = ViewConfiguration.get(context).scaledMaximumFlingVelocity

    private val topPadPx = 6f * density
    private val bottomPadPx = 8f * density
    private val runGapPx = 1.5f * density
    private val pillInsetH = 1.5f * density
    private val pillInsetV = 2f * density
    private val pillRadius = 8f * density
    private val diffBarWidthPx = 1.5f * density
    private val fadeHeightPx = 18f * density
    private val badgeTopPadPx = 2f * density

    private val bgPaint = Paint()
    private val pillPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.5f * density
    }
    private val dividerPaint = Paint().apply {
        strokeWidth = max(1f, 0.75f * density)
    }
    private val diffBarPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = diffBarWidthPx
        strokeCap = Paint.Cap.ROUND
    }
    private val fadePaint = Paint()

    private val normalPaint = TextPaint(Paint.ANTI_ALIAS_FLAG)
    private val firstPaint = TextPaint(Paint.ANTI_ALIAS_FLAG)
    private val hintPaint = TextPaint(Paint.ANTI_ALIAS_FLAG)
    private val diffPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply { isFakeBoldText = true }
    private val tcyPaint = TextPaint(Paint.ANTI_ALIAS_FLAG)
    private val tcyDiffPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply { isFakeBoldText = true }
    private val badgeTextPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        isFakeBoldText = true
    }

    private var bgColor = 0
    private var pillColor = 0
    private var pressedColor = 0
    private var extFillColor = 0
    private var extStrokeColor = 0
    private var badgeFillColor = 0
    private var diffBarColor = 0

    private val pillRect = RectF()
    private val badgeRect = RectF()
    private var bottomFadeShader: LinearGradient? = null
    private var keyFadeShader: LinearGradient? = null
    private var fadeShaderHeight = 0

    private var candidates: List<String> = emptyList()
    private var comments: List<String> = emptyList()
    private var segments: List<List<TextSegment>> = emptyList()

    private data class LaidOutRun(
        val run: VerticalRun,
        val advancePx: Float,
        val useVerticalGlyph: Boolean,
        val textWidthPx: Float,
    )

    private data class LaidOutColumn(
        val runs: List<LaidOutRun>,
        val contentHeightPx: Float,
        var scrollY: Float = 0f,
    )

    private val columns = ArrayList<LaidOutColumn>()
    private var guardPx = 6f * density
    private var colWidthPx = VerticalCandidateLayout.DEFAULT_COL_WIDTH_DP * density
    private var activeGlyphPx = 17f * density

    private var scrollXOffset = 0f
    private var externalHighlightIndex = -1

    private val hScroller = OverScroller(context)
    private val vScroller = OverScroller(context)
    private var activeFlingVertCol = -1
    private var velocityTracker: VelocityTracker? = null

    private enum class AxisLock { NONE, HORIZONTAL, VERTICAL }

    private var axisLock = AxisLock.NONE
    private var activeVertCol = -1
    private var pointerDown = false
    private var touchIgnored = false
    private var dragCancelledTap = false
    private var longPressFired = false
    private var pressedIndex = -1
    private var pressedText: String? = null
    private var downX = 0f
    private var downY = 0f
    private var lastX = 0f
    private var lastY = 0f

    private var frameLocked = false
    private var loadingMore = false

    private data class PendingFrame(
        val items: List<String>,
        val comments: List<String>,
        val segments: List<List<TextSegment>>,
        val preserveScroll: Boolean,
        val highlightFirst: Boolean,
    )

    private var pendingFrame: PendingFrame? = null

    private val longPress = Runnable {
        val index = pressedIndex
        val text = pressedText
        if (index >= 0 && axisLock == AxisLock.NONE && !dragCancelledTap) {
            longPressFired = true
            pressedIndex = -1
            pressedText = null
            if (KeyHaptics.enabled) performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
            invalidate()
            if (text != null) {
                listener?.onCandidateLongPressed(index, text)
            } else {
                listener?.onCandidateLongPressed(index)
            }
        }
    }

    private val a11y = object : ExploreByTouchHelper(this) {
        override fun getVirtualViewAt(x: Float, y: Float): Int =
            hitColumn(x)?.takeIf { it >= 0 } ?: INVALID_ID

        override fun getVisibleVirtualViews(ids: MutableList<Int>) {
            if (width <= 0 || height <= 0) return
            val vw = width.toFloat()
            for (i in candidates.indices) {
                val (left, right) = VerticalCandidateLayout.columnScreenSpan(
                    i, colWidthPx, scrollXOffset, vw, guardPx, rightAnchored,
                )
                if (right > 0f && left < vw) ids += i
            }
        }

        override fun onPopulateNodeForVirtualView(id: Int, node: AccessibilityNodeInfoCompat) {
            val text = candidates.getOrNull(id)
            if (text == null || width <= 0 || height <= 0) {
                node.contentDescription = ""
                node.setBoundsInParent(Rect(0, 0, 1, 1))
                return
            }
            val comment = comments.getOrNull(id).orEmpty()
            node.className = Button::class.java.name
            node.text = text
            node.contentDescription = if (comment.isEmpty()) text else "$text，编码 $comment"
            val (sLeft, sRight) = VerticalCandidateLayout.columnScreenSpan(
                id, colWidthPx, scrollXOffset, width.toFloat(), guardPx, rightAnchored,
            )
            val left = sLeft.coerceAtLeast(0f).toInt()
            val right = sRight.coerceAtMost(width.toFloat()).toInt()
            node.setBoundsInParent(Rect(left, 0, max(left + 1, right), max(1, height)))
            node.addAction(AccessibilityNodeInfoCompat.ACTION_CLICK)
            node.addAction(AccessibilityNodeInfoCompat.ACTION_LONG_CLICK)
        }

        override fun onPerformActionForVirtualView(id: Int, action: Int, arguments: Bundle?): Boolean {
            if (id !in candidates.indices) return false
            return when (action) {
                AccessibilityNodeInfoCompat.ACTION_CLICK -> {
                    listener?.onCandidateSelected(id, candidates[id])
                    true
                }
                AccessibilityNodeInfoCompat.ACTION_LONG_CLICK -> {
                    listener?.onCandidateLongPressed(id, candidates[id])
                    true
                }
                else -> false
            }
        }
    }

    init {
        applyTheme()
        ViewCompat.setAccessibilityDelegate(this, a11y)
    }

    fun applyTheme() {
        val p = Palette.current
        bgColor = p.barBackground
        pillColor = p.key
        pressedColor = p.accentSoft
        extFillColor = p.accentSoft
        extStrokeColor = p.accent
        badgeFillColor = p.accent
        diffBarColor = p.accentText

        bgPaint.color = bgColor
        dividerPaint.color = p.separator
        diffBarPaint.color = diffBarColor
        normalPaint.color = p.candidateText
        firstPaint.color = p.candidateSelected
        hintPaint.color = CandidateText.hintColor(p)
        diffPaint.color = CandidateText.diffColor(p)
        tcyPaint.color = p.candidateText
        tcyDiffPaint.color = CandidateText.diffColor(p)
        badgeTextPaint.color = p.onAccent
        bottomFadeShader = null
        keyFadeShader = null
        fadeShaderHeight = 0
        invalidate()
    }

    /** 供 M2 空格刻度联动期间锁帧，解锁后自动 flush 暂存的 Stage-2 新帧 */
    fun setFrameLocked(locked: Boolean) {
        if (frameLocked == locked) return
        frameLocked = locked
        if (!locked && !pointerDown) {
            flushPendingFrame()
        }
    }

    /** 设置外部高亮列（如 M2 空格刻度滑选），传 `-1` 清除；自动平滑滚入可见区 */
    fun setExternalHighlight(index: Int) {
        val clamped = if (index in candidates.indices) index else -1
        if (externalHighlightIndex == clamped) return
        externalHighlightIndex = clamped
        if (clamped >= 0 && width > 0) {
            val target = VerticalCandidateLayout.scrollOffsetToRevealColumn(
                targetIndex = clamped,
                currentScroll = scrollXOffset,
                columnCount = candidates.size,
                colWidthPx = colWidthPx,
                usableWidthPx = usableWidthPx(),
            )
            val dx = (target - scrollXOffset).toInt()
            if (dx != 0) {
                hScroller.forceFinished(true)
                hScroller.startScroll(scrollXOffset.toInt(), 0, dx, 0, 140)
                postInvalidateOnAnimation()
            }
        }
        invalidate()
    }

    fun setCandidates(
        items: List<String>,
        itemComments: List<String> = emptyList(),
        itemSegments: List<List<TextSegment>> = emptyList(),
        highlightFirst: Boolean = this.highlightFirst,
    ) {
        if ((frameLocked || (pointerDown && pressedIndex >= 0)) && items.isNotEmpty()) {
            pendingFrame = PendingFrame(items, itemComments, itemSegments, preserveScroll = false, highlightFirst = highlightFirst)
            return
        }
        pendingFrame = null
        applyCandidateSet(items, itemComments, itemSegments, preserveScroll = false, highlightFirst = highlightFirst)
    }

    fun replaceCandidates(
        items: List<String>,
        itemComments: List<String>,
        itemSegments: List<List<TextSegment>> = emptyList(),
        highlightFirst: Boolean = this.highlightFirst,
    ) {
        if ((frameLocked || (pointerDown && pressedIndex >= 0)) && items.isNotEmpty()) {
            pendingFrame = PendingFrame(items, itemComments, itemSegments, preserveScroll = true, highlightFirst = highlightFirst)
            return
        }
        pendingFrame = null
        applyCandidateSet(items, itemComments, itemSegments, preserveScroll = true, highlightFirst = highlightFirst)
    }

    fun appendCandidates(
        more: List<String>,
        moreComments: List<String> = emptyList(),
        moreSegments: List<List<TextSegment>> = emptyList(),
    ) {
        loadingMore = false
        if (more.isEmpty()) return
        val from = candidates.size
        if (moreComments.isNotEmpty()) comments = CandidateBarView.alignComments(comments, from) + moreComments
        if (moreSegments.isNotEmpty()) segments = CandidateText.align(segments, from, emptyList()) + moreSegments
        candidates = candidates + more
        measureColumnsFrom(from)
        invalidate()
        a11y.invalidateRoot()
    }

    private fun applyCandidateSet(
        items: List<String>,
        itemComments: List<String>,
        itemSegments: List<List<TextSegment>>,
        preserveScroll: Boolean,
        highlightFirst: Boolean,
    ) {
        this.highlightFirst = highlightFirst
        candidates = items
        comments = itemComments
        segments = itemSegments
        if (externalHighlightIndex !in items.indices) {
            externalHighlightIndex = -1
        }
        pressedIndex = -1
        pressedText = null
        loadingMore = false
        relayoutAll(preserveScroll = preserveScroll)
    }

    private fun flushPendingFrame() {
        val frame = pendingFrame ?: return
        pendingFrame = null
        applyCandidateSet(
            items = frame.items,
            itemComments = frame.comments,
            itemSegments = frame.segments,
            preserveScroll = frame.preserveScroll,
            highlightFirst = frame.highlightFirst,
        )
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        if (w > 0 && h > 0 && (w != oldw || h != oldh)) {
            bottomFadeShader = null
            keyFadeShader = null
            fadeShaderHeight = 0
            relayoutAll(preserveScroll = true)
        }
    }

    private fun usableWidthPx(): Float = (width.toFloat() - guardPx).coerceAtLeast(1f)

    private fun maxHorizontalScroll(): Float =
        VerticalCandidateLayout.maxHorizontalScroll(candidates.size, colWidthPx, usableWidthPx())

    private fun colExtraTop(index: Int): Float =
        if (index == externalHighlightIndex) 11f * density else 0f

    private fun colMaxScroll(index: Int): Float {
        val col = columns.getOrNull(index) ?: return 0f
        return (col.contentHeightPx + colExtraTop(index) - height.toFloat()).coerceAtLeast(0f)
    }

    private fun updateGeometryMetrics() {
        val railWidthDp = if (width > 0) width / density else 72f
        guardPx = VerticalCandidateLayout.guardZoneDp(railWidthDp) * density
        val usableDp = ((width - guardPx) / density).coerceAtLeast(1f)
        val colDp = VerticalCandidateLayout.computeColumnWidthDp(usableDp)
        colWidthPx = colDp * density
        activeGlyphPx = minOf(textSizeSp * density, (colDp - 9f).coerceAtLeast(12f) * density)
        applyPaintSizes()
    }

    private fun applyPaintSizes() {
        normalPaint.textSize = activeGlyphPx
        firstPaint.textSize = activeGlyphPx
        hintPaint.textSize = activeGlyphPx * 0.92f
        diffPaint.textSize = activeGlyphPx
        val tcyPx = (activeGlyphPx * 0.58f).coerceAtLeast(9f * density)
        tcyPaint.textSize = tcyPx
        tcyDiffPaint.textSize = tcyPx
        badgeTextPaint.textSize = 8.5f * density
    }

    private fun relayoutAll(preserveScroll: Boolean) {
        val prevScroll = scrollXOffset
        hScroller.forceFinished(true)
        vScroller.forceFinished(true)
        activeFlingVertCol = -1
        columns.clear()
        updateGeometryMetrics()
        if (candidates.isEmpty()) {
            scrollXOffset = 0f
            invalidate()
            a11y.invalidateRoot()
            return
        }
        measureColumnsFrom(0)
        scrollXOffset = if (preserveScroll) {
            VerticalCandidateLayout.clampScrollPreservingAnchor(
                scrollOffset = prevScroll,
                columnCount = candidates.size,
                colWidthPx = colWidthPx,
                usableWidthPx = usableWidthPx(),
            )
        } else {
            0f
        }
        invalidate()
        a11y.invalidateRoot()
    }

    private fun measureColumnsFrom(from: Int) {
        val glyphCellH = activeGlyphPx * 1.12f
        val spaceAdvance = activeGlyphPx * 0.42f
        for (i in from until candidates.size) {
            val runs = VerticalCandidateLayout.tokenizeRuns(candidates[i], segments.getOrNull(i))
            val laidRuns = ArrayList<LaidOutRun>(runs.size)
            var y = topPadPx
            for (run in runs) {
                val paint = paintForRun(i, run)
                val (adv, useVert, textW) = when (run.kind) {
                    RunKind.TATE_CHU_YOKO -> {
                        val tp = if (run.role == TextSegment.ROLE_DIFF) tcyDiffPaint else tcyPaint
                        Triple(glyphCellH, false, tp.measureText(run.text))
                    }
                    RunKind.ROTATED_90 -> {
                        val w = paint.measureText(run.text)
                        Triple(max(w + 2f * density, activeGlyphPx * 0.72f), false, w)
                    }
                    RunKind.UPRIGHT -> when {
                        run.text == " " || run.text == "\t" -> Triple(spaceAdvance, false, 0f)
                        run.verticalGlyph != null -> {
                            val hasVert = paint.hasGlyph(run.verticalGlyph)
                            val w = if (hasVert) paint.measureText(run.verticalGlyph) else paint.measureText(run.text)
                            Triple(glyphCellH, hasVert, w)
                        }
                        else -> Triple(glyphCellH, false, paint.measureText(run.text))
                    }
                }
                laidRuns += LaidOutRun(run, adv, useVert, textW)
                y += adv + runGapPx
            }
            val totalH = if (laidRuns.isEmpty()) 0f else (y - runGapPx + bottomPadPx)
            columns += LaidOutColumn(laidRuns, totalH)
        }
    }

    private fun paintForRun(itemIndex: Int, run: VerticalRun): TextPaint = when (run.role) {
        TextSegment.ROLE_DIFF -> diffPaint
        TextSegment.ROLE_PINYIN_HINT -> hintPaint
        else -> if (highlightFirst && itemIndex == 0) firstPaint else normalPaint
    }

    private fun ensureFadeShader(forFirstPill: Boolean): LinearGradient? {
        if (height <= 0) return null
        if (fadeShaderHeight != height) {
            bottomFadeShader = null
            keyFadeShader = null
            fadeShaderHeight = height
        }
        if (forFirstPill) {
            keyFadeShader?.let { return it }
            val transparentKey = pillColor and 0x00FFFFFF
            return LinearGradient(
                0f, height - fadeHeightPx - pillInsetV,
                0f, height - pillInsetV,
                transparentKey, pillColor, Shader.TileMode.CLAMP,
            ).also { keyFadeShader = it }
        }
        bottomFadeShader?.let { return it }
        val transparentBg = bgColor and 0x00FFFFFF
        return LinearGradient(
            0f, height - fadeHeightPx,
            0f, height.toFloat(),
            transparentBg, bgColor, Shader.TileMode.CLAMP,
        ).also { bottomFadeShader = it }
    }

    private fun maybeRequestMore() {
        val more = onNeedMore ?: return
        if (loadingMore) return
        if (scrollXOffset < maxHorizontalScroll() - usableWidthPx()) return
        loadingMore = true
        more()
    }

    override fun computeScroll() {
        var needsPost = false
        if (hScroller.computeScrollOffset()) {
            scrollXOffset = hScroller.currX.toFloat().coerceIn(0f, maxHorizontalScroll())
            maybeRequestMore()
            needsPost = true
        }
        if (vScroller.computeScrollOffset()) {
            val col = columns.getOrNull(activeFlingVertCol)
            if (col != null) {
                col.scrollY = vScroller.currY.toFloat().coerceIn(0f, colMaxScroll(activeFlingVertCol))
            }
            needsPost = true
        } else if (activeFlingVertCol >= 0) {
            activeFlingVertCol = -1
        }
        if (needsPost) {
            postInvalidateOnAnimation()
        }
    }

    override fun onDraw(canvas: Canvas) {
        canvas.drawColor(bgColor)
        val vw = width.toFloat()
        val vh = height.toFloat()
        if (vw <= 0f || vh <= 0f) return

        // Ultra-subtle inner hairline separating keyboard edge from guard zone.
        if (showDividers) {
            val edgeX = if (rightAnchored) vw - 0.5f else 0.5f
            canvas.drawLine(edgeX, 0f, edgeX, vh, dividerPaint)
        }
        if (candidates.isEmpty()) return

        val usableLeft = if (rightAnchored) 0f else guardPx
        val usableRight = if (rightAnchored) vw - guardPx else vw

        canvas.save()
        canvas.clipRect(usableLeft, 0f, usableRight, vh)

        val anchorX = vw - guardPx
        val usableW = usableRight - usableLeft
        val firstVis = (scrollXOffset / colWidthPx).toInt().coerceIn(0, candidates.lastIndex)
        val lastVis = ((scrollXOffset + usableW) / colWidthPx).toInt().coerceIn(firstVis, candidates.lastIndex)

        for (i in firstVis..lastVis) {
            val logicalStart = i * colWidthPx - scrollXOffset
            val sLeft = if (rightAnchored) anchorX - (logicalStart + colWidthPx) else guardPx + logicalStart
            val sRight = sLeft + colWidthPx
            if (sRight <= usableLeft || sLeft >= usableRight) continue

            val isFirst = highlightFirst && i == 0
            val isExt = i == externalHighlightIndex
            val isPressed = i == pressedIndex

            if (isFirst) {
                pillPaint.color = pillColor
                pillRect.set(sLeft + pillInsetH, pillInsetV, sRight - pillInsetH, vh - pillInsetV)
                canvas.drawRoundRect(pillRect, pillRadius, pillRadius, pillPaint)
            }
            if (isPressed) {
                pillPaint.color = pressedColor
                pillRect.set(sLeft + pillInsetH, pillInsetV, sRight - pillInsetH, vh - pillInsetV)
                canvas.drawRoundRect(pillRect, pillRadius, pillRadius, pillPaint)
            }
            if (isExt) {
                pillPaint.color = extFillColor
                strokePaint.color = extStrokeColor
                pillRect.set(sLeft + pillInsetH, pillInsetV, sRight - pillInsetH, vh - pillInsetV)
                canvas.drawRoundRect(pillRect, pillRadius, pillRadius, pillPaint)
                canvas.drawRoundRect(pillRect, pillRadius, pillRadius, strokePaint)
            }
            if (showDividers && (if (highlightFirst) i > 1 else i > 0)) {
                val divX = if (rightAnchored) sRight else sLeft
                canvas.drawLine(divX, 10f * density, divX, vh - 10f * density, dividerPaint)
            }

            val col = columns.getOrNull(i) ?: continue
            drawColumnRuns(canvas, i, col, sLeft, sRight, vh, isExt)

            if (col.contentHeightPx + colExtraTop(i) - col.scrollY > vh + 1f) {
                val useFirstFade = isFirst && !isExt && !isPressed
                ensureFadeShader(useFirstFade)?.let { shader ->
                    fadePaint.shader = shader
                    if (useFirstFade) {
                        canvas.drawRect(
                            sLeft + pillInsetH,
                            vh - pillInsetV - fadeHeightPx,
                            sRight - pillInsetH,
                            vh - pillInsetV,
                            fadePaint,
                        )
                    } else {
                        canvas.drawRect(sLeft, vh - fadeHeightPx, sRight, vh, fadePaint)
                    }
                }
            }
        }

        canvas.restore()
    }

    private fun drawColumnRuns(
        canvas: Canvas,
        itemIndex: Int,
        col: LaidOutColumn,
        sLeft: Float,
        sRight: Float,
        vh: Float,
        drawIndexBadge: Boolean,
    ) {
        val cx = (sLeft + sRight) / 2f
        val extraTop = if (drawIndexBadge) 11f * density else 0f
        var y = extraTop + topPadPx - col.scrollY
        val diffLineX = if (rightAnchored) sLeft + 2.8f * density else sRight - 2.8f * density

        for (laid in col.runs) {
            val run = laid.run
            val runTop = y
            val runBottom = y + laid.advancePx
            y = runBottom + runGapPx
            if (runBottom < 0f || runTop > vh) continue

            val cy = (runTop + runBottom) / 2f
            when (run.kind) {
                RunKind.TATE_CHU_YOKO -> {
                    val tp = if (run.role == TextSegment.ROLE_DIFF) tcyDiffPaint else tcyPaint
                    val baseline = cy - (tp.ascent() + tp.descent()) / 2f
                    canvas.drawText(run.text, cx - laid.textWidthPx / 2f, baseline, tp)
                }
                RunKind.ROTATED_90 -> {
                    val paint = paintForRun(itemIndex, run)
                    val baseline = -(paint.ascent() + paint.descent()) / 2f
                    canvas.save()
                    canvas.translate(cx, cy)
                    canvas.rotate(90f)
                    canvas.drawText(run.text, -laid.textWidthPx / 2f, baseline, paint)
                    canvas.restore()
                }
                RunKind.UPRIGHT -> {
                    if (run.text == " " || run.text == "\t") continue
                    val paint = paintForRun(itemIndex, run)
                    val vert = run.verticalGlyph
                    if (vert != null && !laid.useVerticalGlyph) {
                        val baseline = -(paint.ascent() + paint.descent()) / 2f
                        canvas.save()
                        canvas.translate(cx, cy)
                        canvas.rotate(90f)
                        canvas.drawText(run.text, -laid.textWidthPx / 2f, baseline, paint)
                        canvas.restore()
                    } else {
                        val drawText = vert ?: run.text
                        val baseline = cy - (paint.ascent() + paint.descent()) / 2f
                        canvas.drawText(drawText, cx - laid.textWidthPx / 2f, baseline, paint)
                    }
                }
            }

            if (run.role == TextSegment.ROLE_DIFF) {
                val inset = 2f * density
                canvas.drawLine(diffLineX, runTop + inset, diffLineX, runBottom - inset, diffBarPaint)
            }
        }

        if (drawIndexBadge) {
            val badgeH = 11f * density
            val badgeW = minOf(sRight - sLeft - 6f * density, 16f * density).coerceAtLeast(10f * density)
            badgeRect.set(cx - badgeW / 2f, badgeTopPadPx, cx + badgeW / 2f, badgeTopPadPx + badgeH)
            pillPaint.color = badgeFillColor
            canvas.drawRoundRect(badgeRect, badgeH / 2f, badgeH / 2f, pillPaint)
            val baseline = badgeRect.centerY() - (badgeTextPaint.ascent() + badgeTextPaint.descent()) / 2f
            canvas.drawText((itemIndex + 1).toString(), cx, baseline, badgeTextPaint)
        }
    }

    private fun hitColumn(viewX: Float): Int? {
        if (VerticalCandidateLayout.isInGuardZone(viewX, width.toFloat(), guardPx, rightAnchored)) {
            return null
        }
        return VerticalCandidateLayout.hitColumnIndex(
            viewX = viewX,
            columnCount = candidates.size,
            colWidthPx = colWidthPx,
            scrollOffset = scrollXOffset,
            viewportWidth = width.toFloat(),
            guardPx = guardPx,
            rightAnchored = rightAnchored,
        )
    }

    override fun dispatchHoverEvent(event: MotionEvent): Boolean =
        a11y.dispatchHoverEvent(event) || super.dispatchHoverEvent(event)

    override fun onTouchEvent(event: MotionEvent): Boolean {
        val tracker = velocityTracker ?: VelocityTracker.obtain().also { velocityTracker = it }
        tracker.addMovement(event)

        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                if (VerticalCandidateLayout.isInGuardZone(event.x, width.toFloat(), guardPx, rightAnchored)) {
                    touchIgnored = true
                    releaseTracker()
                    return true
                }
                touchIgnored = false
                hScroller.forceFinished(true)
                vScroller.forceFinished(true)
                activeFlingVertCol = -1
                downX = event.x
                downY = event.y
                lastX = event.x
                lastY = event.y
                axisLock = AxisLock.NONE
                dragCancelledTap = false
                longPressFired = false
                pointerDown = true
                val hit = hitColumn(event.x) ?: -1
                pressedIndex = hit
                activeVertCol = hit
                pressedText = candidates.getOrNull(hit)
                if (hit >= 0) {
                    postDelayed(longPress, ViewConfiguration.getLongPressTimeout().toLong())
                }
                parent?.requestDisallowInterceptTouchEvent(true)
                invalidate()
                return true
            }
            MotionEvent.ACTION_MOVE -> {
                if (touchIgnored) return true
                if (event.x < 0f || event.x > width || event.y < 0f || event.y > height) {
                    removeCallbacks(longPress)
                }
                if (axisLock == AxisLock.NONE && !dragCancelledTap) {
                    val dx = event.x - downX
                    val dy = event.y - downY
                    if (abs(dx) > touchSlop || abs(dy) > touchSlop) {
                        removeCallbacks(longPress)
                        pressedIndex = -1
                        pressedText = null
                        if (abs(dy) > abs(dx) && colMaxScroll(activeVertCol) > 0f) {
                            axisLock = AxisLock.VERTICAL
                        } else if (maxHorizontalScroll() > 0f) {
                            axisLock = AxisLock.HORIZONTAL
                        } else {
                            dragCancelledTap = true
                        }
                        lastX = event.x
                        lastY = event.y
                        invalidate()
                    }
                }
                when (axisLock) {
                    AxisLock.HORIZONTAL -> {
                        val delta = if (rightAnchored) event.x - lastX else lastX - event.x
                        scrollXOffset = (scrollXOffset + delta).coerceIn(0f, maxHorizontalScroll())
                        lastX = event.x
                        maybeRequestMore()
                        invalidate()
                    }
                    AxisLock.VERTICAL -> {
                        val col = columns.getOrNull(activeVertCol)
                        if (col != null) {
                            val deltaY = lastY - event.y
                            col.scrollY = (col.scrollY + deltaY).coerceIn(0f, colMaxScroll(activeVertCol))
                        }
                        lastY = event.y
                        invalidate()
                    }
                    AxisLock.NONE -> Unit
                }
                return true
            }
            MotionEvent.ACTION_UP -> {
                if (touchIgnored) {
                    touchIgnored = false
                    releaseTracker()
                    return true
                }
                removeCallbacks(longPress)
                pointerDown = false
                val lock = axisLock
                val vertCol = activeVertCol
                val tappedIdx = if (lock == AxisLock.NONE && !dragCancelledTap && !longPressFired) pressedIndex else -1
                val tappedText = pressedText
                pressedIndex = -1
                pressedText = null
                activeVertCol = -1
                axisLock = AxisLock.NONE

                when (lock) {
                    AxisLock.HORIZONTAL -> {
                        a11y.invalidateRoot()
                        tracker.computeCurrentVelocity(1000, maxFlingVelocity.toFloat())
                        val vx = tracker.xVelocity
                        if (abs(vx) > minFlingVelocity) {
                            val flingVx = if (rightAnchored) vx else -vx
                            hScroller.fling(
                                scrollXOffset.toInt(), 0,
                                flingVx.toInt(), 0,
                                0, maxHorizontalScroll().toInt(),
                                0, 0,
                            )
                            postInvalidateOnAnimation()
                        }
                        if (!frameLocked) flushPendingFrame()
                    }
                    AxisLock.VERTICAL -> {
                        tracker.computeCurrentVelocity(1000, maxFlingVelocity.toFloat())
                        val vy = tracker.yVelocity
                        val col = columns.getOrNull(vertCol)
                        if (col != null && abs(vy) > minFlingVelocity) {
                            activeFlingVertCol = vertCol
                            vScroller.fling(
                                0, col.scrollY.toInt(),
                                0, -vy.toInt(),
                                0, 0,
                                0, colMaxScroll(vertCol).toInt(),
                            )
                            postInvalidateOnAnimation()
                        }
                        if (!frameLocked) flushPendingFrame()
                    }
                    AxisLock.NONE -> {
                        if (tappedIdx >= 0 && hitColumn(event.x) == tappedIdx) {
                            KeyHaptics.tap(this, KeyHaptics.FeedbackKind.TICK)
                            if (!frameLocked) pendingFrame = null
                            if (tappedText != null) {
                                listener?.onCandidateSelected(tappedIdx, tappedText)
                            } else {
                                listener?.onCandidateSelected(tappedIdx)
                            }
                        } else if (!frameLocked) {
                            flushPendingFrame()
                        }
                    }
                }
                dragCancelledTap = false
                releaseTracker()
                invalidate()
                return true
            }
            MotionEvent.ACTION_CANCEL -> {
                touchIgnored = false
                removeCallbacks(longPress)
                pointerDown = false
                pressedIndex = -1
                pressedText = null
                activeVertCol = -1
                axisLock = AxisLock.NONE
                dragCancelledTap = false
                if (!frameLocked) flushPendingFrame()
                releaseTracker()
                invalidate()
                return true
            }
        }
        return true
    }

    override fun onDetachedFromWindow() {
        removeCallbacks(longPress)
        pointerDown = false
        frameLocked = false
        externalHighlightIndex = -1
        pressedIndex = -1
        pressedText = null
        pendingFrame = null
        releaseTracker()
        super.onDetachedFromWindow()
    }

    private fun releaseTracker() {
        velocityTracker?.recycle()
        velocityTracker = null
    }
}
