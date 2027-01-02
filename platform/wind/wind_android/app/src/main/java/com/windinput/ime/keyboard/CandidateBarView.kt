package com.windinput.ime.keyboard

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RectF
import android.text.TextPaint
import android.text.TextUtils
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.VelocityTracker
import android.view.View
import android.view.ViewConfiguration
import android.widget.OverScroller
import com.windinput.ime.core.TextSegment
import kotlin.math.abs

/**
 * 候选条：支持**智能结合**（短词单行横排 + 长句自动切紧凑多行竖排）、**动态字号缩放**（类 FUTO）、
 * 惯性滚动与**单手模式对齐**（右手模式第一候选锚定最右端，中英文通用）。
 *
 * # 为什么分「设置」与「追加」两个入口
 *
 * 候选全量可达上千条，宿主按窗口分批取（见 `ImeSession.candidateWindow`）。
 * [appendCandidates] 保持当前已选定的横/竖排形态与字号基准，**只量新来的那一段**，
 * 避免滑动续取时重测已有几百条导致掉帧或布局跳变。
 */
class CandidateBarView(context: Context) : View(context) {

    interface Listener {
        fun onCandidateSelected(index: Int)

        /**
         * 按文本稳定点选：附带 `ACTION_DOWN` 瞬间手指下方锁定的候选文本，
         * 防止 Stage-2 后台精排在抬手前抵达引起列表跳变误选。
         */
        fun onCandidateSelected(index: Int, expectedText: String) = onCandidateSelected(index)

        /** 长按某个候选：弹候选菜单（固顶 / 隐藏 / 忘记习惯 …） */
        fun onCandidateLongPressed(index: Int) = Unit

        /**
         * 按文本稳定长按：附带按下瞬间手指下方锁定的候选文本，
         * 防止后台 Stage-2 精排在长按触发前抵达导致菜单操作落到错误候选。
         */
        fun onCandidateLongPressed(index: Int, expectedText: String) = onCandidateLongPressed(index)
    }

    /**
     * 长按计时：按下即排，拖动 / 抬手 / 取消即撤。触发后本次抬手不再算点选——
     * 否则用户长按出菜单、松手的同时就把这个词上屏了。
     */
    private var longPressFired = false
    private val longPress = Runnable {
        val index = pressedIndex
        val text = pressedText
        if (index >= 0 && !dragging) {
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

    var listener: Listener? = null

    private val density = resources.displayMetrics.density
    private var barHeightPx = (44 * density).toInt()
    private val normalPadH = 14 * density
    private val compactPadH = 9 * density
    private val verticalPadH = 12 * density
    private var activePadH = normalPadH

    private val bgColor = Palette.current.barBackground
    private val pressedColor = Palette.current.accentSoft
    private val separatorColor = Palette.current.separator

    private val textPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Palette.current.candidateText
        textSize = 21 * density
    }

    /** 首选的字：强调字色，与其余候选区分开（首选再加一块键面色的圆角底，见 [onDraw]） */
    private val firstPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Palette.current.candidateSelected
        textSize = 21 * density
    }

    /** 正文里的提示段（正确拼音「(ping)」）：与正文同字号，只换颜色 */
    private val hintPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        color = CandidateText.hintColor(Palette.current)
        textSize = 21 * density
    }

    /** 相对首选的差异字（[TextSegment.ROLE_DIFF]）：强调色 + 加粗 + 细下划线 */
    private val diffPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        color = CandidateText.diffColor(Palette.current)
        textSize = 21 * density
        isFakeBoldText = true
        isUnderlineText = true
    }

    /** 注释灰字（码表剩余编码、拼音候选反查码）：候选字号的 0.6 倍，紧跟在字后 */
    private val commentPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Palette.current.candidateComment
        textSize = 21 * density * COMMENT_SCALE
    }
    private val commentGap = 3 * density

    /** 候选字号上限（sp，设置项 ui.android.candidate_text_sp）；动态缩放只向下不向上 */
    var textSizeSp = 21f
        set(value) {
            if (field == value) return
            field = value
            relayoutAll(preserveScroll = false)
        }

    /** 候选栏模式（设置项 ui.android.candidate_bar_mode：smart / horizontal / vertical） */
    var barMode: String = CandidateBarLayout.MODE_SMART
        set(value) {
            val normalized = CandidateBarLayout.normalizeMode(value)
            if (field == normalized) return
            field = normalized
            relayoutAll(preserveScroll = false)
        }

    /** 右手单手模式：第一候选靠右（横排自右向左，竖排右对齐） */
    var rightAligned: Boolean = false
        set(value) {
            if (field == value) return
            field = value
            scrollOffset = 0f
            scroller.forceFinished(true)
            invalidate()
            a11yChanged()
        }

    /** 候选之间的分隔线（设置项 ui.android.candidate_divider）；很淡，只起分格作用 */
    var showDividers = true
        set(value) {
            if (field == value) return
            field = value
            invalidate()
        }

    /** 是否高亮第 0 项（正常中文候选与滑行实时预览为 true；滑行后 #2/#3/#4 替代词为 false，保持平级视觉） */
    var highlightFirst = true
        set(value) {
            if (field == value) return
            field = value
            invalidate()
        }

    private val helperPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val extStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.5f * density
        color = Palette.current.accent
    }
    private val extFillColor = Palette.current.accentSoft
    private val pillColor = Palette.current.key
    private val horizPillRadius = 11 * density
    private val vertPillRadius = 7 * density
    private val pillInsetH = 2 * density
    private val pillRect = RectF()
    private var externalHighlightIndex = -1
    private var frameLocked = false

    private var candidates: List<String> = emptyList()
    private var comments: List<String> = emptyList()
    private var segments: List<List<TextSegment>> = emptyList()

    /** 当前帧实际是否处于竖排形态 */
    private var activeVertical = false

    /** 竖排下每行的像素高 */
    private var verticalRowHeightPx = 0f

    /** 竖排下每条候选实际采用的字号（px），按整行宽度独立动态适配 */
    private val verticalRowTextSizes = mutableListOf<Float>()

    /** 横排下本帧实际采用的字号（px） */
    private var horizontalTextSizePx = 21 * density

    /**
     * 命中与布局区间：
     * - 横排时存逻辑偏移 `[start, end]`（自锚点边起算，与 `rightAligned` 解耦）；
     * - 竖排时存 `[0, width]` × `[top, bottom]`。
     */
    private val itemBounds = mutableListOf<RectF>()
    private var pressedIndex = -1
    private var pressedText: String? = null
    private var pointerDown = false

    /**
     * 手指按在某条候选上期间若后台 Stage-2 精排推送新帧，暂存至抬手或取消后再刷新视觉，
     * 防止候选在指尖下漂移（清空帧立即放行）。
     */
    private data class PendingFrame(
        val items: List<String>,
        val comments: List<String>,
        val segments: List<List<TextSegment>>,
        val preserveScroll: Boolean,
        val highlightFirst: Boolean,
    )

    private var pendingFrame: PendingFrame? = null

    /** 内容总长（横排为总宽，竖排为总高） */
    private var contentExtent = 0f

    private var scrollOffset = 0f
    private val scroller = OverScroller(context)
    private var velocityTracker: VelocityTracker? = null

    private val touchSlop = ViewConfiguration.get(context).scaledTouchSlop
    private val minFlingVelocity = ViewConfiguration.get(context).scaledMinimumFlingVelocity
    private val maxFlingVelocity = ViewConfiguration.get(context).scaledMaximumFlingVelocity

    private var downX = 0f
    private var downY = 0f
    private var dragging = false

    /**
     * 还有未加载的候选时，滚到接近尾部会回调它（宿主据此续取）。
     */
    var onNeedMore: (() -> Unit)? = null

    private var loadingMore = false

    /** 供空格刻度滑选期间锁帧，解锁后自动 flush 暂存的 Stage-2 新帧 */
    fun setFrameLocked(locked: Boolean) {
        if (frameLocked == locked) return
        frameLocked = locked
        if (!locked && !pointerDown) {
            flushPendingFrame()
        }
    }

    /** 设置外部高亮候选（如空格刻度滑选），传 `-1` 清除并自动滚入可视区 */
    fun setExternalHighlight(index: Int) {
        val clamped = if (index in candidates.indices) index else -1
        if (externalHighlightIndex == clamped) return
        externalHighlightIndex = clamped
        if (clamped >= 0) {
            val rect = itemBounds.getOrNull(clamped)
            if (rect != null) {
                if (activeVertical) {
                    val vh = barHeightPx.toFloat()
                    if (rect.top < scrollOffset) {
                        scrollOffset = rect.top.coerceIn(0f, maxScroll())
                    } else if (rect.bottom > scrollOffset + vh) {
                        scrollOffset = (rect.bottom - vh).coerceIn(0f, maxScroll())
                    }
                } else {
                    val vw = width.toFloat()
                    if (rect.left < scrollOffset) {
                        scrollOffset = rect.left.coerceIn(0f, maxScroll())
                    } else if (rect.right > scrollOffset + vw) {
                        scrollOffset = (rect.right - vw).coerceIn(0f, maxScroll())
                    }
                }
            }
        }
        invalidate()
    }

    /** 新一轮候选（替换全部） */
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
        this.highlightFirst = highlightFirst
        candidates = items
        comments = itemComments
        segments = itemSegments
        if (externalHighlightIndex !in items.indices) externalHighlightIndex = -1
        pressedIndex = -1
        pressedText = null
        loadingMore = false
        relayoutAll(preserveScroll = false)
    }

    /** 核心扩容重建后整份替换：保留滚动位置并夹回新范围 */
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
        this.highlightFirst = highlightFirst
        candidates = items
        comments = itemComments
        segments = itemSegments
        if (externalHighlightIndex !in items.indices) externalHighlightIndex = -1
        pressedIndex = -1
        pressedText = null
        loadingMore = false
        relayoutAll(preserveScroll = true)
    }

    private fun flushPendingFrame() {
        val frame = pendingFrame ?: return
        pendingFrame = null
        this.highlightFirst = frame.highlightFirst
        candidates = frame.items
        comments = frame.comments
        segments = frame.segments
        if (externalHighlightIndex !in frame.items.indices) {
            externalHighlightIndex = -1
        }
        pressedIndex = -1
        pressedText = null
        loadingMore = false
        relayoutAll(preserveScroll = frame.preserveScroll)
    }

    /** 续取到货：保持本帧横/竖排形态，**只量新来的这一段** */
    fun appendCandidates(
        more: List<String>,
        moreComments: List<String> = emptyList(),
        moreSegments: List<List<TextSegment>> = emptyList(),
    ) {
        loadingMore = false
        if (more.isEmpty()) return
        val from = candidates.size
        if (moreComments.isNotEmpty()) comments = alignComments(comments, from) + moreComments
        if (moreSegments.isNotEmpty()) segments = CandidateText.align(segments, from, emptyList()) + moreSegments
        candidates = candidates + more
        if (activeVertical) {
            measureVerticalFrom(from)
        } else {
            applyPaintSize(horizontalTextSizePx)
            measureHorizontalFrom(from)
        }
        invalidate()
        a11yChanged()
    }

    /** 全量重算横/竖排与动态字号（候选更换、字号/模式改动、尺寸变化时调用） */
    private fun relayoutAll(preserveScroll: Boolean) {
        val prevScroll = scrollOffset
        val prevVertical = activeVertical
        scroller.forceFinished(true)
        itemBounds.clear()
        verticalRowTextSizes.clear()
        contentExtent = 0f

        if (candidates.isEmpty()) {
            activeVertical = false
            scrollOffset = 0f
            invalidate()
            a11yChanged()
            return
        }

        val viewportW = width.toFloat()
        val heightCapPx = if (barHeightPx > 0) (barHeightPx * 0.72f).coerceAtLeast(10f * density) else Float.MAX_VALUE
        val basePx = minOf(textSizeSp * density, heightCapPx)
        applyPaintSize(basePx)

        val firstTextW = itemTextWidth(0)
        val secondTextW = if (candidates.size >= 2) itemTextWidth(1) else 0f
        val firstBoxW = firstTextW + normalPadH * 2f
        val secondBoxW = if (candidates.size >= 2) secondTextW + normalPadH * 2f else 0f

        activeVertical = CandidateBarLayout.shouldUseVertical(
            mode = barMode,
            candidateCount = candidates.size,
            firstItemWidthPx = firstBoxW,
            secondItemWidthPx = secondBoxW,
            viewportWidthPx = viewportW,
        )

        if (activeVertical) {
            val visibleRows = CandidateBarLayout.verticalVisibleRows(barMode, barHeightPx, density)
            verticalRowHeightPx = barHeightPx.toFloat() / visibleRows
            measureVerticalFrom(0)
        } else {
            val fit = CandidateBarLayout.computeHorizontalFit(
                baseTextPx = basePx,
                minTextPx = minOf(CandidateBarLayout.MIN_HORIZONTAL_SP * density, basePx),
                candidateCount = candidates.size,
                firstTextWidthPx = firstTextW,
                secondTextWidthPx = secondTextW,
                viewportWidthPx = viewportW,
                normalPadHPx = normalPadH,
                compactPadHPx = compactPadH,
            )
            horizontalTextSizePx = fit.textSizePx
            activePadH = fit.itemPadHPx
            applyPaintSize(horizontalTextSizePx)
            measureHorizontalFrom(0)
        }

        scrollOffset = if (preserveScroll && prevVertical == activeVertical) {
            prevScroll.coerceIn(0f, maxScroll())
        } else {
            0f
        }
        invalidate()
        a11yChanged()
    }

    private fun applyPaintSize(px: Float) {
        textPaint.textSize = px
        firstPaint.textSize = px
        hintPaint.textSize = px
        diffPaint.textSize = px
        commentPaint.textSize = px * COMMENT_SCALE
    }

    private fun measureHorizontalFrom(from: Int) {
        var x = if (from == 0) 0f else contentExtent
        for (i in from until candidates.size) {
            val w = itemTextWidth(i) + activePadH * 2f
            itemBounds += RectF(x, 0f, x + w, barHeightPx.toFloat())
            x += w
        }
        contentExtent = x
    }

    private fun measureVerticalFrom(from: Int) {
        val basePx = textSizeSp * density
        val maxRowPx = minOf(basePx, (verticalRowHeightPx * 0.66f).coerceAtLeast(1f))
        val minPx = (CandidateBarLayout.MIN_VERTICAL_SP * density).coerceAtMost(maxRowPx)
        val availTextW = (width - verticalPadH * 2f).coerceAtLeast(1f)
        val rowW = width.toFloat().coerceAtLeast(1f)
        for (i in from until candidates.size) {
            applyPaintSize(maxRowPx)
            val comment = comments.getOrNull(i).orEmpty()
            val gap = if (comment.isEmpty()) 0f else commentGap
            val scalableW = bodyWidth(i) + if (comment.isEmpty()) 0f else commentPaint.measureText(comment)
            val availForGlyphs = (availTextW - gap).coerceAtLeast(1f)
            var rowPx = CandidateBarLayout.computeVerticalRowTextSizePx(
                baseTextPx = basePx,
                minTextPx = minPx,
                rowHeightPx = verticalRowHeightPx,
                rawTextWidthAtMaxPx = scalableW,
                availWidthPx = availForGlyphs,
            )
            // 复测分数像素字号下的实际字形宽度，消除 hinting 舍入误差，避免未达 minPx 就误入省略号分支
            if (rowPx < maxRowPx && rowPx > minPx) {
                applyPaintSize(rowPx)
                val actualW = itemTextWidth(i)
                if (actualW > availTextW) {
                    val actualGlyphs = (actualW - gap).coerceAtLeast(1f)
                    rowPx = (rowPx * (availForGlyphs / actualGlyphs) * 0.99f).coerceAtLeast(minPx)
                    applyPaintSize(rowPx)
                    if (itemTextWidth(i) > availTextW && rowPx > minPx) {
                        val retryGlyphs = (itemTextWidth(i) - gap).coerceAtLeast(1f)
                        rowPx = (rowPx * (availForGlyphs / retryGlyphs) * 0.98f).coerceAtLeast(minPx)
                    }
                }
            }
            verticalRowTextSizes += rowPx
            val top = i * verticalRowHeightPx
            itemBounds += RectF(0f, top, rowW, top + verticalRowHeightPx)
        }
        contentExtent = CandidateBarLayout.verticalContentHeight(candidates.size, verticalRowHeightPx)
    }

    /** 第 [i] 条文本总宽（正文 + 注释），按当前 paint 字号量 */
    private fun itemTextWidth(i: Int): Float {
        val comment = comments.getOrNull(i).orEmpty()
        val commentW = if (comment.isEmpty()) 0f else commentGap + commentPaint.measureText(comment)
        return bodyWidth(i) + commentW
    }

    private fun paintForSegment(itemIndex: Int, role: String?): TextPaint = when (role) {
        TextSegment.ROLE_DIFF -> diffPaint
        TextSegment.ROLE_PINYIN_HINT -> hintPaint
        else -> if (highlightFirst && itemIndex == 0) firstPaint else textPaint
    }

    private fun bodyWidth(i: Int): Float =
        CandidateText.widthByRole(candidates[i], segments.getOrNull(i)) { text, role ->
            paintForSegment(i, role).measureText(text)
        }

    /**
     * 横排时是否真正以右边缘为锚点：右手模式下常规情况均靠右；
     * 若首条本身在最小字号下仍超过整条宽，首条已铺满整条，保持左起阅读以免句首被裁出左边界。
     */
    private fun effectiveHorizontalRightAligned(): Boolean {
        if (!rightAligned || width <= 0) return false
        val firstW = itemBounds.firstOrNull()?.width() ?: return true
        return firstW <= width.toFloat()
    }

    private fun horizontalPill(screenLeft: Float, screenRight: Float): RectF {
        val maxPillH = (barHeightPx - 4 * density).coerceAtLeast(1f)
        val minPillH = minOf(28 * density, maxPillH)
        val pillH = (barHeightPx - 10 * density).coerceIn(minPillH, minOf(38 * density, maxPillH))
        val pad = (barHeightPx - pillH) / 2f
        pillRect.set(screenLeft + pillInsetH, pad, screenRight - pillInsetH, barHeightPx - pad)
        return pillRect
    }

    private fun verticalPill(screenTop: Float, screenBottom: Float): RectF {
        val insetV = (1.5f * density).coerceAtMost((screenBottom - screenTop) * 0.12f)
        val insetH = 4 * density
        pillRect.set(insetH, screenTop + insetV, width - insetH, screenBottom - insetV)
        return pillRect
    }

    // ── 无障碍 ──────────────────────────────────────────────────────

    private val a11y = object : androidx.customview.widget.ExploreByTouchHelper(this) {
        override fun getVirtualViewAt(x: Float, y: Float): Int =
            findIndex(x, y).takeIf { it >= 0 } ?: INVALID_ID

        override fun getVisibleVirtualViews(ids: MutableList<Int>) {
            if (activeVertical) {
                itemBounds.forEachIndexed { i, r ->
                    if (r.bottom > scrollOffset && r.top < scrollOffset + height) ids += i
                }
            } else {
                val ra = effectiveHorizontalRightAligned()
                val vw = width.toFloat()
                itemBounds.forEachIndexed { i, r ->
                    val (left, right) = CandidateBarLayout.horizontalScreenSpan(r.left, r.right, scrollOffset, vw, ra)
                    if (right > 0f && left < vw) ids += i
                }
            }
        }

        override fun onPopulateNodeForVirtualView(
            id: Int,
            node: androidx.core.view.accessibility.AccessibilityNodeInfoCompat,
        ) {
            val rect = itemBounds.getOrNull(id)
            val text = candidates.getOrNull(id)
            if (rect == null || text == null) {
                node.contentDescription = ""
                node.setBoundsInParent(android.graphics.Rect(0, 0, 1, 1))
                return
            }
            val comment = comments.getOrNull(id).orEmpty()
            node.className = android.widget.Button::class.java.name
            node.text = text
            node.contentDescription = if (comment.isEmpty()) text else "$text，编码 $comment"
            if (activeVertical) {
                val top = (rect.top - scrollOffset).coerceAtLeast(0f).toInt()
                val bottom = (rect.bottom - scrollOffset).coerceAtMost(height.toFloat()).toInt()
                node.setBoundsInParent(
                    android.graphics.Rect(0, top, width.coerceAtLeast(1), bottom.coerceAtLeast(top + 1)),
                )
            } else {
                val ra = effectiveHorizontalRightAligned()
                val (sLeft, sRight) = CandidateBarLayout.horizontalScreenSpan(
                    rect.left, rect.right, scrollOffset, width.toFloat(), ra,
                )
                val left = sLeft.coerceAtLeast(0f).toInt()
                val right = sRight.coerceAtMost(width.toFloat()).toInt()
                node.setBoundsInParent(
                    android.graphics.Rect(left, 0, right.coerceAtLeast(left + 1), height.coerceAtLeast(1)),
                )
            }
            node.addAction(androidx.core.view.accessibility.AccessibilityNodeInfoCompat.ACTION_CLICK)
            node.addAction(androidx.core.view.accessibility.AccessibilityNodeInfoCompat.ACTION_LONG_CLICK)
        }

        override fun onPerformActionForVirtualView(id: Int, action: Int, arguments: android.os.Bundle?): Boolean {
            if (id !in candidates.indices) return false
            return when (action) {
                androidx.core.view.accessibility.AccessibilityNodeInfoCompat.ACTION_CLICK -> {
                    listener?.onCandidateSelected(id, candidates[id])
                    true
                }
                androidx.core.view.accessibility.AccessibilityNodeInfoCompat.ACTION_LONG_CLICK -> {
                    listener?.onCandidateLongPressed(id, candidates[id])
                    true
                }
                else -> false
            }
        }
    }

    init {
        androidx.core.view.ViewCompat.setAccessibilityDelegate(this, a11y)
    }

    override fun dispatchHoverEvent(event: MotionEvent): Boolean =
        a11y.dispatchHoverEvent(event) || super.dispatchHoverEvent(event)

    private fun a11yChanged() {
        a11y.invalidateRoot()
    }

    /** 视口距内容尾部不足一屏时续取 */
    private fun maybeRequestMore() {
        val more = onNeedMore ?: return
        if (loadingMore) return
        val pageSpan = if (activeVertical) height.toFloat() else width.toFloat()
        if (scrollOffset < maxScroll() - pageSpan) return
        loadingMore = true
        more()
    }

    private fun maxScroll(): Float {
        val viewport = if (activeVertical) barHeightPx.toFloat() else width.toFloat()
        return (contentExtent - viewport).coerceAtLeast(0f)
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val h = MeasureSpec.getSize(heightMeasureSpec).takeIf { it > 0 } ?: barHeightPx
        if (h != barHeightPx) {
            barHeightPx = h
        }
        setMeasuredDimension(MeasureSpec.getSize(widthMeasureSpec), barHeightPx)
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        if (h > 0) barHeightPx = h
        if (w > 0 && (w != oldw || h != oldh) && candidates.isNotEmpty()) {
            relayoutAll(preserveScroll = false)
        }
    }

    override fun computeScroll() {
        if (scroller.computeScrollOffset()) {
            val raw = if (activeVertical) scroller.currY else scroller.currX
            scrollOffset = raw.toFloat().coerceIn(0f, maxScroll())
            maybeRequestMore()
            postInvalidateOnAnimation()
        }
    }

    override fun onDraw(canvas: Canvas) {
        canvas.drawColor(bgColor)
        if (candidates.isEmpty()) return
        if (activeVertical) {
            drawVertical(canvas)
        } else {
            drawHorizontal(canvas)
        }
    }

    private fun drawHorizontal(canvas: Canvas) {
        applyPaintSize(horizontalTextSizePx)
        val ra = effectiveHorizontalRightAligned()
        val vw = width.toFloat()
        val y = barHeightPx / 2f - (textPaint.ascent() + textPaint.descent()) / 2f

        candidates.forEachIndexed { i, item ->
            val rect = itemBounds.getOrNull(i) ?: return@forEachIndexed
            val (screenLeft, screenRight) = CandidateBarLayout.horizontalScreenSpan(
                rect.left, rect.right, scrollOffset, vw, ra,
            )
            if (screenRight < 0f || screenLeft > vw) return@forEachIndexed

            if (highlightFirst && i == 0) {
                helperPaint.color = pillColor
                canvas.drawRoundRect(horizontalPill(screenLeft, screenRight), horizPillRadius, horizPillRadius, helperPaint)
            }
            if (i == pressedIndex) {
                helperPaint.color = pressedColor
                canvas.drawRoundRect(horizontalPill(screenLeft, screenRight), horizPillRadius, horizPillRadius, helperPaint)
            }
            if (i == externalHighlightIndex) {
                val r = horizontalPill(screenLeft, screenRight)
                helperPaint.color = extFillColor
                canvas.drawRoundRect(r, horizPillRadius, horizPillRadius, helperPaint)
                canvas.drawRoundRect(r, horizPillRadius, horizPillRadius, extStrokePaint)
            }
            if ((if (highlightFirst) i > 1 else i > 0) && showDividers) {
                helperPaint.color = separatorColor
                val divX = if (ra) screenRight else screenLeft
                canvas.drawLine(
                    divX,
                    barHeightPx * 0.28f,
                    divX,
                    barHeightPx * 0.72f,
                    helperPaint,
                )
            }
            val x0 = screenLeft + activePadH
            drawCandidateText(canvas, i, item, x0, y)
        }
    }

    private fun drawVertical(canvas: Canvas) {
        val availTextW = (width - verticalPadH * 2f).coerceAtLeast(1f)
        val vh = barHeightPx.toFloat()

        candidates.forEachIndexed { i, item ->
            val rect = itemBounds.getOrNull(i) ?: return@forEachIndexed
            val screenTop = rect.top - scrollOffset
            val screenBottom = rect.bottom - scrollOffset
            if (screenBottom < 0f || screenTop > vh) return@forEachIndexed

            if (highlightFirst && i == 0) {
                helperPaint.color = pillColor
                canvas.drawRoundRect(verticalPill(screenTop, screenBottom), vertPillRadius, vertPillRadius, helperPaint)
            }
            if (i == pressedIndex) {
                helperPaint.color = pressedColor
                canvas.drawRoundRect(verticalPill(screenTop, screenBottom), vertPillRadius, vertPillRadius, helperPaint)
            }
            if (i == externalHighlightIndex) {
                val r = verticalPill(screenTop, screenBottom)
                helperPaint.color = extFillColor
                canvas.drawRoundRect(r, vertPillRadius, vertPillRadius, helperPaint)
                canvas.drawRoundRect(r, vertPillRadius, vertPillRadius, extStrokePaint)
            }
            if ((if (highlightFirst) i > 1 else i > 0) && showDividers) {
                helperPaint.color = separatorColor
                canvas.drawLine(
                    10 * density,
                    screenTop,
                    width - 10 * density,
                    screenTop,
                    helperPaint,
                )
            }

            val rowPx = verticalRowTextSizes.getOrElse(i) { textSizeSp * density }
            applyPaintSize(rowPx)
            val totalW = itemTextWidth(i)
            val y = (screenTop + screenBottom) / 2f - (textPaint.ascent() + textPaint.descent()) / 2f

            if (totalW <= availTextW + 0.5f) {
                val x0 = if (rightAligned) {
                    (width - verticalPadH - totalW).coerceAtLeast(verticalPadH)
                } else {
                    verticalPadH
                }
                drawCandidateText(canvas, i, item, x0, y)
            } else {
                // 极长句在最小字号下仍超出一行：尾部省略号截断，不裁半字
                val paint = if (highlightFirst && i == 0) firstPaint else textPaint
                val fullText = CandidateText.display(item, segments.getOrNull(i))
                val ellipsized = TextUtils.ellipsize(fullText, paint, availTextW, TextUtils.TruncateAt.END).toString()
                val drawnW = paint.measureText(ellipsized)
                val x0 = if (rightAligned) {
                    (width - verticalPadH - drawnW).coerceAtLeast(verticalPadH)
                } else {
                    verticalPadH
                }
                canvas.drawText(ellipsized, x0, y, paint)
            }
        }
    }

    private fun drawCandidateText(canvas: Canvas, i: Int, item: String, x0: Float, y: Float) {
        val segs = segments.getOrNull(i)
        if (segs.isNullOrEmpty()) {
            canvas.drawText(item, x0, y, if (highlightFirst && i == 0) firstPaint else textPaint)
        } else {
            var x = x0
            for (s in segs) {
                val paint = paintForSegment(i, s.role)
                canvas.drawText(s.text, x, y, paint)
                x += paint.measureText(s.text)
            }
        }
        val comment = comments.getOrNull(i).orEmpty()
        if (comment.isNotEmpty()) {
            val x = x0 + bodyWidth(i) + commentGap
            canvas.drawText(comment, x, y, commentPaint)
        }
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        val tracker = velocityTracker ?: VelocityTracker.obtain().also { velocityTracker = it }
        tracker.addMovement(event)

        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                scroller.forceFinished(true)
                downX = event.x
                downY = event.y
                dragging = false
                pointerDown = true
                pressedIndex = findIndex(event.x, event.y)
                pressedText = candidates.getOrNull(pressedIndex)
                longPressFired = false
                if (pressedIndex >= 0) {
                    KeyHaptics.tap(this, KeyHaptics.FeedbackKind.TICK)
                    postDelayed(longPress, ViewConfiguration.getLongPressTimeout().toLong())
                }
                parent?.requestDisallowInterceptTouchEvent(maxScroll() > 0f)
                invalidate()
            }
            MotionEvent.ACTION_MOVE -> {
                if (event.x < 0 || event.x > width || event.y < 0 || event.y > height) {
                    removeCallbacks(longPress)
                }
                val delta = if (activeVertical) {
                    downY - event.y
                } else if (effectiveHorizontalRightAligned()) {
                    event.x - downX
                } else {
                    downX - event.x
                }
                if (!dragging && abs(delta) > touchSlop) {
                    dragging = true
                    pressedIndex = -1
                    pressedText = null
                    removeCallbacks(longPress)
                }
                if (dragging) {
                    scrollOffset = (scrollOffset + delta).coerceIn(0f, maxScroll())
                    downX = event.x
                    downY = event.y
                    maybeRequestMore()
                    invalidate()
                }
            }
            MotionEvent.ACTION_UP -> {
                if (dragging) a11yChanged()
                removeCallbacks(longPress)
                pointerDown = false
                val index = if (longPressFired) -1 else pressedIndex
                val tappedText = if (longPressFired) null else pressedText
                pressedIndex = -1
                pressedText = null
                if (dragging) {
                    tracker.computeCurrentVelocity(1000, maxFlingVelocity.toFloat())
                    if (activeVertical) {
                        val vy = tracker.yVelocity
                        if (abs(vy) > minFlingVelocity) {
                            scroller.fling(
                                0, scrollOffset.toInt(),
                                0, -vy.toInt(),
                                0, 0,
                                0, maxScroll().toInt(),
                            )
                            postInvalidateOnAnimation()
                        }
                    } else {
                        val vx = tracker.xVelocity
                        if (abs(vx) > minFlingVelocity) {
                            val flingVx = if (effectiveHorizontalRightAligned()) vx else -vx
                            scroller.fling(
                                scrollOffset.toInt(), 0,
                                flingVx.toInt(), 0,
                                0, maxScroll().toInt(),
                                0, 0,
                            )
                            postInvalidateOnAnimation()
                        }
                    }
                    if (!frameLocked) flushPendingFrame()
                } else if (index >= 0 && findIndex(event.x, event.y) == index) {
                    if (!frameLocked) pendingFrame = null
                    if (tappedText != null) {
                        listener?.onCandidateSelected(index, tappedText)
                    } else {
                        listener?.onCandidateSelected(index)
                    }
                } else {
                    if (!frameLocked) flushPendingFrame()
                }
                releaseTracker()
                invalidate()
            }
            MotionEvent.ACTION_CANCEL -> {
                removeCallbacks(longPress)
                pointerDown = false
                pressedIndex = -1
                pressedText = null
                if (!frameLocked) flushPendingFrame()
                releaseTracker()
                invalidate()
            }
        }
        return true
    }

    override fun onDetachedFromWindow() {
        removeCallbacks(longPress)
        pointerDown = false
        pressedIndex = -1
        pressedText = null
        pendingFrame = null
        super.onDetachedFromWindow()
    }

    private fun releaseTracker() {
        velocityTracker?.recycle()
        velocityTracker = null
        dragging = false
    }

    private fun findIndex(viewX: Float, viewY: Float): Int {
        if (viewX < 0f || viewX > width || viewY < 0f || viewY > height) return -1
        if (activeVertical) {
            val contentY = viewY + scrollOffset
            return itemBounds.indexOfFirst { contentY >= it.top && contentY < it.bottom }
        }
        val contentX = CandidateBarLayout.horizontalContentPos(
            viewX = viewX,
            scrollOffset = scrollOffset,
            viewportWidth = width.toFloat(),
            rightAligned = effectiveHorizontalRightAligned(),
        )
        return itemBounds.indexOfFirst { contentX >= it.left && contentX < it.right }
    }

    companion object {
        fun alignComments(comments: List<String>, size: Int): List<String> =
            if (comments.size >= size) comments.take(size) else comments + List(size - comments.size) { "" }

        private const val COMMENT_SCALE = 0.6f
    }
}
