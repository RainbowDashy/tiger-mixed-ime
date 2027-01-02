package com.windinput.ime.keyboard

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Rect
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.InsetDrawable
import android.graphics.drawable.StateListDrawable
import android.os.Build
import android.os.Bundle
import android.util.TypedValue
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.ViewConfiguration
import android.view.accessibility.AccessibilityNodeInfo
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.SeekBar
import android.widget.TextView
import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * 单手模式侧栏容器，支持双形态切换：
 * - 竖排候选生效且未折叠（`verticalModeActive && !isVerticalCollapsed`）：
 *   上部 [VerticalCandidateRailView]（`weight = 1f`）+ 底部紧凑横排 `Mini Dock`（`46dp`：`⇄` / `↔ XX%` / `⤢`）；
 * - 关闭开关或侧栏窄于 `58dp`（`62dp` 滞回展开）：平滑切回原有竖排 3 按钮形态。
 */
class OneHandStrip(
    context: Context,
    private val onSwitchSide: () -> Unit,
    private val onExit: () -> Unit,
    private val onWidthChange: (percent: Int, phase: ResizePhase) -> Unit = { _, _ -> },
    private val onResizeTapHint: () -> Unit = {},
    private val containerWidthPx: () -> Int = { context.resources.displayMetrics.widthPixels },
) : FrameLayout(context) {

    enum class ResizePhase { DRAGGING, COMMITTED, CANCELLED }

    private val density = resources.displayMetrics.density
    private val touchSlop = ViewConfiguration.get(context).scaledTouchSlop.toFloat()
    private val screenLoc = IntArray(2)
    private val exclusionRect = Rect()

    private var currentMode: String = RIGHT
    private var currentWidthPercent: Int = DEFAULT_WIDTH_PERCENT
    private var verticalModeActive: Boolean = false
    private var lastBtnW = Int.MIN_VALUE
    private var lastBtnH = Int.MIN_VALUE
    private var lastCompact: Boolean = false
    private var activeResizeDrag: Boolean = false
    private var pendingModeSwap: Boolean = false
    private val collapsedChangedRunnable = Runnable {
        onVerticalCollapsedChanged?.invoke(isVerticalCollapsed)
    }

    /** 竖排候选是否因侧栏窄于 `58dp` 而滞回折叠 */
    var isVerticalCollapsed: Boolean = false
        private set

    /** 滞回折叠状态翻转时通知宿主（切顶栏原地横向兜底，不改 BarView 总高） */
    var onVerticalCollapsedChanged: ((collapsed: Boolean) -> Unit)? = null

    /** 侧边竖排候选箱（仅在 `verticalModeActive && !isVerticalCollapsed` 时可见） */
    val candidateRail = VerticalCandidateRailView(context)

    private val legacyGroup: LinearLayout
    private val switchBtn: TextView
    private val resizeBtn: TextView
    private val exitBtn: TextView

    private val verticalGroup: LinearLayout
    private val miniDockDivider: View
    private val miniDock: LinearLayout
    private val miniSwitchBtn: TextView
    private val miniResizeBtn: TextView
    private val miniExitBtn: TextView

    init {
        isMotionEventSplittingEnabled = false
        setBackgroundColor(Palette.current.background)

        switchBtn = button("换边", "单手模式换边", onSwitchSide)
        resizeBtn = createResizeButton()
        exitBtn = button("退出\n单手", "退出单手模式", onExit)

        val defaultH = dp(DEFAULT_BTN_H_DP)
        val gap = dp(GAP_V_DP)
        val padV = dp(PAD_V_DP)
        legacyGroup = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            isMotionEventSplittingEnabled = false
            setPadding(0, padV, 0, padV)
            addView(switchBtn, LinearLayout.LayoutParams(LayoutParams.MATCH_PARENT, defaultH))
            addView(resizeBtn, LinearLayout.LayoutParams(LayoutParams.MATCH_PARENT, defaultH).apply { topMargin = gap })
            addView(exitBtn, LinearLayout.LayoutParams(LayoutParams.MATCH_PARENT, defaultH).apply { topMargin = gap })
        }

        miniDockDivider = View(context).apply {
            setBackgroundColor(Palette.current.separator)
        }
        miniSwitchBtn = miniButton("⇄", "单手模式换边", onSwitchSide)
        miniResizeBtn = createMiniResizeButton()
        miniExitBtn = miniButton("⤢", "退出单手模式", onExit)
        miniDock = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            isMotionEventSplittingEnabled = false
            layoutDirection = View.LAYOUT_DIRECTION_LTR
            val sidePad = dp(2)
            val dockPadV = dp(4)
            setPadding(sidePad, dockPadV, sidePad, dockPadV)
            addView(miniSwitchBtn, LinearLayout.LayoutParams(0, LayoutParams.MATCH_PARENT, 1f))
            addView(miniResizeBtn, LinearLayout.LayoutParams(0, LayoutParams.MATCH_PARENT, 1.55f))
            addView(miniExitBtn, LinearLayout.LayoutParams(0, LayoutParams.MATCH_PARENT, 1f))
        }

        verticalGroup = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            isMotionEventSplittingEnabled = false
            addView(candidateRail, LinearLayout.LayoutParams(LayoutParams.MATCH_PARENT, 0, 1f))
            addView(miniDockDivider, LinearLayout.LayoutParams(LayoutParams.MATCH_PARENT, maxOf(1, dp(0.75f))))
            addView(
                miniDock,
                LinearLayout.LayoutParams(
                    LayoutParams.MATCH_PARENT,
                    dp(VerticalCandidateLayout.MINI_DOCK_HEIGHT_DP),
                ),
            )
            visibility = GONE
        }

        addView(verticalGroup, LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.MATCH_PARENT))
        addView(legacyGroup, LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.MATCH_PARENT))

        applyButtonStyle(compact = false)
        applyMiniButtonStyle()
        lastCompact = false
        refreshResizeLabel()
    }

    /** 同步单手方向、键盘宽度占比与是否开启侧边竖排候选 */
    fun updateState(
        mode: String,
        widthPercent: Int,
        verticalEnabled: Boolean = verticalModeActive,
        expectedWidthPx: Int = 0,
    ) {
        currentMode = mode
        currentWidthPercent = clampWidthPercent(widthPercent)
        val verticalChanged = verticalModeActive != verticalEnabled
        verticalModeActive = verticalEnabled
        candidateRail.rightAnchored = VerticalCandidateLayout.isRightAnchored(mode)
        if (!verticalEnabled) {
            setCollapsedInternal(next = false, fromMeasure = false)
        } else {
            val probePx = when {
                expectedWidthPx > 0 -> expectedWidthPx
                width > 0 -> width
                else -> 0
            }
            if (probePx > 0) {
                val next = VerticalCandidateLayout.nextCollapsedState(isVerticalCollapsed, probePx / density)
                setCollapsedInternal(next = next, fromMeasure = false)
            } else if (verticalChanged) {
                syncGroupVisibility()
            }
        }
        refreshResizeLabel()
        if (verticalChanged) {
            syncGroupVisibility()
            requestLayout()
        }
    }

    fun applyTheme() {
        val p = Palette.current
        setBackgroundColor(p.background)
        applyButtonStyle(lastCompact)
        applyMiniButtonStyle()
        miniDockDivider.setBackgroundColor(p.separator)
        candidateRail.applyTheme()
    }

    private fun setCollapsedInternal(next: Boolean, fromMeasure: Boolean) {
        if (next == isVerticalCollapsed) {
            if (!activeResizeDrag) syncGroupVisibility()
            return
        }
        isVerticalCollapsed = next
        if (activeResizeDrag) {
            // Defer swapping out the active touch target until ACTION_UP/CANCEL.
            pendingModeSwap = true
        } else {
            pendingModeSwap = false
            syncGroupVisibility()
        }
        if (onVerticalCollapsedChanged == null) return
        if (fromMeasure) {
            removeCallbacks(collapsedChangedRunnable)
            post(collapsedChangedRunnable)
        } else {
            removeCallbacks(collapsedChangedRunnable)
            onVerticalCollapsedChanged?.invoke(next)
        }
    }

    private fun syncGroupVisibility() {
        val showVertical = verticalModeActive && !isVerticalCollapsed
        verticalGroup.visibility = if (showVertical) VISIBLE else GONE
        legacyGroup.visibility = if (showVertical) GONE else VISIBLE
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val widthMode = MeasureSpec.getMode(widthMeasureSpec)
        val widthSize = MeasureSpec.getSize(widthMeasureSpec)
        if (verticalModeActive && widthMode == MeasureSpec.EXACTLY && widthSize > 0) {
            val next = VerticalCandidateLayout.nextCollapsedState(isVerticalCollapsed, widthSize / density)
            setCollapsedInternal(next = next, fromMeasure = true)
            refreshMiniResizeLabel(widthSize)
        }
        val spec = computeLayoutSpec(
            widthMode = widthMode,
            widthSize = widthSize,
            heightMode = MeasureSpec.getMode(heightMeasureSpec),
            heightSize = MeasureSpec.getSize(heightMeasureSpec),
            density = density,
        )
        applyAdaptiveSizing(spec)
        super.onMeasure(widthMeasureSpec, heightMeasureSpec)
    }

    override fun onLayout(changed: Boolean, l: Int, t: Int, r: Int, b: Int) {
        super.onLayout(changed, l, t, r, b)
        // Android 10+ 统一沿贴屏外缘从底部向上声明单一排斥区（宽 <= 28dp、高 <= 200dp），
        // 保护底部 Mini Dock 拖宽与中下段竖排横滑，避免超过单边 200dp 配额被系统倒挤底部。
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val w = r - l
            val h = b - t
            val excl = VerticalCandidateLayout.computeExclusionRect(w, h, currentMode, density)
            if (excl != null) {
                exclusionRect.set(excl.left, excl.top, excl.right, excl.bottom)
                systemGestureExclusionRects = listOf(exclusionRect)
            } else {
                systemGestureExclusionRects = emptyList()
            }
        }
    }

    private fun applyAdaptiveSizing(spec: StripLayoutSpec) {
        if (spec.compact != lastCompact) {
            lastCompact = spec.compact
            applyButtonStyle(spec.compact)
        }
        if (spec.btnW != lastBtnW || spec.btnH != lastBtnH) {
            lastBtnW = spec.btnW
            lastBtnH = spec.btnH
            for (btn in listOf(switchBtn, resizeBtn, exitBtn)) {
                val lp = btn.layoutParams as LinearLayout.LayoutParams
                lp.width = spec.btnW
                lp.height = spec.btnH
                lp.gravity = Gravity.CENTER_HORIZONTAL
            }
        }
    }

    private fun applyButtonStyle(compact: Boolean) {
        val gapH = dp(if (compact) 3 else 5)
        val gapV = dp(if (compact) 2 else 4)
        val textDp = if (compact) 10.5f else 12f
        val resizeDp = if (compact) 10f else 11.5f
        for (btn in listOf(switchBtn, resizeBtn, exitBtn)) {
            btn.background = keyBackground(gapH, gapV, 8f)
            btn.setTextColor(Palette.current.text)
        }
        switchBtn.setTextSize(TypedValue.COMPLEX_UNIT_DIP, textDp)
        resizeBtn.setTextSize(TypedValue.COMPLEX_UNIT_DIP, resizeDp)
        exitBtn.setTextSize(TypedValue.COMPLEX_UNIT_DIP, textDp)
        exitBtn.text = if (compact) "退出" else "退出\n单手"
    }

    private fun applyMiniButtonStyle() {
        val gapH = dp(1.5f)
        val gapV = dp(2)
        for (btn in listOf(miniSwitchBtn, miniResizeBtn, miniExitBtn)) {
            btn.background = keyBackground(gapH, gapV, 6f)
            btn.setTextColor(Palette.current.text)
        }
        miniSwitchBtn.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f)
        miniResizeBtn.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 10f)
        miniExitBtn.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f)
    }

    private fun refreshResizeLabel() {
        resizeBtn.text = "↔\n${currentWidthPercent}%"
        resizeBtn.contentDescription = "单手键盘宽度 ${currentWidthPercent}%，左右拖动可调节"
        refreshMiniResizeLabel(width)
    }

    private fun refreshMiniResizeLabel(railWidthPx: Int) {
        val wideEnough = railWidthPx > 0 && (railWidthPx / density) >= 88f
        val nextLabel = if (wideEnough) "↔${currentWidthPercent}%" else "${currentWidthPercent}%"
        if (miniResizeBtn.text?.toString() != nextLabel) {
            miniResizeBtn.text = nextLabel
        }
        miniResizeBtn.contentDescription = "单手键盘宽度 ${currentWidthPercent}%，左右拖动可调节"
    }

    private fun dp(v: Int): Int = (v * density).toInt()

    private fun dp(v: Float): Int = (v * density).toInt()

    private fun keyBackground(gapH: Int, gapV: Int, radiusDp: Float): StateListDrawable {
        val p = Palette.current
        fun face(color: Int) = InsetDrawable(
            GradientDrawable().apply {
                cornerRadius = radiusDp * density
                setColor(color)
            },
            gapH,
            gapV,
            gapH,
            gapV,
        )
        return StateListDrawable().apply {
            addState(intArrayOf(android.R.attr.state_pressed), face(p.keyPressed))
            addState(intArrayOf(), face(p.keySpecial))
        }
    }

    private fun baseButton(label: String, a11yLabel: String? = null): TextView = TextView(context).apply {
        text = label
        if (a11yLabel != null) contentDescription = a11yLabel
        gravity = Gravity.CENTER
        includeFontPadding = false
        setLineSpacing(0f, 0.95f)
        setTextColor(Palette.current.text)
    }

    private fun button(label: String, a11yLabel: String, onClick: () -> Unit): TextView =
        baseButton(label, a11yLabel).apply {
            setOnClickListener {
                KeyHaptics.tap(it, KeyHaptics.FeedbackKind.TICK)
                onClick()
            }
        }

    private fun miniButton(label: String, a11yLabel: String, onClick: () -> Unit): TextView =
        baseButton(label, a11yLabel).apply {
            isSingleLine = true
            ellipsize = null
            setOnClickListener {
                KeyHaptics.tap(it, KeyHaptics.FeedbackKind.TICK)
                onClick()
            }
        }

    private fun createResizeButton(): TextView = baseButton("").also { attachResizeBehavior(it) }

    private fun createMiniResizeButton(): TextView = baseButton("").apply {
        isSingleLine = true
        ellipsize = null
        attachResizeBehavior(this)
    }

    @SuppressLint("ClickableViewAccessibility")
    private fun attachResizeBehavior(target: TextView) {
        val tracker = DragTracker(touchSlop)
        var lastBoundaryHit: Int? = null

        target.setOnClickListener {
            KeyHaptics.tap(it, KeyHaptics.FeedbackKind.TICK)
            onResizeTapHint()
        }

        target.accessibilityDelegate = object : AccessibilityDelegate() {
            override fun onInitializeAccessibilityNodeInfo(host: View, info: AccessibilityNodeInfo) {
                super.onInitializeAccessibilityNodeInfo(host, info)
                info.className = SeekBar::class.java.name
                @Suppress("DEPRECATION")
                info.rangeInfo = AccessibilityNodeInfo.RangeInfo.obtain(
                    AccessibilityNodeInfo.RangeInfo.RANGE_TYPE_INT,
                    MIN_WIDTH_PERCENT.toFloat(),
                    MAX_WIDTH_PERCENT.toFloat(),
                    currentWidthPercent.toFloat(),
                )
                if (currentWidthPercent < MAX_WIDTH_PERCENT) {
                    info.addAction(AccessibilityNodeInfo.AccessibilityAction.ACTION_SCROLL_FORWARD)
                }
                if (currentWidthPercent > MIN_WIDTH_PERCENT) {
                    info.addAction(AccessibilityNodeInfo.AccessibilityAction.ACTION_SCROLL_BACKWARD)
                }
            }

            override fun performAccessibilityAction(host: View, action: Int, args: Bundle?): Boolean {
                val delta = when (action) {
                    AccessibilityNodeInfo.ACTION_SCROLL_FORWARD -> A11Y_STEP_PERCENT
                    AccessibilityNodeInfo.ACTION_SCROLL_BACKWARD -> -A11Y_STEP_PERCENT
                    else -> return super.performAccessibilityAction(host, action, args)
                }
                val next = clampWidthPercent(currentWidthPercent + delta)
                if (next != currentWidthPercent) {
                    currentWidthPercent = next
                    refreshResizeLabel()
                    val kind = if (next == MIN_WIDTH_PERCENT || next == MAX_WIDTH_PERCENT) {
                        KeyHaptics.FeedbackKind.BOUNDARY
                    } else {
                        KeyHaptics.FeedbackKind.TICK
                    }
                    KeyHaptics.tap(host, kind)
                    onWidthChange(next, ResizePhase.COMMITTED)
                }
                return true
            }
        }

        fun pointerScreenX(v: View, event: MotionEvent, pointerIndex: Int): Float {
            v.getLocationOnScreen(screenLoc)
            return screenLoc[0] + event.getX(pointerIndex)
        }

        fun finishDrag() {
            activeResizeDrag = false
            if (pendingModeSwap) {
                pendingModeSwap = false
                syncGroupVisibility()
            }
        }

        fun dispatchOutcome(v: View, outcome: DragOutcome) {
            when (outcome) {
                DragOutcome.None -> Unit
                is DragOutcome.Started -> {
                    activeResizeDrag = true
                    val atBoundary = outcome.percent == MIN_WIDTH_PERCENT || outcome.percent == MAX_WIDTH_PERCENT
                    if (atBoundary) {
                        lastBoundaryHit = outcome.percent
                        KeyHaptics.tap(v, KeyHaptics.FeedbackKind.BOUNDARY)
                    } else {
                        lastBoundaryHit = null
                        KeyHaptics.tap(v, KeyHaptics.FeedbackKind.TICK)
                    }
                    if (outcome.percent != currentWidthPercent) {
                        currentWidthPercent = outcome.percent
                        refreshResizeLabel()
                        onWidthChange(outcome.percent, ResizePhase.DRAGGING)
                    }
                }
                is DragOutcome.Moved -> {
                    val atBoundary = outcome.percent == MIN_WIDTH_PERCENT || outcome.percent == MAX_WIDTH_PERCENT
                    if (atBoundary) {
                        if (lastBoundaryHit != outcome.percent) {
                            lastBoundaryHit = outcome.percent
                            KeyHaptics.tap(v, KeyHaptics.FeedbackKind.BOUNDARY)
                        }
                    } else {
                        lastBoundaryHit = null
                    }
                    currentWidthPercent = outcome.percent
                    refreshResizeLabel()
                    onWidthChange(outcome.percent, ResizePhase.DRAGGING)
                }
                is DragOutcome.Committed -> {
                    lastBoundaryHit = null
                    currentWidthPercent = outcome.percent
                    refreshResizeLabel()
                    onWidthChange(outcome.percent, ResizePhase.COMMITTED)
                    finishDrag()
                }
                is DragOutcome.Cancelled -> {
                    lastBoundaryHit = null
                    currentWidthPercent = outcome.startPercent
                    refreshResizeLabel()
                    onWidthChange(outcome.startPercent, ResizePhase.CANCELLED)
                    finishDrag()
                }
                DragOutcome.Tapped -> {
                    finishDrag()
                    v.performClick()
                }
            }
        }

        target.setOnTouchListener { v, event ->
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    lastBoundaryHit = null
                    val pointerId = event.getPointerId(0)
                    tracker.onDown(pointerId, pointerScreenX(v, event, 0), currentWidthPercent)
                    v.isPressed = true
                    parent?.requestDisallowInterceptTouchEvent(true)
                    true
                }

                MotionEvent.ACTION_MOVE -> {
                    val idx = tracker.activePointerId.let { id ->
                        if (id == MotionEvent.INVALID_POINTER_ID) -1 else event.findPointerIndex(id)
                    }
                    if (idx >= 0) {
                        val outcome = tracker.onMove(
                            screenX = pointerScreenX(v, event, idx),
                            containerWidthPx = containerWidthPx(),
                            mode = currentMode,
                        )
                        dispatchOutcome(v, outcome)
                    }
                    tracker.isActive
                }

                MotionEvent.ACTION_POINTER_DOWN -> tracker.isActive

                MotionEvent.ACTION_POINTER_UP -> {
                    val liftedId = event.getPointerId(event.actionIndex)
                    val outcome = tracker.onPointerUp(liftedId)
                    if (outcome != DragOutcome.None) {
                        v.isPressed = false
                        parent?.requestDisallowInterceptTouchEvent(false)
                        dispatchOutcome(v, outcome)
                    }
                    true
                }

                MotionEvent.ACTION_UP -> {
                    v.isPressed = false
                    parent?.requestDisallowInterceptTouchEvent(false)
                    dispatchOutcome(v, tracker.onUp())
                    true
                }

                MotionEvent.ACTION_CANCEL -> {
                    v.isPressed = false
                    parent?.requestDisallowInterceptTouchEvent(false)
                    dispatchOutcome(v, tracker.onCancel())
                    true
                }

                else -> tracker.isActive
            }
        }
    }

    internal data class StripLayoutSpec(
        val btnW: Int,
        val btnH: Int,
        val compact: Boolean,
    )

    internal sealed class DragOutcome {
        data object None : DragOutcome()
        data class Started(val percent: Int) : DragOutcome()
        data class Moved(val percent: Int) : DragOutcome()
        data class Committed(val percent: Int) : DragOutcome()
        data class Cancelled(val startPercent: Int) : DragOutcome()
        data object Tapped : DragOutcome()
    }

    /**
     * 侧栏调宽手势状态机（纯 JVM 可测）：锁定首个落指 pointerId 防多指跳变，
     * 区分轻点（Tapped）、拖动（Started/Moved → Committed）与取消回滚（Cancelled）。
     */
    internal class DragTracker(private val touchSlop: Float) {
        var activePointerId: Int = MotionEvent.INVALID_POINTER_ID
            private set

        val isActive: Boolean get() = activePointerId != MotionEvent.INVALID_POINTER_ID

        private var downScreenX = 0f
        private var startPercent = DEFAULT_WIDTH_PERCENT
        private var lastEmitted = DEFAULT_WIDTH_PERCENT
        private var dragging = false

        fun onDown(pointerId: Int, screenX: Float, currentPercent: Int) {
            activePointerId = pointerId
            downScreenX = screenX
            startPercent = clampWidthPercent(currentPercent)
            lastEmitted = startPercent
            dragging = false
        }

        fun onMove(screenX: Float, containerWidthPx: Int, mode: String): DragOutcome {
            if (!isActive) return DragOutcome.None
            val dx = screenX - downScreenX
            if (!dragging) {
                if (abs(dx) < touchSlop) return DragOutcome.None
                dragging = true
                val next = widthPercentFromDrag(startPercent, dx, containerWidthPx, mode)
                lastEmitted = next
                return DragOutcome.Started(next)
            }
            val next = widthPercentFromDrag(startPercent, dx, containerWidthPx, mode)
            if (next == lastEmitted) return DragOutcome.None
            lastEmitted = next
            return DragOutcome.Moved(next)
        }

        fun onPointerUp(pointerId: Int): DragOutcome {
            if (!isActive || pointerId != activePointerId) return DragOutcome.None
            return finish(commit = true)
        }

        fun onUp(): DragOutcome {
            if (!isActive) return DragOutcome.None
            return finish(commit = true)
        }

        fun onCancel(): DragOutcome {
            if (!isActive) return DragOutcome.None
            return finish(commit = false)
        }

        private fun finish(commit: Boolean): DragOutcome {
            val wasDragging = dragging
            val committed = lastEmitted
            val original = startPercent
            activePointerId = MotionEvent.INVALID_POINTER_ID
            dragging = false
            return when {
                wasDragging && commit -> DragOutcome.Committed(committed)
                wasDragging -> DragOutcome.Cancelled(original)
                commit -> DragOutcome.Tapped
                else -> DragOutcome.None
            }
        }
    }

    companion object {
        const val KEY_VERTICAL_CANDIDATES = "ui.android.one_hand_vertical_candidates"

        const val DEFAULT_WIDTH_PERCENT = 82
        const val MIN_WIDTH_PERCENT = 60
        const val MAX_WIDTH_PERCENT = 90
        const val WIDTH_FRACTION = 0.18f

        const val OFF = "off"
        const val LEFT = "left"
        const val RIGHT = "right"

        private const val A11Y_STEP_PERCENT = 5
        private const val PAD_V_DP = 4
        private const val GAP_V_DP = 6
        private const val DEFAULT_BTN_H_DP = 40
        private const val MIN_BTN_H_DP = 34
        private const val MAX_BTN_H_DP = 56
        private const val MAX_BTN_W_DP = 76
        private const val COMPACT_WIDTH_DP = 46

        fun isVerticalConfigured(
            mode: String,
            verticalSettingEnabled: Boolean,
            landscape: Boolean,
            hardKeyboardOnly: Boolean,
        ): Boolean = verticalSettingEnabled &&
            (mode == LEFT || mode == RIGHT) &&
            !landscape &&
            !hardKeyboardOnly

        fun clampWidthPercent(percent: Int): Int =
            percent.coerceIn(MIN_WIDTH_PERCENT, MAX_WIDTH_PERCENT)

        fun keyboardFraction(widthPercent: Int): Float =
            clampWidthPercent(widthPercent) / 100f

        fun stripFraction(widthPercent: Int): Float =
            (100 - clampWidthPercent(widthPercent)) / 100f

        internal fun computeLayoutSpec(
            widthMode: Int,
            widthSize: Int,
            heightMode: Int,
            heightSize: Int,
            density: Float,
        ): StripLayoutSpec {
            fun px(dp: Int) = (dp * density).toInt()
            val availW = if (widthMode == MeasureSpec.UNSPECIFIED) 0 else widthSize
            val availH = if (heightMode == MeasureSpec.EXACTLY) heightSize else 0
            val padV = px(PAD_V_DP)
            val gap = px(GAP_V_DP)
            val btnH = if (availH > 0) {
                ((availH - padV * 2 - gap * 2) / 3).coerceIn(px(MIN_BTN_H_DP), px(MAX_BTN_H_DP))
            } else {
                px(DEFAULT_BTN_H_DP)
            }
            val btnW = if (availW > 0) availW.coerceAtMost(px(MAX_BTN_W_DP)) else LayoutParams.MATCH_PARENT
            val compact = availW in 1 until px(COMPACT_WIDTH_DP)
            return StripLayoutSpec(btnW = btnW, btnH = btnH, compact = compact)
        }

        fun widthPercentFromDrag(
            startPercent: Int,
            deltaPx: Float,
            containerWidthPx: Int,
            mode: String,
        ): Int {
            val base = clampWidthPercent(startPercent)
            if (containerWidthPx <= 0) return base
            val signedDelta = when (mode) {
                RIGHT -> -deltaPx
                LEFT -> deltaPx
                else -> return base
            }
            val deltaPercent = (signedDelta / containerWidthPx.toFloat()) * 100f
            return clampWidthPercent((base + deltaPercent).roundToInt())
        }

        fun toggled(current: String, lastSide: String): String =
            if (current == LEFT || current == RIGHT) OFF else if (lastSide == LEFT) LEFT else RIGHT

        fun otherSide(current: String): String = if (current == LEFT) RIGHT else LEFT
    }
}
