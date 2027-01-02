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
import android.widget.LinearLayout
import android.widget.SeekBar
import android.widget.TextView
import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * 单手模式让出来的那一条：键盘收窄靠向一侧，空出的一侧放三个控件——
 * 「换边」把键盘挪到另一侧、「↔ 宽度%」左右拖动实时调宽、「退出」回到满宽。
 * 外观同功能键（键帽底色、圆角），并随侧栏宽度和键盘高度自适应缩放，读屏与开关控制可用。
 */
class OneHandStrip(
    context: Context,
    private val onSwitchSide: () -> Unit,
    private val onExit: () -> Unit,
    private val onWidthChange: (percent: Int, phase: ResizePhase) -> Unit = { _, _ -> },
    private val onResizeTapHint: () -> Unit = {},
    private val containerWidthPx: () -> Int = { context.resources.displayMetrics.widthPixels },
) : LinearLayout(context) {

    enum class ResizePhase { DRAGGING, COMMITTED, CANCELLED }

    private val density = resources.displayMetrics.density
    private val touchSlop = ViewConfiguration.get(context).scaledTouchSlop.toFloat()
    private val screenLoc = IntArray(2)
    private val exclusionRect = Rect()

    private var currentMode: String = RIGHT
    private var currentWidthPercent: Int = DEFAULT_WIDTH_PERCENT
    private var lastBtnW = Int.MIN_VALUE
    private var lastBtnH = Int.MIN_VALUE
    private var lastCompact: Boolean = false

    private val switchBtn: TextView
    private val resizeBtn: TextView
    private val exitBtn: TextView

    init {
        orientation = VERTICAL
        gravity = Gravity.CENTER
        isMotionEventSplittingEnabled = false
        val padV = dp(PAD_V_DP)
        setPadding(0, padV, 0, padV)
        setBackgroundColor(Palette.current.background)

        switchBtn = button("换边", "单手模式换边", onSwitchSide)
        resizeBtn = createResizeButton()
        exitBtn = button("退出\n单手", "退出单手模式", onExit)

        val defaultH = dp(DEFAULT_BTN_H_DP)
        val gap = dp(GAP_V_DP)
        addView(switchBtn, LayoutParams(LayoutParams.MATCH_PARENT, defaultH))
        addView(resizeBtn, LayoutParams(LayoutParams.MATCH_PARENT, defaultH).apply { topMargin = gap })
        addView(exitBtn, LayoutParams(LayoutParams.MATCH_PARENT, defaultH).apply { topMargin = gap })

        applyButtonStyle(compact = false)
        lastCompact = false
        refreshResizeLabel()
    }

    /** 同步当前单手方向与键盘宽度比例（Service 切边或读取配置后调用） */
    fun updateState(mode: String, widthPercent: Int) {
        currentMode = mode
        currentWidthPercent = clampWidthPercent(widthPercent)
        refreshResizeLabel()
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val spec = computeLayoutSpec(
            widthMode = MeasureSpec.getMode(widthMeasureSpec),
            widthSize = MeasureSpec.getSize(widthMeasureSpec),
            heightMode = MeasureSpec.getMode(heightMeasureSpec),
            heightSize = MeasureSpec.getSize(heightMeasureSpec),
            density = density,
        )
        applyAdaptiveSizing(spec)
        super.onMeasure(widthMeasureSpec, heightMeasureSpec)
    }

    override fun onLayout(changed: Boolean, l: Int, t: Int, r: Int, b: Int) {
        super.onLayout(changed, l, t, r, b)
        // Android 10+ 屏幕边缘默认归系统返回手势；85%–90% 窄侧栏下调宽键紧贴屏边，
        // 仅排除调宽键纵段（34dp–56dp，远小于系统 200dp 单边配额），让往内拖动不被返回手势截走。
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val w = r - l
            if (w > 0 && resizeBtn.bottom > resizeBtn.top) {
                exclusionRect.set(0, resizeBtn.top, w, resizeBtn.bottom)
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
                val lp = btn.layoutParams as LayoutParams
                lp.width = spec.btnW
                lp.height = spec.btnH
                lp.gravity = Gravity.CENTER_HORIZONTAL
            }
        }
    }

    private fun applyButtonStyle(compact: Boolean) {
        val gapH = dp(if (compact) 3 else 5)
        val gapV = dp(if (compact) 2 else 4)
        // 侧栏按钮高度与宽度按 dp 固定，字号同 KeyboardView 走 dp 而非 sp，避免大字体下折行裁切
        val textDp = if (compact) 10.5f else 12f
        val resizeDp = if (compact) 10f else 11.5f
        for (btn in listOf(switchBtn, resizeBtn, exitBtn)) {
            btn.background = keyBackground(gapH, gapV)
        }
        switchBtn.setTextSize(TypedValue.COMPLEX_UNIT_DIP, textDp)
        resizeBtn.setTextSize(TypedValue.COMPLEX_UNIT_DIP, resizeDp)
        exitBtn.setTextSize(TypedValue.COMPLEX_UNIT_DIP, textDp)
        exitBtn.text = if (compact) "退出" else "退出\n单手"
    }

    private fun refreshResizeLabel() {
        resizeBtn.text = "↔\n${currentWidthPercent}%"
        resizeBtn.contentDescription = "单手键盘宽度 ${currentWidthPercent}%，左右拖动可调节"
    }

    private fun dp(v: Int) = (v * density).toInt()

    private fun keyBackground(gapH: Int, gapV: Int): StateListDrawable {
        val p = Palette.current
        fun face(color: Int) = InsetDrawable(
            GradientDrawable().apply {
                cornerRadius = 8 * density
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

    @SuppressLint("ClickableViewAccessibility")
    private fun createResizeButton(): TextView = baseButton("").apply {
        val tracker = DragTracker(touchSlop)
        var lastBoundaryHit: Int? = null

        setOnClickListener {
            KeyHaptics.tap(it, KeyHaptics.FeedbackKind.TICK)
            onResizeTapHint()
        }

        accessibilityDelegate = object : AccessibilityDelegate() {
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

        fun dispatchOutcome(v: View, outcome: DragOutcome) {
            when (outcome) {
                DragOutcome.None -> Unit
                is DragOutcome.Started -> {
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
                }
                is DragOutcome.Cancelled -> {
                    lastBoundaryHit = null
                    currentWidthPercent = outcome.startPercent
                    refreshResizeLabel()
                    onWidthChange(outcome.startPercent, ResizePhase.CANCELLED)
                }
                DragOutcome.Tapped -> {
                    v.performClick()
                }
            }
        }

        setOnTouchListener { v, event ->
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
        /** 默认单手键盘宽度占比（%）：与历史 1 - 0.18 = 82% 一致 */
        const val DEFAULT_WIDTH_PERCENT = 82

        /** 单手键盘最窄占比（%）：兼顾大屏/折叠屏/蜂巢布局，再窄 26 键点不准 */
        const val MIN_WIDTH_PERCENT = 60

        /** 单手键盘最宽占比（%）：保留 10% 给侧栏按钮，再窄按钮点不准 */
        const val MAX_WIDTH_PERCENT = 90

        /** 默认让出一侧占屏宽的比例（1 - DEFAULT_WIDTH_PERCENT / 100） */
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

        fun clampWidthPercent(percent: Int): Int =
            percent.coerceIn(MIN_WIDTH_PERCENT, MAX_WIDTH_PERCENT)

        /** 单手模式下键盘占整行宽度的比例（0.60 .. 0.90） */
        fun keyboardFraction(widthPercent: Int): Float =
            clampWidthPercent(widthPercent) / 100f

        /** 单手模式下侧栏让出宽度占整行宽度的比例（0.10 .. 0.40） */
        fun stripFraction(widthPercent: Int): Float =
            (100 - clampWidthPercent(widthPercent)) / 100f

        /**
         * 纯函数计算侧栏三个按钮的尺寸与紧凑档：
         * - 仅在宽度非 UNSPECIFIED 时采信宽度，避免 LinearLayout 探测轮把全屏宽误判成非紧凑。
         * - 仅在高度为 EXACTLY（已拿到键盘实测高度）时按高缩放，AT_MOST/UNSPECIFIED 轮保持紧凑默认高，
         *   不撑高单手行也不与最终 EXACTLY 轮来回抖动。
         */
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

        /**
         * 根据水平拖动距离计算新的单手键盘宽度占比（%）。
         *
         * - 右手模式（侧栏在左、键盘在右）：向右拖放大侧栏 → 键盘变窄；向左拖 → 键盘变宽。
         * - 左手模式（键盘在左、侧栏在右）：向右拖 → 键盘变宽；向左拖 → 键盘变窄。
         */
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

        /** 快捷面板开关：关着时打开到上次的那一侧（没用过 = 右手），开着时关掉 */
        fun toggled(current: String, lastSide: String): String =
            if (current == LEFT || current == RIGHT) OFF else if (lastSide == LEFT) LEFT else RIGHT

        fun otherSide(current: String): String = if (current == LEFT) RIGHT else LEFT
    }
}
