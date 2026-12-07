package com.tigerime.android.ui.panel

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Handler
import android.os.Looper
import android.util.TypedValue
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import com.tigerime.android.ui.icons.TigerIcon
import com.tigerime.android.ui.icons.TigerIcons
import com.tigerime.android.ui.theme.KeyboardPalette

class TextEditPanel(
    context: Context,
    private var palette: KeyboardPalette,
) : LinearLayout(context) {

    interface Listener {
        fun onCursorMove(dpadKeyCode: Int, selecting: Boolean)
        fun onMoveLineBoundary(toEnd: Boolean, selecting: Boolean)
        fun onSelectAll()
        fun onCut()
        fun onCopy()
        fun onPaste()
        fun onBackspace()
        fun onClosePanel()
    }

    var listener: Listener? = null
    var hapticEnabled: Boolean = true

    var selectingMode: Boolean = false
        private set

    var bottomOffsetDp: Int = 0
        set(value) {
            val clamped = value.coerceIn(0, 36)
            if (field != clamped) {
                field = clamped
                applyRootPadding()
            }
        }

    private val density = resources.displayMetrics.density
    private fun dp(v: Float): Int = (v * density + 0.5f).toInt()

    private val handler = Handler(Looper.getMainLooper())
    private var activeRepeatAction: (() -> Unit)? = null
    private val repeatRunnable = object : Runnable {
        override fun run() {
            val act = activeRepeatAction ?: return
            performTick()
            act()
            handler.postDelayed(this, 58L)
        }
    }

    private val actionButtons = ArrayList<TextView>()
    private lateinit var selectToggleBtn: TextView
    private lateinit var backspaceBtn: FrameLayout
    private lateinit var backspaceIconView: ImageView
    private lateinit var returnKeyboardBtn: TextView

    init {
        orientation = HORIZONTAL
        visibility = GONE
        layoutParams = FrameLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT,
            ViewGroup.LayoutParams.MATCH_PARENT,
        )
        applyRootPadding()
        buildLayout()
        applyPaletteColors()
    }

    private fun applyRootPadding() {
        setPadding(dp(6f), dp(6f), dp(6f), dp(6f + bottomOffsetDp))
    }

    fun resetSelectionAnchor() {
        if (selectingMode) {
            selectingMode = false
            styleSelectToggle()
        }
    }

    fun updatePalette(newPalette: KeyboardPalette) {
        palette = newPalette
        applyPaletteColors()
    }

    private fun buildLayout() {
        // Column 1 (Left 25%): 全选, 选择, 复制, 剪切
        val leftCol = makeColumn(weight = 1.0f, marginEndDp = 6f)
        leftCol.addView(makeActionCell("全选", "全选文本") { listener?.onSelectAll() })
        selectToggleBtn = makeActionCell("选择", "切换文本选择锚点") {
            selectingMode = !selectingMode
            styleSelectToggle()
        }
        leftCol.addView(selectToggleBtn)
        leftCol.addView(makeActionCell("复制", "复制选中内容") {
            listener?.onCopy()
            resetSelectionAnchor()
        })
        leftCol.addView(makeActionCell("剪切", "剪切选中内容") {
            listener?.onCut()
            resetSelectionAnchor()
        })

        // Column 2 (Center 50%): D-Pad + Home / End
        val centerCol = makeColumn(weight = 2.0f, marginEndDp = 6f)

        val topRow = makeRow()
        topRow.addView(makeActionCell("行首", "跳至行首", weight = 1f, marginEndDp = 5f) {
            listener?.onMoveLineBoundary(toEnd = false, selecting = selectingMode)
        })
        topRow.addView(
            makeRepeatableDpadCell("↑", "光标上移", weight = 1.2f, marginEndDp = 5f) {
                listener?.onCursorMove(android.view.KeyEvent.KEYCODE_DPAD_UP, selectingMode)
            }
        )
        topRow.addView(makeActionCell("行尾", "跳至行尾", weight = 1f, marginEndDp = 0f) {
            listener?.onMoveLineBoundary(toEnd = true, selecting = selectingMode)
        })

        val midRow = makeRow(weight = 1.35f)
        midRow.addView(
            makeRepeatableDpadCell("←", "光标左移", weight = 1f, marginEndDp = 5f, fontSp = 19f) {
                listener?.onCursorMove(android.view.KeyEvent.KEYCODE_DPAD_LEFT, selectingMode)
            }
        )
        midRow.addView(
            makeRepeatableDpadCell("→", "光标右移", weight = 1f, marginEndDp = 0f, fontSp = 19f) {
                listener?.onCursorMove(android.view.KeyEvent.KEYCODE_DPAD_RIGHT, selectingMode)
            }
        )

        val botRow = makeRow()
        botRow.addView(
            makeRepeatableDpadCell("↓", "光标下移", weight = 1f, marginEndDp = 0f) {
                listener?.onCursorMove(android.view.KeyEvent.KEYCODE_DPAD_DOWN, selectingMode)
            }
        )

        centerCol.addView(topRow)
        centerCol.addView(midRow)
        centerCol.addView(botRow)

        // Column 3 (Right 25%): ⌫ 退格, 粘贴, 返回键盘
        val rightCol = makeColumn(weight = 1.0f, marginEndDp = 0f)
        backspaceBtn = buildRepeatableBackspaceCell()
        rightCol.addView(backspaceBtn)
        rightCol.addView(makeActionCell("粘贴", "粘贴剪贴板内容", weight = 1.15f) {
            listener?.onPaste()
            resetSelectionAnchor()
        })
        returnKeyboardBtn = makeActionCell("返回", "返回字母键盘", weight = 1.15f, isLastInCol = true) {
            resetSelectionAnchor()
            listener?.onClosePanel()
        }
        rightCol.addView(returnKeyboardBtn)

        addView(leftCol)
        addView(centerCol)
        addView(rightCol)
    }

    private fun makeColumn(weight: Float, marginEndDp: Float): LinearLayout {
        return LinearLayout(context).apply {
            orientation = VERTICAL
            layoutParams = LayoutParams(0, LayoutParams.MATCH_PARENT, weight).apply {
                if (marginEndDp > 0f) marginEnd = dp(marginEndDp)
            }
        }
    }

    private fun makeRow(weight: Float = 1f): LinearLayout {
        return LinearLayout(context).apply {
            orientation = HORIZONTAL
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, 0, weight).apply {
                bottomMargin = dp(5f)
            }
        }
    }

    private fun makeActionCell(
        label: String,
        desc: String,
        weight: Float = 1f,
        marginEndDp: Float = 0f,
        isLastInCol: Boolean = false,
        onClick: () -> Unit,
    ): TextView {
        val tv = TextView(context).apply {
            text = label
            contentDescription = desc
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
            typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
            gravity = Gravity.CENTER
            minHeight = dp(44f)
            layoutParams = if (marginEndDp > 0f || weight != 1f && parent == null) {
                LayoutParams(LayoutParams.MATCH_PARENT, 0, weight).apply {
                    if (!isLastInCol) bottomMargin = dp(5f)
                }
            } else {
                LayoutParams(LayoutParams.MATCH_PARENT, 0, weight).apply {
                    if (!isLastInCol) bottomMargin = dp(5f)
                }
            }
            setOnClickListener {
                performTap()
                onClick()
            }
        }
        if (marginEndDp >= 0f) {
            // Adjust horizontal row children when added to a HORIZONTAL LinearLayout
            tv.tag = marginEndDp
        }
        actionButtons.add(tv)
        return tv
    }

    @SuppressLint("ClickableViewAccessibility")
    private fun makeRepeatableDpadCell(
        label: String,
        desc: String,
        weight: Float,
        marginEndDp: Float,
        fontSp: Float = 17f,
        onStep: () -> Unit,
    ): TextView {
        val tv = TextView(context).apply {
            text = label
            contentDescription = desc
            setTextSize(TypedValue.COMPLEX_UNIT_SP, fontSp)
            typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
            gravity = Gravity.CENTER
            minHeight = dp(44f)
            layoutParams = LayoutParams(0, LayoutParams.MATCH_PARENT, weight).apply {
                if (marginEndDp > 0f) marginEnd = dp(marginEndDp)
            }
            setOnTouchListener { v, ev ->
                when (ev.actionMasked) {
                    MotionEvent.ACTION_DOWN -> {
                        v.isPressed = true
                        updateCellBackground(this, pressed = true, isPrimaryAlpha = true)
                        performTap()
                        onStep()
                        activeRepeatAction = onStep
                        handler.removeCallbacks(repeatRunnable)
                        handler.postDelayed(repeatRunnable, 340L)
                        true
                    }
                    MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                        v.isPressed = false
                        updateCellBackground(this, pressed = false, isPrimaryAlpha = true)
                        handler.removeCallbacks(repeatRunnable)
                        activeRepeatAction = null
                        true
                    }
                    else -> true
                }
            }
        }
        tv.tag = "dpad"
        actionButtons.add(tv)
        return tv
    }

    @SuppressLint("ClickableViewAccessibility")
    private fun buildRepeatableBackspaceCell(): FrameLayout {
        backspaceIconView = ImageView(context).apply {
            layoutParams = FrameLayout.LayoutParams(dp(22f), dp(22f), Gravity.CENTER)
        }
        return FrameLayout(context).apply {
            contentDescription = "退格删除"
            minimumHeight = dp(44f)
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, 0, 1.15f).apply {
                bottomMargin = dp(5f)
            }
            addView(backspaceIconView)
            setOnTouchListener { v, ev ->
                when (ev.actionMasked) {
                    MotionEvent.ACTION_DOWN -> {
                        v.isPressed = true
                        background = keyBoxDrawable(palette.keyFuncPressedBg)
                        performTap()
                        listener?.onBackspace()
                        activeRepeatAction = { listener?.onBackspace() }
                        handler.removeCallbacks(repeatRunnable)
                        handler.postDelayed(repeatRunnable, 340L)
                        true
                    }
                    MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                        v.isPressed = false
                        background = keyBoxDrawable(palette.keyFuncBg)
                        handler.removeCallbacks(repeatRunnable)
                        activeRepeatAction = null
                        true
                    }
                    else -> true
                }
            }
        }
    }

    override fun onAttachedToWindow() {
        super.onAttachedToWindow()
        // Fix LayoutParams for horizontal row cells (`行首` and `行尾`)
        val centerCol = getChildAt(1) as? LinearLayout ?: return
        val topRow = centerCol.getChildAt(0) as? LinearLayout ?: return
        for (i in 0 until topRow.childCount) {
            val child = topRow.getChildAt(i)
            if (child.layoutParams.width == LayoutParams.MATCH_PARENT) {
                val endDp = (child.tag as? Float) ?: 0f
                child.layoutParams = LayoutParams(0, LayoutParams.MATCH_PARENT, 1f).apply {
                    if (endDp > 0f) marginEnd = dp(endDp)
                }
            }
        }
        // Last row of centerCol & leftCol shouldn't carry extra bottomMargin
        (centerCol.getChildAt(2).layoutParams as? LayoutParams)?.bottomMargin = 0
        val leftCol = getChildAt(0) as? LinearLayout
        leftCol?.getChildAt(leftCol.childCount - 1)?.let {
            (it.layoutParams as? LayoutParams)?.bottomMargin = 0
        }
    }

    override fun onDetachedFromWindow() {
        handler.removeCallbacks(repeatRunnable)
        activeRepeatAction = null
        super.onDetachedFromWindow()
    }

    private fun applyPaletteColors() {
        setBackgroundColor(palette.keyboardBg)
        for (btn in actionButtons) {
            if (btn === selectToggleBtn || btn === returnKeyboardBtn) continue
            val isDpad = btn.tag == "dpad"
            btn.setTextColor(palette.textPrimary)
            updateCellBackground(btn, pressed = false, isPrimaryAlpha = isDpad)
        }
        styleSelectToggle()

        backspaceBtn.background = keyBoxDrawable(palette.keyFuncBg)
        backspaceIconView.setImageDrawable(
            TigerIcons.drawable(context, TigerIcon.BACKSPACE, palette.textPrimary, sizeDp = 21f)
        )

        returnKeyboardBtn.setTextColor(palette.keyAccentText)
        returnKeyboardBtn.background = keyBoxDrawable(palette.keyAccentBg)
    }

    private fun styleSelectToggle() {
        if (!::selectToggleBtn.isInitialized) return
        if (selectingMode) {
            selectToggleBtn.text = "选择 · 开"
            selectToggleBtn.setTextColor(palette.accentPrimary)
            selectToggleBtn.background = keyBoxDrawable(palette.accentSoft, strokeColor = palette.accentPrimary)
        } else {
            selectToggleBtn.text = "选择"
            selectToggleBtn.setTextColor(palette.textPrimary)
            selectToggleBtn.background = keyBoxDrawable(palette.keyFuncBg)
        }
    }

    private fun updateCellBackground(tv: TextView, pressed: Boolean, isPrimaryAlpha: Boolean) {
        val fill = if (isPrimaryAlpha) {
            if (pressed) palette.keyAlphaPressedBg else palette.keyAlphaBg
        } else {
            if (pressed) palette.keyFuncPressedBg else palette.keyFuncBg
        }
        tv.background = keyBoxDrawable(fill)
    }

    private fun keyBoxDrawable(fill: Int, strokeColor: Int = 0): GradientDrawable {
        return GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = dp(7.5f).toFloat()
            setColor(fill)
            if (strokeColor != 0) {
                setStroke(maxOf(1, dp(1f)), strokeColor)
            } else if (palette.isDark && palette.keyTopRingHighlight != 0) {
                setStroke(1, palette.keyTopRingHighlight)
            }
        }
    }

    private fun performTap() {
        if (hapticEnabled) {
            performHapticFeedback(
                HapticFeedbackConstants.KEYBOARD_TAP,
                HapticFeedbackConstants.FLAG_IGNORE_VIEW_SETTING,
            )
        }
    }

    private fun performTick() {
        if (hapticEnabled) {
            performHapticFeedback(
                HapticFeedbackConstants.CLOCK_TICK,
                HapticFeedbackConstants.FLAG_IGNORE_VIEW_SETTING,
            )
        }
    }
}
