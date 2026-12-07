package com.tigerime.android.ui.panel

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Color
import android.graphics.drawable.Drawable
import android.os.Handler
import android.os.Looper
import android.util.TypedValue
import android.view.Gravity
import android.view.KeyEvent
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import com.tigerime.android.ui.dp
import com.tigerime.android.ui.icons.TigerIcon
import com.tigerime.android.ui.icons.TigerIcons
import com.tigerime.android.ui.mediumSans
import com.tigerime.android.ui.performImeHaptic
import com.tigerime.android.ui.pressableBox
import com.tigerime.android.ui.theme.KeyboardPalette

class TextEditPanel(context: Context, private var palette: KeyboardPalette) : LinearLayout(context) {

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
    var hapticStrength: Int = 2
    var selectingMode: Boolean = false
        private set

    var bottomOffsetDp: Int = 0
        set(value) {
            val clamped = value.coerceIn(0, 36)
            if (field != clamped) { field = clamped; applyRootPadding() }
        }

    private val handler = Handler(Looper.getMainLooper())
    private var activeRepeatAction: (() -> Unit)? = null
    private val repeatRunnable = object : Runnable {
        override fun run() {
            val act = activeRepeatAction ?: return
            performImeHaptic(this@TextEditPanel, hapticStrength, tick = true)
            act()
            handler.postDelayed(this, 58L)
        }
    }

    private val funcButtons = ArrayList<TextView>()
    private val dpadButtons = ArrayList<TextView>()
    private val selectToggleBtn: TextView
    private val backspaceBtn: FrameLayout
    private val backspaceIconView: ImageView
    private val returnKeyboardBtn: TextView

    init {
        orientation = HORIZONTAL
        visibility = GONE
        layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
        applyRootPadding()

        val leftCol = makeColumn(1.0f, 6f)
        leftCol.addView(makeCell("全选", "全选文本") { listener?.onSelectAll() })
        selectToggleBtn = makeCell("选择", "切换文本选择锚点", registerGroup = 0) {
            selectingMode = !selectingMode
            styleSelectToggle()
        }
        leftCol.addView(selectToggleBtn)
        leftCol.addView(makeCell("复制", "复制选中内容") { listener?.onCopy(); resetSelectionAnchor() })
        leftCol.addView(makeCell("剪切", "剪切选中内容", isLast = true) { listener?.onCut(); resetSelectionAnchor() })

        val centerCol = makeColumn(2.0f, 6f)
        val topRow = makeRow().apply {
            addView(makeCell("行首", "跳至行首", horizontal = true, marginEndDp = 5f) { listener?.onMoveLineBoundary(false, selectingMode) })
            addView(makeCell("↑", "光标上移", weight = 1.2f, horizontal = true, marginEndDp = 5f, fontSp = 17f, repeatable = true, registerGroup = 2) {
                listener?.onCursorMove(KeyEvent.KEYCODE_DPAD_UP, selectingMode)
            })
            addView(makeCell("行尾", "跳至行尾", horizontal = true) { listener?.onMoveLineBoundary(true, selectingMode) })
        }
        val midRow = makeRow(1.35f).apply {
            addView(makeCell("←", "光标左移", horizontal = true, marginEndDp = 5f, fontSp = 19f, repeatable = true, registerGroup = 2) {
                listener?.onCursorMove(KeyEvent.KEYCODE_DPAD_LEFT, selectingMode)
            })
            addView(makeCell("→", "光标右移", horizontal = true, fontSp = 19f, repeatable = true, registerGroup = 2) {
                listener?.onCursorMove(KeyEvent.KEYCODE_DPAD_RIGHT, selectingMode)
            })
        }
        val botRow = makeRow(isLast = true).apply {
            addView(makeCell("↓", "光标下移", horizontal = true, fontSp = 17f, repeatable = true, registerGroup = 2) {
                listener?.onCursorMove(KeyEvent.KEYCODE_DPAD_DOWN, selectingMode)
            })
        }
        centerCol.addView(topRow); centerCol.addView(midRow); centerCol.addView(botRow)

        val rightCol = makeColumn(1.0f, 0f)
        backspaceIconView = ImageView(context).apply {
            layoutParams = FrameLayout.LayoutParams(dp(22f), dp(22f), Gravity.CENTER)
        }
        backspaceBtn = FrameLayout(context).apply {
            contentDescription = "退格删除"
            minimumHeight = dp(44f); minimumWidth = dp(44f)
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, 0, 1.15f).apply { bottomMargin = dp(5f) }
            addView(backspaceIconView)
            bindHoldRepeat(this) { listener?.onBackspace() }
        }
        rightCol.addView(backspaceBtn)
        rightCol.addView(makeCell("粘贴", "粘贴剪贴板内容", weight = 1.15f) { listener?.onPaste(); resetSelectionAnchor() })
        returnKeyboardBtn = makeCell("返回", "返回字母键盘", weight = 1.15f, isLast = true, registerGroup = 0) {
            resetSelectionAnchor()
            listener?.onClosePanel()
        }
        rightCol.addView(returnKeyboardBtn)

        addView(leftCol); addView(centerCol); addView(rightCol)
        applyPaletteColors()
    }

    private fun applyRootPadding() = setPadding(dp(6f), dp(6f), dp(6f), dp(6f + bottomOffsetDp))

    fun resetSelectionAnchor() {
        if (selectingMode) { selectingMode = false; styleSelectToggle() }
    }

    fun updatePalette(newPalette: KeyboardPalette) {
        palette = newPalette
        applyPaletteColors()
    }

    private fun makeColumn(weight: Float, marginEndDp: Float): LinearLayout = LinearLayout(context).apply {
        orientation = VERTICAL
        layoutParams = LayoutParams(0, LayoutParams.MATCH_PARENT, weight).apply {
            if (marginEndDp > 0f) marginEnd = dp(marginEndDp)
        }
    }

    private fun makeRow(weight: Float = 1f, isLast: Boolean = false): LinearLayout = LinearLayout(context).apply {
        orientation = HORIZONTAL
        layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, 0, weight).apply {
            if (!isLast) bottomMargin = dp(5f)
        }
    }

    private fun makeCell(
        label: String, desc: String, weight: Float = 1f, horizontal: Boolean = false,
        marginEndDp: Float = 0f, isLast: Boolean = false, fontSp: Float = 13.5f,
        repeatable: Boolean = false, registerGroup: Int = 1, onAction: () -> Unit,
    ): TextView = TextView(context).apply {
        text = label
        contentDescription = desc
        setTextSize(TypedValue.COMPLEX_UNIT_SP, fontSp)
        typeface = mediumSans
        gravity = Gravity.CENTER
        minHeight = dp(44f); minWidth = dp(44f)
        layoutParams = if (horizontal) {
            LayoutParams(0, LayoutParams.MATCH_PARENT, weight).apply { if (marginEndDp > 0f) marginEnd = dp(marginEndDp) }
        } else {
            LayoutParams(LayoutParams.MATCH_PARENT, 0, weight).apply { if (!isLast) bottomMargin = dp(5f) }
        }
        if (repeatable) bindHoldRepeat(this, onAction)
        else setOnClickListener { performImeHaptic(this@TextEditPanel, hapticStrength); onAction() }
        if (registerGroup == 1) funcButtons.add(this) else if (registerGroup == 2) dpadButtons.add(this)
    }

    @SuppressLint("ClickableViewAccessibility")
    private fun bindHoldRepeat(target: View, onStep: () -> Unit) {
        target.setOnTouchListener { v, ev ->
            when (ev.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    v.isPressed = true
                    performImeHaptic(this@TextEditPanel, hapticStrength)
                    onStep()
                    activeRepeatAction = onStep
                    handler.removeCallbacks(repeatRunnable)
                    handler.postDelayed(repeatRunnable, 340L)
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    v.isPressed = false
                    handler.removeCallbacks(repeatRunnable)
                    activeRepeatAction = null
                }
            }
            true
        }
    }

    override fun onDetachedFromWindow() {
        handler.removeCallbacks(repeatRunnable)
        activeRepeatAction = null
        super.onDetachedFromWindow()
    }

    private fun keyBox(fill: Int, pressedFill: Int): Drawable {
        val ring = if (palette.isDark && palette.keyTopRingHighlight != 0) palette.keyTopRingHighlight else Color.TRANSPARENT
        return pressableBox(fill, pressedFill, dp(7.5f), ring, 1)
    }

    private fun applyPaletteColors() {
        setBackgroundColor(palette.keyboardBg)
        for (btn in funcButtons) { btn.setTextColor(palette.textPrimary); btn.background = keyBox(palette.keyFuncBg, palette.keyFuncPressedBg) }
        for (btn in dpadButtons) { btn.setTextColor(palette.textPrimary); btn.background = keyBox(palette.keyAlphaBg, palette.keyAlphaPressedBg) }
        styleSelectToggle()
        backspaceBtn.background = keyBox(palette.keyFuncBg, palette.keyFuncPressedBg)
        backspaceIconView.setImageDrawable(TigerIcons.drawable(context, TigerIcon.BACKSPACE, palette.textPrimary, sizeDp = 21f))
        returnKeyboardBtn.setTextColor(palette.keyAccentText)
        returnKeyboardBtn.background = keyBox(palette.keyAccentBg, palette.keyAccentPressedBg)
    }

    private fun styleSelectToggle() {
        selectToggleBtn.isSelected = selectingMode
        if (selectingMode) {
            selectToggleBtn.text = "选择 · 开"
            selectToggleBtn.setTextColor(palette.accentPrimary)
            selectToggleBtn.background = pressableBox(
                palette.accentSoft, palette.candidatePressedBg, dp(7.5f),
                strokeColor = palette.accentPrimary, strokePx = dp(1f), overlayPressed = true,
            )
        } else {
            selectToggleBtn.text = "选择"
            selectToggleBtn.setTextColor(palette.textPrimary)
            selectToggleBtn.background = keyBox(palette.keyFuncBg, palette.keyFuncPressedBg)
        }
    }
}
