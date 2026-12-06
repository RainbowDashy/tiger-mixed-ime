package com.tigerime.android.ui.keyboard

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.media.AudioManager
import android.os.Handler
import android.os.Looper
import android.util.TypedValue
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.View
import com.tigerime.android.ui.theme.KeyboardPalette
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

class KeyboardView(
    context: Context,
    private var palette: KeyboardPalette,
) : View(context) {

    interface Listener {
        fun onTextInput(text: String)
        fun onBackspace()
        fun onClearPreedit()
        fun onSpace()
        fun onEnter()
        fun onMoveCursor(deltaChars: Int)
    }

    var listener: Listener? = null
    var hapticEnabled: Boolean = true
    var soundEnabled: Boolean = false
    var popupEnabled: Boolean = true

    var layer: KeyboardLayer = KeyboardLayer.QWERTY
        private set

    var shiftState: ShiftState = ShiftState.OFF
        private set

    var enterLabel: String = "⏎"
        set(value) {
            if (field != value) {
                field = value
                invalidate()
            }
        }

    var modeHintLabel: String = "虎码 · 混输"
        set(value) {
            if (field != value) {
                field = value
                invalidate()
            }
        }

    var keyboardHeightDp: Int = 226
        set(value) {
            val clamped = value.coerceIn(185, 290)
            if (field != clamped) {
                field = clamped
                requestLayout()
            }
        }

    private val density = resources.displayMetrics.density
    private fun dp(v: Float): Float = v * density
    private fun sp(v: Float): Float =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, v, resources.displayMetrics)

    private val computedKeys = ArrayList<ComputedKey>(40)
    private val keyCornerRadius = dp(7.5f)
    private val shadowOffsetY = dp(1.2f)
    private val flickThresholdPx = dp(22f)
    private val backspaceClearSwipePx = dp(38f)
    private val spaceCursorStepPx = dp(14f)

    private val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val keyPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val shadowPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val primaryTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        typeface = Typeface.create("sans-serif", Typeface.NORMAL)
    }
    private val subTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.RIGHT
        typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
    }
    private val popupFillPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val popupStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = dp(1f)
    }
    private val popupTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
    }

    private val tmpRect = RectF()
    private val handler = Handler(Looper.getMainLooper())
    private val audioManager = context.getSystemService(AudioManager::class.java)

    // Active pointer tracking (supports multi-touch rollover!)
    private var activePointerId: Int = MotionEvent.INVALID_POINTER_ID
    private var activeKey: ComputedKey? = null
    private var downX: Float = 0f
    private var downY: Float = 0f
    private var curX: Float = 0f
    private var curY: Float = 0f
    private var isFlickingUp: Boolean = false
    private var spaceScrubConsumed: Boolean = false
    private var spaceAccumulatedSteps: Int = 0
    private var backspaceRepeated: Boolean = false
    private var lastShiftTapMs: Long = 0L

    private val backspaceRepeatRunnable = object : Runnable {
        override fun run() {
            if (activeKey?.spec?.role == KeyRole.Backspace) {
                backspaceRepeated = true
                performTapFeedback()
                listener?.onBackspace()
                handler.postDelayed(this, 52L)
            }
        }
    }

    fun updatePalette(newPalette: KeyboardPalette) {
        palette = newPalette
        invalidate()
    }

    fun setKeyboardLayer(newLayer: KeyboardLayer) {
        if (layer != newLayer) {
            cancelActiveGesture()
            layer = newLayer
            if (newLayer != KeyboardLayer.QWERTY) {
                shiftState = ShiftState.OFF
            }
            rebuildKeyGeometry(width, height)
            invalidate()
        }
    }

    fun resetShiftIfSingle() {
        if (shiftState == ShiftState.SINGLE) {
            shiftState = ShiftState.OFF
            invalidate()
        }
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val widthSize = MeasureSpec.getSize(widthMeasureSpec)
        val desiredHeight = dp(keyboardHeightDp.toFloat()).toInt()
        val resolvedHeight = resolveSize(desiredHeight, heightMeasureSpec)
        setMeasuredDimension(widthSize, resolvedHeight)
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        rebuildKeyGeometry(w, h)
    }

    private fun rebuildKeyGeometry(viewWidth: Int, viewHeight: Int) {
        computedKeys.clear()
        if (viewWidth <= 0 || viewHeight <= 0) return

        val rows = KeyboardLayouts.rowsFor(layer)
        val rowCount = rows.size
        val padTop = dp(5f)
        val padBottom = dp(6f)
        val padH = dp(4f)
        val gapX = dp(5f)
        val gapY = dp(7f)

        val usableHeight = max(1f, viewHeight - padTop - padBottom)
        val rowSlotH = usableHeight / rowCount

        for ((rowIdx, rowSpecs) in rows.withIndex()) {
            val totalWeight = rowSpecs.fold(0f) { acc, s -> acc + s.weight }
            // Subtle 4.5% horizontal centering on standard 9-key home row (`a..l`)
            val extraRowInset = if (layer == KeyboardLayer.QWERTY && rowIdx == 1) {
                viewWidth * 0.045f
            } else {
                0f
            }
            val rowLeft = padH + extraRowInset
            val rowRight = viewWidth - padH - extraRowInset
            val usableRowW = max(1f, rowRight - rowLeft)

            val slotTop = padTop + rowIdx * rowSlotH
            val slotBottom = slotTop + rowSlotH
            val visualTop = slotTop + gapY * 0.5f
            val visualBottom = slotBottom - gapY * 0.5f

            var cursorX = rowLeft
            for ((colIdx, spec) in rowSpecs.withIndex()) {
                val slotW = usableRowW * (spec.weight / totalWeight)
                val slotLeft = cursorX
                val slotRight = cursorX + slotW
                cursorX = slotRight

                val visualBounds = RectF(
                    slotLeft + gapX * 0.5f,
                    visualTop,
                    slotRight - gapX * 0.5f,
                    visualBottom,
                )
                // Hit bounds cover full edge-to-edge slot (including outer margins on edge keys!)
                val hitBounds = RectF(
                    if (colIdx == 0) 0f else slotLeft,
                    if (rowIdx == 0) 0f else slotTop,
                    if (colIdx == rowSpecs.lastIndex) viewWidth.toFloat() else slotRight,
                    if (rowIdx == rows.lastIndex) viewHeight.toFloat() else slotBottom,
                )
                computedKeys.add(ComputedKey(spec, visualBounds, hitBounds))
            }
        }
    }

    private fun findKeyAt(x: Float, y: Float): ComputedKey? {
        val clampedX = x.coerceIn(0f, max(0f, width - 1f))
        val clampedY = y.coerceIn(0f, max(0f, height - 1f))
        for (k in computedKeys) {
            if (k.hitBounds.contains(clampedX, clampedY)) {
                return k
            }
        }
        return null
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        bgPaint.color = palette.keyboardBg
        canvas.drawRect(0f, 0f, width.toFloat(), height.toFloat(), bgPaint)

        for (ck in computedKeys) {
            val isPressed = ck === activeKey
            drawSingleKey(canvas, ck, isPressed)
        }

        // Floating key preview bubble for active character/symbol key
        if (popupEnabled) {
            val pressed = activeKey
            if (pressed != null && pressed.spec.role is KeyRole.Text) {
                drawKeyPopup(canvas, pressed, pressed.spec.role)
            }
        }
    }

    private fun drawSingleKey(canvas: Canvas, ck: ComputedKey, isPressed: Boolean) {
        val b = ck.bounds
        val role = ck.spec.role

        // Subtle bottom drop shadow on unpressed keys for tactile depth
        if (!isPressed) {
            shadowPaint.color = palette.keyShadow
            tmpRect.set(b.left, b.top + shadowOffsetY, b.right, b.bottom + shadowOffsetY)
            canvas.drawRoundRect(tmpRect, keyCornerRadius, keyCornerRadius, shadowPaint)
        }

        keyPaint.color = when (role) {
            is KeyRole.Enter -> if (isPressed) palette.keyAccentPressedBg else palette.keyAccentBg
            is KeyRole.Shift -> when {
                shiftState != ShiftState.OFF -> palette.accentAmberSoft
                isPressed -> palette.keyFuncPressedBg
                else -> palette.keyFuncBg
            }
            is KeyRole.Backspace, is KeyRole.SwitchLayer ->
                if (isPressed) palette.keyFuncPressedBg else palette.keyFuncBg
            is KeyRole.Space ->
                if (isPressed) palette.keyAlphaPressedBg else palette.keyAlphaBg
            is KeyRole.Text -> if (role.isFunctionTone) {
                if (isPressed) palette.keyFuncPressedBg else palette.keyFuncBg
            } else {
                if (isPressed) palette.keyAlphaPressedBg else palette.keyAlphaBg
            }
        }
        canvas.drawRoundRect(b, keyCornerRadius, keyCornerRadius, keyPaint)

        // Sub-hint (flick-up symbol in top-right corner)
        if (role is KeyRole.Text && !role.subHint.isNullOrEmpty()) {
            subTextPaint.textSize = sp(9.5f)
            subTextPaint.color = if (isPressed && isFlickingUp) palette.accentAmber else palette.textHint
            canvas.drawText(
                role.subHint,
                b.right - dp(4.5f),
                b.top + dp(11.5f),
                subTextPaint,
            )
        }

        // Primary label
        val label = resolvePrimaryLabel(role)
        primaryTextPaint.textSize = when (role) {
            is KeyRole.Space -> sp(12.5f)
            is KeyRole.SwitchLayer -> sp(13.5f)
            is KeyRole.Enter -> if (label.length > 2) sp(13.5f) else sp(16.5f)
            is KeyRole.Shift, is KeyRole.Backspace -> sp(17f)
            is KeyRole.Text -> if (layer == KeyboardLayer.NUMPAD) sp(21f) else sp(19f)
        }
        primaryTextPaint.color = when (role) {
            is KeyRole.Enter -> palette.keyAccentText
            is KeyRole.Shift -> if (shiftState != ShiftState.OFF) palette.accentAmber else palette.textPrimary
            is KeyRole.Space -> palette.textSecondary
            else -> palette.textPrimary
        }

        val textOffsetY = (primaryTextPaint.descent() + primaryTextPaint.ascent()) * 0.5f
        val centerY = if (role is KeyRole.Text && !role.subHint.isNullOrEmpty() && layer == KeyboardLayer.QWERTY) {
            b.centerY() + dp(2f)
        } else {
            b.centerY()
        }
        canvas.drawText(label, b.centerX(), centerY - textOffsetY, primaryTextPaint)
    }

    private fun drawKeyPopup(canvas: Canvas, ck: ComputedKey, role: KeyRole.Text) {
        val b = ck.bounds
        val previewLabel = if (isFlickingUp && !role.flickUp.isNullOrEmpty()) {
            role.flickUp
        } else {
            resolveTextOutput(role, useFlick = false)
        }
        val popW = max(b.width() * 1.24f, dp(44f))
        val popH = dp(50f)
        val left = (b.centerX() - popW * 0.5f).coerceIn(dp(4f), width - popW - dp(4f))
        val top = max(dp(2f), b.top - popH - dp(6f))
        tmpRect.set(left, top, left + popW, top + popH)

        popupFillPaint.color = palette.popupBg
        popupStrokePaint.color = if (isFlickingUp) palette.accentAmber else palette.popupBorder
        canvas.drawRoundRect(tmpRect, dp(10f), dp(10f), popupFillPaint)
        canvas.drawRoundRect(tmpRect, dp(10f), dp(10f), popupStrokePaint)

        popupTextPaint.textSize = sp(24f)
        popupTextPaint.color = if (isFlickingUp) palette.accentAmber else palette.textPrimary
        val textOffsetY = (popupTextPaint.descent() + popupTextPaint.ascent()) * 0.5f
        canvas.drawText(previewLabel, tmpRect.centerX(), tmpRect.centerY() - textOffsetY, popupTextPaint)
    }

    private fun resolvePrimaryLabel(role: KeyRole): String = when (role) {
        is KeyRole.Text -> {
            if (layer == KeyboardLayer.QWERTY && role.primary.length == 1 && role.primary[0].isLetter()) {
                if (shiftState != ShiftState.OFF) role.primary.uppercase() else role.primary
            } else {
                role.primary
            }
        }
        KeyRole.Shift -> when (shiftState) {
            ShiftState.OFF -> "⇧"
            ShiftState.SINGLE -> "⬆"
            ShiftState.CAPS_LOCK -> "⇪"
        }
        KeyRole.Backspace -> "⌫"
        KeyRole.Space -> modeHintLabel
        KeyRole.Enter -> enterLabel
        is KeyRole.SwitchLayer -> role.label
    }

    private fun resolveTextOutput(role: KeyRole.Text, useFlick: Boolean): String {
        if (useFlick && !role.flickUp.isNullOrEmpty()) {
            return role.flickUp
        }
        if (layer == KeyboardLayer.QWERTY && role.primary.length == 1 && role.primary[0].isLetter()) {
            return if (shiftState != ShiftState.OFF) role.primary.uppercase() else role.primary
        }
        return role.primary
    }

    @SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(event: MotionEvent): Boolean {
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                val pointerId = event.getPointerId(0)
                startTrackingPointer(pointerId, event.getX(0), event.getY(0))
                return true
            }

            MotionEvent.ACTION_POINTER_DOWN -> {
                // Multi-touch rollover: commit previous finger's pending key immediately so fast
                // two-thumb typing never drops or reorders strokes!
                if (activePointerId != MotionEvent.INVALID_POINTER_ID) {
                    commitActivePointerKey()
                }
                val newIndex = event.actionIndex
                val newPointerId = event.getPointerId(newIndex)
                startTrackingPointer(newPointerId, event.getX(newIndex), event.getY(newIndex))
                return true
            }

            MotionEvent.ACTION_MOVE -> {
                val idx = event.findPointerIndex(activePointerId)
                if (idx < 0) return true
                curX = event.getX(idx)
                curY = event.getY(idx)
                val key = activeKey ?: return true
                val dx = curX - downX
                val dy = curY - downY

                when (val role = key.spec.role) {
                    is KeyRole.Space -> {
                        val steps = (dx / spaceCursorStepPx).toInt()
                        if (steps != spaceAccumulatedSteps) {
                            spaceScrubConsumed = true
                            val delta = steps - spaceAccumulatedSteps
                            spaceAccumulatedSteps = steps
                            performTickFeedback()
                            listener?.onMoveCursor(delta)
                        }
                    }
                    is KeyRole.Backspace -> {
                        if (!backspaceRepeated && dx < -backspaceClearSwipePx && abs(dx) > abs(dy)) {
                            handler.removeCallbacks(backspaceRepeatRunnable)
                            backspaceRepeated = true
                            performTapFeedback()
                            listener?.onClearPreedit()
                        }
                    }
                    is KeyRole.Text -> {
                        val nextFlick = !role.flickUp.isNullOrEmpty() &&
                            dy < -flickThresholdPx &&
                            abs(dy) > abs(dx) * 0.85f
                        if (nextFlick != isFlickingUp) {
                            isFlickingUp = nextFlick
                            if (nextFlick) performTickFeedback()
                            invalidate()
                        } else if (!nextFlick && !key.hitBounds.contains(curX, curY)) {
                            // Allow horizontal slide onto neighbor key when not flicking up
                            val neighbor = findKeyAt(curX, curY)
                            if (neighbor != null && neighbor !== activeKey && neighbor.spec.role is KeyRole.Text) {
                                activeKey = neighbor
                                downX = curX
                                downY = curY
                                invalidate()
                            }
                        }
                    }
                    else -> {}
                }
                return true
            }

            MotionEvent.ACTION_POINTER_UP -> {
                val upIndex = event.actionIndex
                val upId = event.getPointerId(upIndex)
                if (upId == activePointerId) {
                    curX = event.getX(upIndex)
                    curY = event.getY(upIndex)
                    commitActivePointerKey()
                }
                return true
            }

            MotionEvent.ACTION_UP -> {
                val idx = event.findPointerIndex(activePointerId)
                if (idx >= 0) {
                    curX = event.getX(idx)
                    curY = event.getY(idx)
                }
                commitActivePointerKey()
                return true
            }

            MotionEvent.ACTION_CANCEL -> {
                cancelActiveGesture()
                return true
            }
        }
        return super.onTouchEvent(event)
    }

    private fun startTrackingPointer(pointerId: Int, x: Float, y: Float) {
        handler.removeCallbacks(backspaceRepeatRunnable)
        activePointerId = pointerId
        downX = x
        downY = y
        curX = x
        curY = y
        isFlickingUp = false
        spaceScrubConsumed = false
        spaceAccumulatedSteps = 0
        backspaceRepeated = false
        activeKey = findKeyAt(x, y)

        if (activeKey != null) {
            performTapFeedback()
            if (activeKey?.spec?.role == KeyRole.Backspace) {
                handler.postDelayed(backspaceRepeatRunnable, 380L)
            }
        }
        invalidate()
    }

    private fun commitActivePointerKey() {
        handler.removeCallbacks(backspaceRepeatRunnable)
        val key = activeKey
        val flick = isFlickingUp
        val scrubConsumed = spaceScrubConsumed
        val bsConsumed = backspaceRepeated

        activePointerId = MotionEvent.INVALID_POINTER_ID
        activeKey = null
        isFlickingUp = false
        spaceScrubConsumed = false
        spaceAccumulatedSteps = 0
        backspaceRepeated = false
        invalidate()

        if (key == null) return

        when (val role = key.spec.role) {
            is KeyRole.Text -> {
                val out = resolveTextOutput(role, useFlick = flick)
                if (!flick && shiftState == ShiftState.SINGLE && out.length == 1 && out[0].isLetter()) {
                    shiftState = ShiftState.OFF
                }
                listener?.onTextInput(out)
            }
            KeyRole.Shift -> {
                val now = System.currentTimeMillis()
                shiftState = when (shiftState) {
                    ShiftState.OFF -> {
                        lastShiftTapMs = now
                        ShiftState.SINGLE
                    }
                    ShiftState.SINGLE -> {
                        if (now - lastShiftTapMs <= 340L) ShiftState.CAPS_LOCK else ShiftState.OFF
                    }
                    ShiftState.CAPS_LOCK -> ShiftState.OFF
                }
                invalidate()
            }
            KeyRole.Backspace -> {
                if (!bsConsumed) {
                    listener?.onBackspace()
                }
            }
            KeyRole.Space -> {
                if (!scrubConsumed) {
                    listener?.onSpace()
                }
            }
            KeyRole.Enter -> listener?.onEnter()
            is KeyRole.SwitchLayer -> setKeyboardLayer(role.target)
        }
    }

    private fun cancelActiveGesture() {
        handler.removeCallbacks(backspaceRepeatRunnable)
        activePointerId = MotionEvent.INVALID_POINTER_ID
        activeKey = null
        isFlickingUp = false
        spaceScrubConsumed = false
        spaceAccumulatedSteps = 0
        backspaceRepeated = false
        invalidate()
    }

    private fun performTapFeedback() {
        if (hapticEnabled) {
            performHapticFeedback(
                HapticFeedbackConstants.KEYBOARD_TAP,
                HapticFeedbackConstants.FLAG_IGNORE_VIEW_SETTING,
            )
        }
        if (soundEnabled) {
            audioManager?.playSoundEffect(AudioManager.FX_KEYPRESS_STANDARD)
        }
    }

    private fun performTickFeedback() {
        if (hapticEnabled) {
            performHapticFeedback(
                HapticFeedbackConstants.CLOCK_TICK,
                HapticFeedbackConstants.FLAG_IGNORE_VIEW_SETTING,
            )
        }
    }
}
