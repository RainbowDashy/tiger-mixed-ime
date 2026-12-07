package com.tigerime.android.ui.keyboard

import android.animation.ValueAnimator
import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Typeface
import android.media.AudioManager
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.util.TypedValue
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.View
import com.tigerime.android.ui.icons.TigerIcon
import com.tigerime.android.ui.icons.TigerIcons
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
        fun onSwitchInputMethod()
        fun onOneHandedModeChanged(newMode: String)
    }

    var listener: Listener? = null

    /** `0` = off, `1` = light tick, `2` = system tap (default), `3` = crisp click. */
    var hapticStrength: Int = 2
    var hapticEnabled: Boolean
        get() = hapticStrength > 0
        set(value) {
            hapticStrength = if (value) max(1, hapticStrength) else 0
        }

    var soundEnabled: Boolean = false
    var popupEnabled: Boolean = true
    var longPressDelayMs: Long = 260L
        set(value) {
            field = value.coerceIn(180L, 480L)
        }

    var showNumberRow: Boolean = false
        set(value) {
            if (field != value) {
                field = value
                rebuildKeyGeometry(width, height)
                requestLayout()
                invalidate()
            }
        }

    /** `"off"` | `"left"` | `"right"` */
    var oneHandedMode: String = "off"
        set(value) {
            val normalized = if (value == "left" || value == "right") value else "off"
            if (field != normalized) {
                cancelActiveGesture()
                field = normalized
                rebuildKeyGeometry(width, height)
                invalidate()
            }
        }

    var isComposing: Boolean = false
        set(value) {
            if (field != value) {
                field = value
                invalidate()
            }
        }

    var layer: KeyboardLayer = KeyboardLayer.QWERTY
        private set

    var shiftState: ShiftState = ShiftState.OFF
        private set

    var enterIconKind: EnterIconKind = EnterIconKind.RETURN
        set(value) {
            if (field != value) {
                field = value
                invalidate()
            }
        }

    var enterLabel: String = ""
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

    var keyboardHeightDp: Int = 224
        set(value) {
            val clamped = value.coerceIn(185, 300)
            if (field != clamped) {
                field = clamped
                requestLayout()
            }
        }

    var bottomOffsetDp: Int = 0
        set(value) {
            val clamped = value.coerceIn(0, 36)
            if (field != clamped) {
                field = clamped
                rebuildKeyGeometry(width, height)
                requestLayout()
                invalidate()
            }
        }

    private val density = resources.displayMetrics.density
    private fun dp(v: Float): Float = v * density
    private fun sp(v: Float): Float =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, v, resources.displayMetrics)

    private val computedKeys = ArrayList<ComputedKey>(52)
    private val oneHandFlipBounds = RectF()
    private val oneHandExpandBounds = RectF()
    private var activeGutterAction: Int = 0 // 0 = none, 1 = flip, 2 = expand

    private val keyCornerRadius = dp(7.5f)
    private val shadowOffsetY = dp(1.15f)
    private val pressDepressY = dp(0.75f)
    private val flickThresholdPx = dp(20f)
    private val backspaceClearSwipePx = dp(34f)
    private val backspaceScrubStepPx = dp(16f)
    private val spaceScrubActivationPx = dp(18f)
    private val spaceCursorStepPx = dp(11.5f)
    private val stationarySlopPx = dp(10f)

    private val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val keyPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val shadowPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val ringPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = max(1f, dp(0.65f))
    }
    private val iconStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val iconFillPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val scratchPath = Path()
    private val scratchRect = RectF()

    private val primaryTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        typeface = Typeface.create("sans-serif", Typeface.NORMAL)
    }
    private val mediumTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
    }
    private val subTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.RIGHT
        typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
    }
    private val popupFillPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val popupShadowPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val popupStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = max(1f, dp(0.8f))
    }
    private val popupTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
    }

    private val tmpRect = RectF()
    private val handler = Handler(Looper.getMainLooper())
    private val audioManager = context.getSystemService(AudioManager::class.java)
    private val vibrator: Vibrator? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
        context.getSystemService(VibratorManager::class.java)?.defaultVibrator
    } else {
        @Suppress("DEPRECATION")
        context.getSystemService(Vibrator::class.java)
    }

    // Active pointer tracking (supports multi-touch rollover!)
    private var activePointerId: Int = MotionEvent.INVALID_POINTER_ID
    private var activeKey: ComputedKey? = null
    private var downX: Float = 0f
    private var downY: Float = 0f
    private var curX: Float = 0f
    private var curY: Float = 0f
    private var isFlickingUp: Boolean = false

    // Long-press multi-symbol rail state
    private var isLongPressRailOpen: Boolean = false
    private var longPressRailIndex: Int = 0

    // Spacebar cursor trackpad state
    private var spaceScrubActive: Boolean = false
    private var spaceScrubAnchorX: Float = 0f
    private var spaceAccumulatedSteps: Int = 0
    private var spaceLastDeltaDir: Int = 0
    private var spaceLongPressConsumed: Boolean = false

    // Backspace hold & scrub state
    private var backspaceRepeated: Boolean = false
    private var backspaceRepeatCount: Int = 0
    private var backspaceScrubSteps: Int = 0

    private var lastShiftTapMs: Long = 0L

    // Subtle 85ms keycap release fade (respects reduced-motion setting)
    private var releasingKey: ComputedKey? = null
    private var releaseProgress: Float = 0f
    private val releaseAnimator = ValueAnimator.ofFloat(1f, 0f).apply {
        duration = 85L
        addUpdateListener { anim ->
            releaseProgress = anim.animatedValue as Float
            if (releaseProgress <= 0.02f) {
                releasingKey = null
            }
            invalidate()
        }
    }

    private val backspaceRepeatRunnable = object : Runnable {
        override fun run() {
            if (activeKey?.spec?.role == KeyRole.Backspace) {
                backspaceRepeated = true
                backspaceRepeatCount++
                performTickFeedback()
                listener?.onBackspace()
                val nextInterval = if (backspaceRepeatCount > 14) 32L else 54L
                handler.postDelayed(this, nextInterval)
            }
        }
    }

    private val keyLongPressRunnable = Runnable {
        val key = activeKey ?: return@Runnable
        val moved = max(abs(curX - downX), abs(curY - downY))
        if (moved > flickThresholdPx) return@Runnable

        when (val role = key.spec.role) {
            is KeyRole.Text -> {
                if (role.longPressOptions.isNotEmpty()) {
                    isLongPressRailOpen = true
                    longPressRailIndex = 0
                    performTickFeedback()
                    invalidate()
                } else if (!role.flickUp.isNullOrEmpty() && !isFlickingUp) {
                    isFlickingUp = true
                    performTickFeedback()
                    invalidate()
                }
            }
            KeyRole.Space -> {
                if (!isComposing && !spaceScrubActive && moved < stationarySlopPx) {
                    spaceLongPressConsumed = true
                    performTapFeedback()
                    listener?.onSwitchInputMethod()
                }
            }
            else -> {}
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
            requestLayout()
            invalidate()
        }
    }

    fun resetShiftIfSingle() {
        if (shiftState == ShiftState.SINGLE) {
            shiftState = ShiftState.OFF
            invalidate()
        }
    }

    private fun effectiveKeyboardHeightDp(): Int {
        val rowBonus = if (layer == KeyboardLayer.QWERTY && showNumberRow) 36 else 0
        return keyboardHeightDp + rowBonus + bottomOffsetDp
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val widthSize = MeasureSpec.getSize(widthMeasureSpec)
        val desiredHeight = dp(effectiveKeyboardHeightDp().toFloat()).toInt()
        val resolvedHeight = resolveSize(desiredHeight, heightMeasureSpec)
        setMeasuredDimension(widthSize, resolvedHeight)
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        rebuildKeyGeometry(w, h)
    }

    private fun rebuildKeyGeometry(viewWidth: Int, viewHeight: Int) {
        computedKeys.clear()
        oneHandFlipBounds.setEmpty()
        oneHandExpandBounds.setEmpty()
        if (viewWidth <= 0 || viewHeight <= 0) return

        val isLandscape = resources.configuration.orientation ==
            android.content.res.Configuration.ORIENTATION_LANDSCAPE
        val activeOneHand = if (!isLandscape && (oneHandedMode == "left" || oneHandedMode == "right")) {
            oneHandedMode
        } else {
            "off"
        }

        val gridLeft: Float
        val gridRight: Float
        if (activeOneHand == "left") {
            gridLeft = 0f
            gridRight = viewWidth * 0.82f
            layoutOneHandGutter(gutterLeft = gridRight, gutterRight = viewWidth.toFloat(), viewHeight = viewHeight)
        } else if (activeOneHand == "right") {
            gridLeft = viewWidth * 0.18f
            gridRight = viewWidth.toFloat()
            layoutOneHandGutter(gutterLeft = 0f, gutterRight = gridLeft, viewHeight = viewHeight)
        } else {
            gridLeft = 0f
            gridRight = viewWidth.toFloat()
        }

        val gridWidth = max(1f, gridRight - gridLeft)
        val rows = KeyboardLayouts.rowsFor(layer, showNumberRow)
        val rowCount = rows.size
        val padTop = dp(5f)
        val padBottom = dp(6f + bottomOffsetDp)
        val padH = dp(4f)
        val gapX = dp(5f)
        val gapY = if (rowCount >= 5) dp(6f) else dp(7f)

        val usableHeight = max(1f, viewHeight - padTop - padBottom)
        val rowSlotH = usableHeight / rowCount
        val homeRowIdx = if (layer == KeyboardLayer.QWERTY && showNumberRow) 2 else 1

        for ((rowIdx, rowSpecs) in rows.withIndex()) {
            val totalWeight = rowSpecs.fold(0f) { acc, s -> acc + s.weight }
            val extraRowInset = if (layer == KeyboardLayer.QWERTY && rowIdx == homeRowIdx) {
                gridWidth * 0.045f
            } else {
                0f
            }
            val rowLeft = gridLeft + padH + extraRowInset
            val rowRight = gridRight - padH - extraRowInset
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
                val hitBounds = RectF(
                    if (colIdx == 0) gridLeft else slotLeft,
                    if (rowIdx == 0) 0f else slotTop,
                    if (colIdx == rowSpecs.lastIndex) gridRight else slotRight,
                    if (rowIdx == rows.lastIndex) viewHeight.toFloat() else slotBottom,
                )
                computedKeys.add(ComputedKey(spec, visualBounds, hitBounds))
            }
        }
    }

    private fun layoutOneHandGutter(gutterLeft: Float, gutterRight: Float, viewHeight: Int) {
        val cx = (gutterLeft + gutterRight) * 0.5f
        val btnSize = min(dp(46f), max(dp(38f), (gutterRight - gutterLeft) - dp(10f)))
        val half = btnSize * 0.5f
        val cy = (viewHeight - dp(bottomOffsetDp.toFloat())) * 0.5f
        val gap = dp(10f)
        oneHandExpandBounds.set(cx - half, cy - gap * 0.5f - btnSize, cx + half, cy - gap * 0.5f)
        oneHandFlipBounds.set(cx - half, cy + gap * 0.5f, cx + half, cy + gap * 0.5f + btnSize)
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

    private fun findGutterActionAt(x: Float, y: Float): Int {
        if (!oneHandFlipBounds.isEmpty && oneHandFlipBounds.contains(x, y)) return 1
        if (!oneHandExpandBounds.isEmpty && oneHandExpandBounds.contains(x, y)) return 2
        return 0
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        bgPaint.color = palette.keyboardBg
        canvas.drawRect(0f, 0f, width.toFloat(), height.toFloat(), bgPaint)

        for (ck in computedKeys) {
            val pressAmount = when {
                ck === activeKey -> 1f
                ck === releasingKey -> releaseProgress
                else -> 0f
            }
            drawSingleKey(canvas, ck, ck === activeKey, pressAmount)
        }

        if (!oneHandFlipBounds.isEmpty) {
            drawOneHandGutter(canvas)
        }

        val pressed = activeKey
        if (pressed != null && pressed.spec.role is KeyRole.Text) {
            if (isLongPressRailOpen && pressed.spec.role.longPressOptions.isNotEmpty()) {
                drawLongPressRail(canvas, pressed, pressed.spec.role.longPressOptions)
            } else if (popupEnabled) {
                drawKeyPopup(canvas, pressed, pressed.spec.role)
            }
        }
    }

    private fun drawOneHandGutter(canvas: Canvas) {
        val iconSize = dp(20f)
        val strokeW = dp(1.85f)

        // Expand full-width button
        keyPaint.color = if (activeGutterAction == 2) palette.keyFuncPressedBg else palette.keyFuncBg
        canvas.drawRoundRect(oneHandExpandBounds, dp(12f), dp(12f), keyPaint)
        TigerIcons.drawCentered(
            canvas = canvas,
            icon = TigerIcon.EXPAND_FULL,
            cx = oneHandExpandBounds.centerX(),
            cy = oneHandExpandBounds.centerY(),
            sizePx = iconSize,
            color = palette.textPrimary,
            strokeWidthPx = strokeW,
            strokePaint = iconStrokePaint,
            fillPaint = iconFillPaint,
            scratchPath = scratchPath,
            scratchRect = scratchRect,
        )

        // Flip left/right hand button
        keyPaint.color = if (activeGutterAction == 1) palette.keyFuncPressedBg else palette.keyFuncBg
        canvas.drawRoundRect(oneHandFlipBounds, dp(12f), dp(12f), keyPaint)
        val flipIcon = if (oneHandedMode == "left") TigerIcon.CHEVRON_RIGHT else TigerIcon.CHEVRON_LEFT
        TigerIcons.drawCentered(
            canvas = canvas,
            icon = flipIcon,
            cx = oneHandFlipBounds.centerX(),
            cy = oneHandFlipBounds.centerY(),
            sizePx = iconSize,
            color = palette.accentPrimary,
            strokeWidthPx = strokeW,
            strokePaint = iconStrokePaint,
            fillPaint = iconFillPaint,
            scratchPath = scratchPath,
            scratchRect = scratchRect,
        )
    }

    private fun drawSingleKey(
        canvas: Canvas,
        ck: ComputedKey,
        isActive: Boolean,
        pressAmount: Float,
    ) {
        val rawBounds = ck.bounds
        val role = ck.spec.role
        val dy = pressDepressY * pressAmount

        // Light mode: subtle ambient bottom elevation shadow that collapses as key depresses
        if (!palette.isDark && pressAmount < 0.95f && palette.keyElevationShadow != 0) {
            shadowPaint.color = palette.keyElevationShadow
            shadowPaint.alpha = ((shadowPaint.alpha) * (1f - pressAmount)).toInt()
            tmpRect.set(
                rawBounds.left,
                rawBounds.top + shadowOffsetY,
                rawBounds.right,
                rawBounds.bottom + shadowOffsetY,
            )
            canvas.drawRoundRect(tmpRect, keyCornerRadius, keyCornerRadius, shadowPaint)
        }

        tmpRect.set(rawBounds.left, rawBounds.top + dy, rawBounds.right, rawBounds.bottom + dy)
        val isPressedVisual = pressAmount > 0.35f

        keyPaint.color = when (role) {
            is KeyRole.Enter -> if (isComposing) {
                if (isPressedVisual) palette.keyAlphaPressedBg else palette.keyComposingEnterBg
            } else {
                if (isPressedVisual) palette.keyAccentPressedBg else palette.keyAccentBg
            }
            is KeyRole.Shift -> when {
                shiftState != ShiftState.OFF -> palette.accentSoft
                isPressedVisual -> palette.keyFuncPressedBg
                else -> palette.keyFuncBg
            }
            is KeyRole.Backspace, is KeyRole.SwitchLayer ->
                if (isPressedVisual) palette.keyFuncPressedBg else palette.keyFuncBg
            is KeyRole.Space ->
                if (isPressedVisual || spaceScrubActive) palette.keyAlphaPressedBg else palette.keyAlphaBg
            is KeyRole.Text -> if (role.isFunctionTone) {
                if (isPressedVisual) palette.keyFuncPressedBg else palette.keyFuncBg
            } else {
                if (isPressedVisual) palette.keyAlphaPressedBg else palette.keyAlphaBg
            }
        }
        canvas.drawRoundRect(tmpRect, keyCornerRadius, keyCornerRadius, keyPaint)

        if (palette.isDark && !isPressedVisual && palette.keyTopRingHighlight != 0) {
            ringPaint.color = palette.keyTopRingHighlight
            canvas.drawRoundRect(tmpRect, keyCornerRadius, keyCornerRadius, ringPaint)
        }

        // Sub-hint (flick-up / hold secondary symbol in top-right corner)
        if (role is KeyRole.Text && !role.subHint.isNullOrEmpty()) {
            subTextPaint.textSize = sp(9.5f)
            subTextPaint.color = if (isActive && isFlickingUp) palette.accentPrimary else palette.textHint
            canvas.drawText(
                role.subHint,
                tmpRect.right - dp(4.5f),
                tmpRect.top + dp(11.2f),
                subTextPaint,
            )
        }

        // Draw crisp vector icon OR typographic label
        when (role) {
            KeyRole.Shift -> {
                val shiftIcon = when (shiftState) {
                    ShiftState.OFF -> TigerIcon.SHIFT_OFF
                    ShiftState.SINGLE -> TigerIcon.SHIFT_SINGLE
                    ShiftState.CAPS_LOCK -> TigerIcon.SHIFT_CAPS
                }
                val tint = if (shiftState != ShiftState.OFF) palette.accentPrimary else palette.textPrimary
                TigerIcons.drawCentered(
                    canvas = canvas,
                    icon = shiftIcon,
                    cx = tmpRect.centerX(),
                    cy = tmpRect.centerY(),
                    sizePx = dp(20f),
                    color = tint,
                    strokeWidthPx = dp(1.85f),
                    strokePaint = iconStrokePaint,
                    fillPaint = iconFillPaint,
                    scratchPath = scratchPath,
                    scratchRect = scratchRect,
                )
            }

            KeyRole.Backspace -> {
                TigerIcons.drawCentered(
                    canvas = canvas,
                    icon = TigerIcon.BACKSPACE,
                    cx = tmpRect.centerX(),
                    cy = tmpRect.centerY(),
                    sizePx = dp(21f),
                    color = palette.textPrimary,
                    strokeWidthPx = dp(1.8f),
                    strokePaint = iconStrokePaint,
                    fillPaint = iconFillPaint,
                    scratchPath = scratchPath,
                    scratchRect = scratchRect,
                )
            }

            KeyRole.Enter -> {
                if (isComposing) {
                    // Distinct subdued raw-ASCII commit affordance while composing
                    mediumTextPaint.textSize = sp(12.5f)
                    mediumTextPaint.color = palette.keyComposingEnterText
                    val offY = (mediumTextPaint.descent() + mediumTextPaint.ascent()) * 0.5f
                    canvas.drawText("原码", tmpRect.centerX(), tmpRect.centerY() - offY, mediumTextPaint)
                } else if (enterLabel.isNotEmpty()) {
                    mediumTextPaint.textSize = sp(13.5f)
                    mediumTextPaint.color = palette.keyAccentText
                    val offY = (mediumTextPaint.descent() + mediumTextPaint.ascent()) * 0.5f
                    canvas.drawText(enterLabel, tmpRect.centerX(), tmpRect.centerY() - offY, mediumTextPaint)
                } else {
                    val icon = when (enterIconKind) {
                        EnterIconKind.SEARCH -> TigerIcon.ENTER_SEARCH
                        EnterIconKind.SEND -> TigerIcon.ENTER_SEND
                        EnterIconKind.GO, EnterIconKind.NEXT -> TigerIcon.ENTER_NEXT
                        EnterIconKind.DONE -> TigerIcon.ENTER_DONE
                        EnterIconKind.RETURN -> TigerIcon.ENTER_RETURN
                    }
                    TigerIcons.drawCentered(
                        canvas = canvas,
                        icon = icon,
                        cx = tmpRect.centerX(),
                        cy = tmpRect.centerY(),
                        sizePx = dp(20f),
                        color = palette.keyAccentText,
                        strokeWidthPx = dp(1.95f),
                        strokePaint = iconStrokePaint,
                        fillPaint = iconFillPaint,
                        scratchPath = scratchPath,
                        scratchRect = scratchRect,
                    )
                }
            }

            KeyRole.Space -> drawSpacebarContent(canvas, tmpRect)

            is KeyRole.SwitchLayer -> {
                mediumTextPaint.textSize = sp(13f)
                mediumTextPaint.color = palette.textPrimary
                val offY = (mediumTextPaint.descent() + mediumTextPaint.ascent()) * 0.5f
                canvas.drawText(role.label, tmpRect.centerX(), tmpRect.centerY() - offY, mediumTextPaint)
            }

            is KeyRole.Text -> {
                val label = resolvePrimaryLabel(role)
                primaryTextPaint.textSize = if (layer == KeyboardLayer.NUMPAD) sp(21f) else sp(19f)
                primaryTextPaint.color = palette.textPrimary
                val textOffsetY = (primaryTextPaint.descent() + primaryTextPaint.ascent()) * 0.5f
                val centerY = if (!role.subHint.isNullOrEmpty() && layer == KeyboardLayer.QWERTY) {
                    tmpRect.centerY() + dp(1.8f)
                } else {
                    tmpRect.centerY()
                }
                canvas.drawText(label, tmpRect.centerX(), centerY - textOffsetY, primaryTextPaint)
            }
        }
    }

    private fun drawSpacebarContent(canvas: Canvas, bounds: RectF) {
        if (spaceScrubActive) {
            // Active trackpad cursor scrub indicator (`‹   ●   ›`)
            val cy = bounds.centerY()
            val cx = bounds.centerX()
            iconFillPaint.color = palette.accentPrimary
            canvas.drawCircle(cx, cy, dp(3.2f), iconFillPaint)

            val leftTint = if (spaceLastDeltaDir < 0) palette.accentPrimary else palette.textHint
            val rightTint = if (spaceLastDeltaDir > 0) palette.accentPrimary else palette.textHint
            TigerIcons.drawCentered(
                canvas, TigerIcon.CHEVRON_LEFT, cx - dp(24f), cy, dp(15f),
                leftTint, dp(1.8f), iconStrokePaint, iconFillPaint, scratchPath, scratchRect,
            )
            TigerIcons.drawCentered(
                canvas, TigerIcon.CHEVRON_RIGHT, cx + dp(24f), cy, dp(15f),
                rightTint, dp(1.8f), iconStrokePaint, iconFillPaint, scratchPath, scratchRect,
            )
            return
        }

        mediumTextPaint.textSize = sp(12f)
        mediumTextPaint.color = if (isComposing) palette.accentPrimary else palette.textSecondary
        val offY = (mediumTextPaint.descent() + mediumTextPaint.ascent()) * 0.5f
        val textCy = if (!isComposing && bounds.width() > dp(90f)) bounds.centerY() - dp(1.5f) else bounds.centerY()
        canvas.drawText(modeHintLabel, bounds.centerX(), textCy - offY, mediumTextPaint)

        // Subtle trackpad grip bar when Idle
        if (!isComposing && bounds.width() > dp(90f)) {
            iconFillPaint.color = palette.barDivider
            val barHalfW = dp(12f)
            val barTop = bounds.bottom - dp(5.5f)
            scratchRect.set(bounds.centerX() - barHalfW, barTop, bounds.centerX() + barHalfW, barTop + dp(2f))
            canvas.drawRoundRect(scratchRect, dp(1f), dp(1f), iconFillPaint)
        }
    }

    /**
     * Sculpted floating key preview bubble.
     * Note: `top` intentionally projects above `0f` into negative Y over `PreeditCandidateBar`
     * (`clipChildren = false` on parent containers) so Row-0 (`q..p` / `1..0`) previews are NEVER
     * trapped under the user's thumb!
     */
    private fun drawKeyPopup(canvas: Canvas, ck: ComputedKey, role: KeyRole.Text) {
        val b = ck.bounds
        val previewLabel = if (isFlickingUp && !role.flickUp.isNullOrEmpty()) {
            role.flickUp
        } else {
            resolveTextOutput(role, useFlick = false)
        }
        val popW = max(b.width() * 1.28f, dp(46f))
        val popH = dp(52f)
        val left = (b.centerX() - popW * 0.5f).coerceIn(dp(4f), width - popW - dp(4f))
        val top = b.top - popH - dp(7f)
        val outerRadius = dp(11f)

        drawPopupCardSurface(canvas, left, top, left + popW, top + popH, outerRadius, isFlickingUp)

        popupTextPaint.textSize = sp(24f)
        popupTextPaint.color = if (isFlickingUp) palette.accentPrimary else palette.textPrimary
        val textOffsetY = (popupTextPaint.descent() + popupTextPaint.ascent()) * 0.5f
        canvas.drawText(
            previewLabel,
            left + popW * 0.5f,
            top + popH * 0.5f - textOffsetY,
            popupTextPaint,
        )

        // Subtle secondary flick hint badge inside popup top-right when not yet flicked
        if (!isFlickingUp && !role.flickUp.isNullOrEmpty()) {
            subTextPaint.textSize = sp(10f)
            subTextPaint.color = palette.textHint
            canvas.drawText(role.flickUp, left + popW - dp(5.5f), top + dp(12.5f), subTextPaint)
        }
    }

    private fun drawLongPressRail(canvas: Canvas, ck: ComputedKey, options: List<String>) {
        val b = ck.bounds
        val cellW = dp(38f)
        val pad = dp(4f)
        val railW = options.size * cellW + pad * 2f
        val railH = dp(48f)
        val left = (b.centerX() - railW * 0.5f).coerceIn(dp(4f), max(dp(4f), width - railW - dp(4f)))
        val top = b.top - railH - dp(8f)
        val outerRadius = dp(12f)
        val innerRadius = dp(8f)

        drawPopupCardSurface(canvas, left, top, left + railW, top + railH, outerRadius, highlighted = true)

        val selectedIdx = longPressRailIndex.coerceIn(0, options.lastIndex)
        for ((i, sym) in options.withIndex()) {
            val cellLeft = left + pad + i * cellW
            val cellRight = cellLeft + cellW
            if (i == selectedIdx) {
                keyPaint.color = palette.accentSoft
                scratchRect.set(cellLeft, top + pad, cellRight, top + railH - pad)
                canvas.drawRoundRect(scratchRect, innerRadius, innerRadius, keyPaint)
            }
            popupTextPaint.textSize = sp(18f)
            popupTextPaint.color = if (i == selectedIdx) palette.accentPrimary else palette.textPrimary
            val offY = (popupTextPaint.descent() + popupTextPaint.ascent()) * 0.5f
            canvas.drawText(sym, (cellLeft + cellRight) * 0.5f, top + railH * 0.5f - offY, popupTextPaint)
        }
    }

    private fun drawPopupCardSurface(
        canvas: Canvas,
        left: Float,
        top: Float,
        right: Float,
        bottom: Float,
        radius: Float,
        highlighted: Boolean,
    ) {
        // Multi-layer translucent ambient shadow (fast GPU primitives, zero blur cost)
        if (!palette.isDark) {
            popupShadowPaint.color = palette.popupShadow
            val baseAlpha = popupShadowPaint.alpha
            popupShadowPaint.alpha = (baseAlpha * 0.35f).toInt()
            scratchRect.set(left - dp(1.5f), top + dp(2f), right + dp(1.5f), bottom + dp(4.5f))
            canvas.drawRoundRect(scratchRect, radius + dp(1.5f), radius + dp(1.5f), popupShadowPaint)

            popupShadowPaint.alpha = (baseAlpha * 0.65f).toInt()
            scratchRect.set(left - dp(0.5f), top + dp(1f), right + dp(0.5f), bottom + dp(2.2f))
            canvas.drawRoundRect(scratchRect, radius + dp(0.5f), radius + dp(0.5f), popupShadowPaint)
        } else {
            popupShadowPaint.color = palette.popupShadow
            scratchRect.set(left - dp(1f), top + dp(2f), right + dp(1f), bottom + dp(4f))
            canvas.drawRoundRect(scratchRect, radius + dp(1f), radius + dp(1f), popupShadowPaint)
        }

        tmpRect.set(left, top, right, bottom)
        popupFillPaint.color = palette.popupBg
        popupStrokePaint.color = if (highlighted) palette.accentPrimary else palette.popupBorder
        canvas.drawRoundRect(tmpRect, radius, radius, popupFillPaint)
        canvas.drawRoundRect(tmpRect, radius, radius, popupStrokePaint)
    }

    private fun resolvePrimaryLabel(role: KeyRole.Text): String {
        if (layer == KeyboardLayer.QWERTY && role.primary.length == 1 && role.primary[0].isLetter()) {
            return if (shiftState != ShiftState.OFF) role.primary.uppercase() else role.primary
        }
        return role.primary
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
                val x = event.getX(0)
                val y = event.getY(0)
                val gutterAct = findGutterActionAt(x, y)
                if (gutterAct != 0) {
                    activeGutterAction = gutterAct
                    performTapFeedback()
                    invalidate()
                    return true
                }
                val pointerId = event.getPointerId(0)
                startTrackingPointer(pointerId, x, y)
                return true
            }

            MotionEvent.ACTION_POINTER_DOWN -> {
                if (activeGutterAction != 0) {
                    activeGutterAction = 0
                } else if (activePointerId != MotionEvent.INVALID_POINTER_ID) {
                    // Multi-touch rollover: commit previous finger's pending key immediately
                    commitActivePointerKey()
                }
                val newIndex = event.actionIndex
                val newPointerId = event.getPointerId(newIndex)
                startTrackingPointer(newPointerId, event.getX(newIndex), event.getY(newIndex))
                return true
            }

            MotionEvent.ACTION_MOVE -> {
                if (activeGutterAction != 0) return true
                val idx = event.findPointerIndex(activePointerId)
                if (idx < 0) return true
                curX = event.getX(idx)
                curY = event.getY(idx)
                val key = activeKey ?: return true
                val dx = curX - downX
                val dy = curY - downY

                when (val role = key.spec.role) {
                    is KeyRole.Space -> {
                        // Never swallow fast moving-thumb Space taps while composing!
                        if (!isComposing && !spaceLongPressConsumed) {
                            if (!spaceScrubActive) {
                                if (abs(dx) >= spaceScrubActivationPx && abs(dx) > abs(dy) * 1.15f) {
                                    handler.removeCallbacks(keyLongPressRunnable)
                                    spaceScrubActive = true
                                    spaceScrubAnchorX = curX
                                    spaceAccumulatedSteps = 0
                                    val initialDir = if (dx > 0f) 1 else -1
                                    spaceLastDeltaDir = initialDir
                                    performTickFeedback()
                                    listener?.onMoveCursor(initialDir)
                                    invalidate()
                                }
                            } else {
                                val steps = ((curX - spaceScrubAnchorX) / spaceCursorStepPx).toInt()
                                if (steps != spaceAccumulatedSteps) {
                                    val delta = steps - spaceAccumulatedSteps
                                    spaceAccumulatedSteps = steps
                                    spaceLastDeltaDir = if (delta > 0) 1 else -1
                                    performTickFeedback()
                                    listener?.onMoveCursor(delta)
                                    invalidate()
                                }
                            }
                        }
                    }

                    is KeyRole.Backspace -> {
                        if (isComposing) {
                            if (!backspaceRepeated && dx < -backspaceClearSwipePx && abs(dx) > abs(dy)) {
                                handler.removeCallbacks(backspaceRepeatRunnable)
                                backspaceRepeated = true
                                performTapFeedback()
                                listener?.onClearPreedit()
                            }
                        } else if (dx < -backspaceScrubStepPx && abs(dx) > abs(dy)) {
                            handler.removeCallbacks(backspaceRepeatRunnable)
                            val steps = (-dx / backspaceScrubStepPx).toInt()
                            if (steps > backspaceScrubSteps) {
                                val diff = steps - backspaceScrubSteps
                                backspaceScrubSteps = steps
                                backspaceRepeated = true
                                performTickFeedback()
                                repeat(diff) { listener?.onBackspace() }
                            }
                        }
                    }

                    is KeyRole.Text -> {
                        if (isLongPressRailOpen && role.longPressOptions.isNotEmpty()) {
                            val cellW = dp(38f)
                            val pad = dp(4f)
                            val railW = role.longPressOptions.size * cellW + pad * 2f
                            val left = (key.bounds.centerX() - railW * 0.5f)
                                .coerceIn(dp(4f), max(dp(4f), width - railW - dp(4f)))
                            val nextIdx = ((curX - (left + pad)) / cellW).toInt()
                                .coerceIn(0, role.longPressOptions.lastIndex)
                            if (nextIdx != longPressRailIndex) {
                                longPressRailIndex = nextIdx
                                performTickFeedback()
                                invalidate()
                            }
                        } else {
                            val nextFlick = !role.flickUp.isNullOrEmpty() &&
                                dy < -flickThresholdPx &&
                                abs(dy) > abs(dx) * 0.85f
                            if (nextFlick != isFlickingUp) {
                                handler.removeCallbacks(keyLongPressRunnable)
                                isFlickingUp = nextFlick
                                if (nextFlick) performTickFeedback()
                                invalidate()
                            } else if (!nextFlick && !key.hitBounds.contains(curX, curY)) {
                                val neighbor = findKeyAt(curX, curY)
                                if (neighbor != null && neighbor !== activeKey && neighbor.spec.role is KeyRole.Text) {
                                    handler.removeCallbacks(keyLongPressRunnable)
                                    activeKey = neighbor
                                    downX = curX
                                    downY = curY
                                    handler.postDelayed(keyLongPressRunnable, longPressDelayMs)
                                    invalidate()
                                }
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
                if (activeGutterAction != 0) {
                    val act = activeGutterAction
                    activeGutterAction = 0
                    val confirmed = findGutterActionAt(event.x, event.y) == act
                    if (confirmed) {
                        val nextMode = when (act) {
                            1 -> if (oneHandedMode == "left") "right" else "left"
                            else -> "off"
                        }
                        oneHandedMode = nextMode
                        listener?.onOneHandedModeChanged(nextMode)
                    } else {
                        invalidate()
                    }
                    return true
                }
                val idx = event.findPointerIndex(activePointerId)
                if (idx >= 0) {
                    curX = event.getX(idx)
                    curY = event.getY(idx)
                }
                commitActivePointerKey()
                return true
            }

            MotionEvent.ACTION_CANCEL -> {
                activeGutterAction = 0
                cancelActiveGesture()
                return true
            }
        }
        return super.onTouchEvent(event)
    }

    private fun startTrackingPointer(pointerId: Int, x: Float, y: Float) {
        handler.removeCallbacks(backspaceRepeatRunnable)
        handler.removeCallbacks(keyLongPressRunnable)
        releaseAnimator.cancel()
        releasingKey = null

        activePointerId = pointerId
        downX = x
        downY = y
        curX = x
        curY = y
        isFlickingUp = false
        isLongPressRailOpen = false
        longPressRailIndex = 0
        spaceScrubActive = false
        spaceAccumulatedSteps = 0
        spaceLastDeltaDir = 0
        spaceLongPressConsumed = false
        backspaceRepeated = false
        backspaceRepeatCount = 0
        backspaceScrubSteps = 0
        activeKey = findKeyAt(x, y)

        val key = activeKey
        if (key != null) {
            performTapFeedback()
            when (val role = key.spec.role) {
                KeyRole.Backspace -> {
                    handler.postDelayed(backspaceRepeatRunnable, 360L)
                }
                KeyRole.Space -> {
                    if (!isComposing) {
                        handler.postDelayed(keyLongPressRunnable, 380L)
                    }
                }
                is KeyRole.Text -> {
                    if (role.longPressOptions.isNotEmpty() || !role.flickUp.isNullOrEmpty()) {
                        handler.postDelayed(keyLongPressRunnable, longPressDelayMs)
                    }
                }
                else -> {}
            }
        }
        invalidate()
    }

    private fun commitActivePointerKey() {
        handler.removeCallbacks(backspaceRepeatRunnable)
        handler.removeCallbacks(keyLongPressRunnable)
        val key = activeKey
        val flick = isFlickingUp
        val railOpen = isLongPressRailOpen
        val railIdx = longPressRailIndex
        val scrubConsumed = spaceScrubActive || spaceLongPressConsumed
        val bsConsumed = backspaceRepeated

        activePointerId = MotionEvent.INVALID_POINTER_ID
        activeKey = null
        isFlickingUp = false
        isLongPressRailOpen = false
        longPressRailIndex = 0
        spaceScrubActive = false
        spaceAccumulatedSteps = 0
        spaceLastDeltaDir = 0
        spaceLongPressConsumed = false
        backspaceRepeated = false
        backspaceRepeatCount = 0
        backspaceScrubSteps = 0

        if (key != null && ValueAnimator.areAnimatorsEnabled()) {
            releasingKey = key
            releaseProgress = 1f
            releaseAnimator.start()
        } else {
            releasingKey = null
            invalidate()
        }

        if (key == null) return

        when (val role = key.spec.role) {
            is KeyRole.Text -> {
                val out = if (railOpen && role.longPressOptions.isNotEmpty()) {
                    role.longPressOptions[railIdx.coerceIn(0, role.longPressOptions.lastIndex)]
                } else {
                    resolveTextOutput(role, useFlick = flick)
                }
                if (!flick && !railOpen && shiftState == ShiftState.SINGLE && out.length == 1 && out[0].isLetter()) {
                    shiftState = ShiftState.OFF
                }
                if (out == "“”" || out == "‘’") {
                    listener?.onTextInput(if (out == "“”") "\"" else "'")
                } else {
                    listener?.onTextInput(out)
                }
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
        handler.removeCallbacks(keyLongPressRunnable)
        releaseAnimator.cancel()
        releasingKey = null
        activePointerId = MotionEvent.INVALID_POINTER_ID
        activeKey = null
        isFlickingUp = false
        isLongPressRailOpen = false
        longPressRailIndex = 0
        spaceScrubActive = false
        spaceAccumulatedSteps = 0
        spaceLastDeltaDir = 0
        spaceLongPressConsumed = false
        backspaceRepeated = false
        backspaceRepeatCount = 0
        backspaceScrubSteps = 0
        invalidate()
    }

    fun performTapFeedback() {
        when (hapticStrength) {
            0 -> {}
            1 -> performTickFeedback()
            3 -> {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q && vibrator?.hasVibrator() == true) {
                    vibrator.vibrate(VibrationEffect.createPredefined(VibrationEffect.EFFECT_CLICK))
                } else {
                    performHapticFeedback(
                        HapticFeedbackConstants.KEYBOARD_TAP,
                        HapticFeedbackConstants.FLAG_IGNORE_VIEW_SETTING,
                    )
                }
            }
            else -> {
                performHapticFeedback(
                    HapticFeedbackConstants.KEYBOARD_TAP,
                    HapticFeedbackConstants.FLAG_IGNORE_VIEW_SETTING,
                )
            }
        }
        if (soundEnabled) {
            audioManager?.playSoundEffect(AudioManager.FX_KEYPRESS_STANDARD)
        }
    }

    fun performTickFeedback() {
        if (hapticStrength <= 0) return
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q && vibrator?.hasVibrator() == true && hapticStrength != 2) {
            vibrator.vibrate(VibrationEffect.createPredefined(VibrationEffect.EFFECT_TICK))
        } else {
            performHapticFeedback(
                HapticFeedbackConstants.CLOCK_TICK,
                HapticFeedbackConstants.FLAG_IGNORE_VIEW_SETTING,
            )
        }
    }
}
