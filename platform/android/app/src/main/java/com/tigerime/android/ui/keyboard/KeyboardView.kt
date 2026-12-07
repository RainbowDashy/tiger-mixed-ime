package com.tigerime.android.ui.keyboard

import android.animation.ValueAnimator
import android.annotation.SuppressLint
import android.content.Context
import android.content.res.Configuration
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Typeface
import android.media.AudioManager
import android.os.Handler
import android.os.Looper
import android.util.TypedValue
import android.view.MotionEvent
import android.view.View
import com.tigerime.android.ui.icons.TigerIcon
import com.tigerime.android.ui.icons.TigerIcons
import com.tigerime.android.ui.mediumSans
import com.tigerime.android.ui.performImeHaptic
import com.tigerime.android.ui.resolveVibrator
import com.tigerime.android.ui.theme.KeyboardPalette
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

class KeyboardView(context: Context, private var palette: KeyboardPalette) : View(context) {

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
    var hapticStrength: Int = 2
    var soundEnabled: Boolean = false
    var popupEnabled: Boolean = true
    var longPressDelayMs: Long = 260L
        set(value) { field = value.coerceIn(180L, 480L) }

    var showNumberRow: Boolean = false
        set(value) { if (field != value) { field = value; rebuildAndRelayout() } }

    var oneHandedMode: String = "off"
        set(value) {
            val normalized = if (value == "left" || value == "right") value else "off"
            if (field != normalized) { cancelActiveGesture(); field = normalized; rebuildKeyGeometry(width, height); invalidate() }
        }

    var isComposing: Boolean = false
        set(value) { if (field != value) { field = value; invalidate() } }

    var layer: KeyboardLayer = KeyboardLayer.QWERTY
        private set

    var shiftState: ShiftState = ShiftState.OFF
        private set

    var enterIconKind: EnterIconKind = EnterIconKind.RETURN
        set(value) { if (field != value) { field = value; invalidate() } }

    var enterLabel: String = ""
        set(value) { if (field != value) { field = value; invalidate() } }

    var modeHintLabel: String = "虎码"
        set(value) { if (field != value) { field = value; invalidate() } }

    var keyboardHeightDp: Int = 224
        set(value) { val c = value.coerceIn(185, 300); if (field != c) { field = c; requestLayout() } }

    var bottomOffsetDp: Int = 0
        set(value) { val c = value.coerceIn(0, 36); if (field != c) { field = c; rebuildAndRelayout() } }

    private fun rebuildAndRelayout() {
        rebuildKeyGeometry(width, height)
        requestLayout()
        invalidate()
    }

    private val density = resources.displayMetrics.density
    private fun dp(v: Float): Float = v * density
    private fun sp(v: Float): Float = TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, v, resources.displayMetrics)

    private val computedKeys = ArrayList<ComputedKey>(52)
    private val oneHandFlipBounds = RectF()
    private val oneHandExpandBounds = RectF()
    private var activeGutterAction = 0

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
    private val ringPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = max(1f, dp(0.65f)) }
    private val iconStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val iconFillPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val scratchPath = Path()
    private val scratchRect = RectF()
    private val tmpRect = RectF()

    private val primaryTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER; typeface = Typeface.create("sans-serif", Typeface.NORMAL)
    }
    private val mediumTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { textAlign = Paint.Align.CENTER; typeface = mediumSans }
    private val subTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { textAlign = Paint.Align.RIGHT; typeface = mediumSans }
    private val popupFillPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val popupShadowPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val popupStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = max(1f, dp(0.8f)) }
    private val popupTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { textAlign = Paint.Align.CENTER; typeface = mediumSans }

    private val handler = Handler(Looper.getMainLooper())
    private val audioManager = context.getSystemService(AudioManager::class.java)
    private val vibrator = resolveVibrator(context)

    private var activePointerId = MotionEvent.INVALID_POINTER_ID
    private var activeKey: ComputedKey? = null
    private var downX = 0f; private var downY = 0f
    private var curX = 0f; private var curY = 0f
    private var isFlickingUp = false
    private var isLongPressRailOpen = false
    private var longPressRailIndex = 0
    private var spaceScrubActive = false
    private var spaceScrubAnchorX = 0f
    private var spaceAccumulatedSteps = 0
    private var spaceLastDeltaDir = 0
    private var spaceLongPressConsumed = false
    private var backspaceRepeated = false
    private var backspaceRepeatCount = 0
    private var backspaceScrubSteps = 0
    private var lastShiftTapMs = 0L

    private var releasingKey: ComputedKey? = null
    private var releaseProgress = 0f
    private val releaseAnimator = ValueAnimator.ofFloat(1f, 0f).apply {
        duration = 85L
        addUpdateListener { anim ->
            releaseProgress = anim.animatedValue as Float
            if (releaseProgress <= 0.02f) releasingKey = null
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
                handler.postDelayed(this, if (backspaceRepeatCount > 14) 32L else 54L)
            }
        }
    }

    private val keyLongPressRunnable = Runnable {
        val key = activeKey ?: return@Runnable
        val moved = max(abs(curX - downX), abs(curY - downY))
        if (moved > flickThresholdPx) return@Runnable
        when (val role = key.spec.role) {
            is KeyRole.Text -> if (role.longPressOptions.isNotEmpty()) {
                isLongPressRailOpen = true; longPressRailIndex = 0; performTickFeedback(); invalidate()
            } else if (!role.flickUp.isNullOrEmpty() && !isFlickingUp) {
                isFlickingUp = true; performTickFeedback(); invalidate()
            }
            KeyRole.Space -> if (!isComposing && !spaceScrubActive && moved < stationarySlopPx) {
                spaceLongPressConsumed = true; performTapFeedback(); listener?.onSwitchInputMethod()
            }
            else -> {}
        }
    }

    fun updatePalette(newPalette: KeyboardPalette) { palette = newPalette; invalidate() }

    fun setKeyboardLayer(newLayer: KeyboardLayer) {
        if (layer != newLayer) {
            cancelActiveGesture()
            layer = newLayer
            if (newLayer != KeyboardLayer.QWERTY) shiftState = ShiftState.OFF
            rebuildAndRelayout()
        }
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val effDp = keyboardHeightDp + (if (layer == KeyboardLayer.QWERTY && showNumberRow) 36 else 0) + bottomOffsetDp
        setMeasuredDimension(MeasureSpec.getSize(widthMeasureSpec), resolveSize(dp(effDp.toFloat()).toInt(), heightMeasureSpec))
    }

    override fun onDetachedFromWindow() {
        cancelActiveGesture()
        super.onDetachedFromWindow()
    }

    override fun onVisibilityChanged(changedView: View, visibility: Int) {
        super.onVisibilityChanged(changedView, visibility)
        if (visibility != VISIBLE) {
            cancelActiveGesture()
        }
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        rebuildKeyGeometry(w, h)
    }

    private fun rebuildKeyGeometry(viewWidth: Int, viewHeight: Int) {
        computedKeys.clear()
        oneHandFlipBounds.setEmpty(); oneHandExpandBounds.setEmpty()
        if (viewWidth <= 0 || viewHeight <= 0) return

        val isLandscape = resources.configuration.orientation == Configuration.ORIENTATION_LANDSCAPE
        val activeOneHand = if (!isLandscape && (oneHandedMode == "left" || oneHandedMode == "right")) oneHandedMode else "off"
        val gridLeft: Float; val gridRight: Float
        when (activeOneHand) {
            "left" -> { gridLeft = 0f; gridRight = viewWidth * 0.82f; layoutOneHandGutter(gridRight, viewWidth.toFloat(), viewHeight) }
            "right" -> { gridLeft = viewWidth * 0.18f; gridRight = viewWidth.toFloat(); layoutOneHandGutter(0f, gridLeft, viewHeight) }
            else -> { gridLeft = 0f; gridRight = viewWidth.toFloat() }
        }

        val gridWidth = max(1f, gridRight - gridLeft)
        val rows = KeyboardLayouts.rowsFor(layer, showNumberRow)
        val rowCount = rows.size
        val padTop = dp(5f); val padBottom = dp(6f + bottomOffsetDp)
        val padH = dp(4f); val gapX = dp(5f); val gapY = if (rowCount >= 5) dp(6f) else dp(7f)
        val rowSlotH = max(1f, viewHeight - padTop - padBottom) / rowCount
        val homeRowIdx = if (layer == KeyboardLayer.QWERTY && showNumberRow) 2 else 1

        for ((rowIdx, rowSpecs) in rows.withIndex()) {
            val totalWeight = rowSpecs.fold(0f) { acc, s -> acc + s.weight }
            val extraInset = if (layer == KeyboardLayer.QWERTY && rowIdx == homeRowIdx) gridWidth * 0.045f else 0f
            val rowLeft = gridLeft + padH + extraInset
            val usableRowW = max(1f, (gridRight - padH - extraInset) - rowLeft)
            val slotTop = padTop + rowIdx * rowSlotH
            val slotBottom = slotTop + rowSlotH
            var cursorX = rowLeft

            for ((colIdx, spec) in rowSpecs.withIndex()) {
                val slotLeft = cursorX
                val slotRight = cursorX + usableRowW * (spec.weight / totalWeight)
                cursorX = slotRight
                val visual = RectF(slotLeft + gapX * 0.5f, slotTop + gapY * 0.5f, slotRight - gapX * 0.5f, slotBottom - gapY * 0.5f)
                val hit = RectF(
                    if (colIdx == 0) gridLeft else slotLeft,
                    if (rowIdx == 0) 0f else slotTop,
                    if (colIdx == rowSpecs.lastIndex) gridRight else slotRight,
                    if (rowIdx == rows.lastIndex) viewHeight.toFloat() else slotBottom,
                )
                computedKeys.add(ComputedKey(spec, visual, hit))
            }
        }
    }

    private fun layoutOneHandGutter(gutterLeft: Float, gutterRight: Float, viewHeight: Int) {
        val cx = (gutterLeft + gutterRight) * 0.5f
        val btnSize = min(dp(48f), max(dp(44f), (gutterRight - gutterLeft) - dp(6f)))
        val half = btnSize * 0.5f
        val cy = (viewHeight - dp(bottomOffsetDp.toFloat())) * 0.5f
        val gap = dp(10f)
        oneHandExpandBounds.set(cx - half, cy - gap * 0.5f - btnSize, cx + half, cy - gap * 0.5f)
        oneHandFlipBounds.set(cx - half, cy + gap * 0.5f, cx + half, cy + gap * 0.5f + btnSize)
    }

    private fun findKeyAt(x: Float, y: Float): ComputedKey? {
        val cx = x.coerceIn(0f, max(0f, width - 1f))
        val cy = y.coerceIn(0f, max(0f, height - 1f))
        return computedKeys.firstOrNull { it.hitBounds.contains(cx, cy) }
    }

    private fun findGutterActionAt(x: Float, y: Float): Int = when {
        !oneHandFlipBounds.isEmpty && oneHandFlipBounds.contains(x, y) -> 1
        !oneHandExpandBounds.isEmpty && oneHandExpandBounds.contains(x, y) -> 2
        else -> 0
    }

    private fun railLeft(ck: ComputedKey, count: Int): Float {
        val railW = count * dp(38f) + dp(8f)
        return (ck.bounds.centerX() - railW * 0.5f).coerceIn(dp(4f), max(dp(4f), width - railW - dp(4f)))
    }

    private fun drawIcon(canvas: Canvas, icon: TigerIcon, cx: Float, cy: Float, sizeDp: Float, color: Int, strokeDp: Float = 1.85f) {
        TigerIcons.drawCentered(canvas, icon, cx, cy, dp(sizeDp), color, dp(strokeDp), iconStrokePaint, iconFillPaint, scratchPath, scratchRect)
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
            keyPaint.color = if (activeGutterAction == 2) palette.keyFuncPressedBg else palette.keyFuncBg
            canvas.drawRoundRect(oneHandExpandBounds, dp(12f), dp(12f), keyPaint)
            drawIcon(canvas, TigerIcon.EXPAND_FULL, oneHandExpandBounds.centerX(), oneHandExpandBounds.centerY(), 20f, palette.textPrimary)

            keyPaint.color = if (activeGutterAction == 1) palette.keyFuncPressedBg else palette.keyFuncBg
            canvas.drawRoundRect(oneHandFlipBounds, dp(12f), dp(12f), keyPaint)
            val flipIcon = if (oneHandedMode == "left") TigerIcon.CHEVRON_RIGHT else TigerIcon.CHEVRON_LEFT
            drawIcon(canvas, flipIcon, oneHandFlipBounds.centerX(), oneHandFlipBounds.centerY(), 20f, palette.accentPrimary)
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

    private fun drawSingleKey(canvas: Canvas, ck: ComputedKey, isActive: Boolean, pressAmount: Float) {
        val raw = ck.bounds
        val role = ck.spec.role
        val dy = pressDepressY * pressAmount

        if (!palette.isDark && pressAmount < 0.95f && palette.keyElevationShadow != 0) {
            shadowPaint.color = palette.keyElevationShadow
            shadowPaint.alpha = (shadowPaint.alpha * (1f - pressAmount)).toInt()
            tmpRect.set(raw.left, raw.top + shadowOffsetY, raw.right, raw.bottom + shadowOffsetY)
            canvas.drawRoundRect(tmpRect, keyCornerRadius, keyCornerRadius, shadowPaint)
        }

        tmpRect.set(raw.left, raw.top + dy, raw.right, raw.bottom + dy)
        val pressed = pressAmount > 0.35f
        keyPaint.color = when (role) {
            is KeyRole.Enter -> if (isComposing) (if (pressed) palette.keyAlphaPressedBg else palette.keyComposingEnterBg)
                else (if (pressed) palette.keyAccentPressedBg else palette.keyAccentBg)
            is KeyRole.Shift -> when {
                shiftState != ShiftState.OFF -> palette.accentSoft
                pressed -> palette.keyFuncPressedBg
                else -> palette.keyFuncBg
            }
            is KeyRole.Backspace, is KeyRole.SwitchLayer -> if (pressed) palette.keyFuncPressedBg else palette.keyFuncBg
            is KeyRole.Space -> if (pressed || spaceScrubActive) palette.keyAlphaPressedBg else palette.keyAlphaBg
            is KeyRole.Text -> if (role.isFunctionTone) (if (pressed) palette.keyFuncPressedBg else palette.keyFuncBg)
                else (if (pressed) palette.keyAlphaPressedBg else palette.keyAlphaBg)
        }
        canvas.drawRoundRect(tmpRect, keyCornerRadius, keyCornerRadius, keyPaint)

        if (palette.isDark && !pressed && palette.keyTopRingHighlight != 0) {
            ringPaint.color = palette.keyTopRingHighlight
            canvas.drawRoundRect(tmpRect, keyCornerRadius, keyCornerRadius, ringPaint)
        }

        if (role is KeyRole.Text && !role.subHint.isNullOrEmpty()) {
            subTextPaint.textSize = sp(9.5f)
            subTextPaint.color = if (isActive && isFlickingUp) palette.accentPrimary else palette.textHint
            canvas.drawText(role.subHint, tmpRect.right - dp(4.5f), tmpRect.top + dp(11.2f), subTextPaint)
        }

        when (role) {
            KeyRole.Shift -> {
                val icon = when (shiftState) {
                    ShiftState.OFF -> TigerIcon.SHIFT_OFF
                    ShiftState.SINGLE -> TigerIcon.SHIFT_SINGLE
                    ShiftState.CAPS_LOCK -> TigerIcon.SHIFT_CAPS
                }
                drawIcon(canvas, icon, tmpRect.centerX(), tmpRect.centerY(), 20f, if (shiftState != ShiftState.OFF) palette.accentPrimary else palette.textPrimary)
            }
            KeyRole.Backspace -> drawIcon(canvas, TigerIcon.BACKSPACE, tmpRect.centerX(), tmpRect.centerY(), 21f, palette.textPrimary, 1.8f)
            KeyRole.Enter -> when {
                isComposing -> drawCenteredLabel(canvas, mediumTextPaint, "原码", sp(12.5f), palette.keyComposingEnterText, tmpRect.centerX(), tmpRect.centerY())
                enterLabel.isNotEmpty() -> drawCenteredLabel(canvas, mediumTextPaint, enterLabel, sp(13.5f), palette.keyAccentText, tmpRect.centerX(), tmpRect.centerY())
                else -> {
                    val icon = when (enterIconKind) {
                        EnterIconKind.SEARCH -> TigerIcon.ENTER_SEARCH
                        EnterIconKind.SEND -> TigerIcon.ENTER_SEND
                        EnterIconKind.GO, EnterIconKind.NEXT -> TigerIcon.ENTER_NEXT
                        EnterIconKind.DONE -> TigerIcon.ENTER_DONE
                        EnterIconKind.RETURN -> TigerIcon.ENTER_RETURN
                    }
                    drawIcon(canvas, icon, tmpRect.centerX(), tmpRect.centerY(), 20f, palette.keyAccentText, 1.95f)
                }
            }
            KeyRole.Space -> drawSpacebarContent(canvas, tmpRect)
            is KeyRole.SwitchLayer -> drawCenteredLabel(canvas, mediumTextPaint, role.label, sp(13f), palette.textPrimary, tmpRect.centerX(), tmpRect.centerY())
            is KeyRole.Text -> {
                val cy = if (!role.subHint.isNullOrEmpty() && layer == KeyboardLayer.QWERTY) tmpRect.centerY() + dp(1.8f) else tmpRect.centerY()
                drawCenteredLabel(
                    canvas, primaryTextPaint, resolveTextOutput(role, false),
                    if (layer == KeyboardLayer.NUMPAD) sp(21f) else sp(19f),
                    palette.textPrimary, tmpRect.centerX(), cy,
                )
            }
        }
    }

    private fun drawCenteredLabel(canvas: Canvas, paint: Paint, text: String, sizePx: Float, color: Int, cx: Float, cy: Float) {
        paint.textSize = sizePx; paint.color = color
        canvas.drawText(text, cx, cy - (paint.descent() + paint.ascent()) * 0.5f, paint)
    }

    private fun drawSpacebarContent(canvas: Canvas, bounds: RectF) {
        val cx = bounds.centerX(); val cy = bounds.centerY()
        if (spaceScrubActive) {
            iconFillPaint.color = palette.accentPrimary
            canvas.drawCircle(cx, cy, dp(3.2f), iconFillPaint)
            drawIcon(canvas, TigerIcon.CHEVRON_LEFT, cx - dp(24f), cy, 15f, if (spaceLastDeltaDir < 0) palette.accentPrimary else palette.textHint, 1.8f)
            drawIcon(canvas, TigerIcon.CHEVRON_RIGHT, cx + dp(24f), cy, 15f, if (spaceLastDeltaDir > 0) palette.accentPrimary else palette.textHint, 1.8f)
            return
        }
        val textCy = if (!isComposing && bounds.width() > dp(90f)) cy - dp(1.5f) else cy
        drawCenteredLabel(canvas, mediumTextPaint, modeHintLabel, sp(12f), if (isComposing) palette.accentPrimary else palette.textSecondary, cx, textCy)
        if (!isComposing && bounds.width() > dp(90f)) {
            iconFillPaint.color = palette.barDivider
            val top = bounds.bottom - dp(5.5f)
            scratchRect.set(cx - dp(12f), top, cx + dp(12f), top + dp(2f))
            canvas.drawRoundRect(scratchRect, dp(1f), dp(1f), iconFillPaint)
        }
    }

    // Projects above y=0 over PreeditCandidateBar (`clipChildren = false` on ancestors) so top-row previews stay visible.
    private fun drawKeyPopup(canvas: Canvas, ck: ComputedKey, role: KeyRole.Text) {
        val b = ck.bounds
        val popW = max(b.width() * 1.28f, dp(46f)); val popH = dp(52f)
        val left = (b.centerX() - popW * 0.5f).coerceIn(dp(4f), max(dp(4f), width - popW - dp(4f)))
        val top = b.top - popH - dp(7f)

        drawPopupCardSurface(canvas, left, top, left + popW, top + popH, dp(11f), isFlickingUp)
        drawCenteredLabel(
            canvas, popupTextPaint, resolveTextOutput(role, isFlickingUp), sp(24f),
            if (isFlickingUp) palette.accentPrimary else palette.textPrimary,
            left + popW * 0.5f, top + popH * 0.5f,
        )
        if (!isFlickingUp && !role.flickUp.isNullOrEmpty()) {
            subTextPaint.textSize = sp(10f); subTextPaint.color = palette.textHint
            canvas.drawText(role.flickUp, left + popW - dp(5.5f), top + dp(12.5f), subTextPaint)
        }
    }

    private fun drawLongPressRail(canvas: Canvas, ck: ComputedKey, options: List<String>) {
        val cellW = dp(38f); val pad = dp(4f)
        val railW = options.size * cellW + pad * 2f; val railH = dp(48f)
        val left = railLeft(ck, options.size)
        val top = ck.bounds.top - railH - dp(8f)

        drawPopupCardSurface(canvas, left, top, left + railW, top + railH, dp(12f), true)
        val selectedIdx = longPressRailIndex.coerceIn(0, options.lastIndex)
        for ((i, sym) in options.withIndex()) {
            val cellLeft = left + pad + i * cellW
            val cellRight = cellLeft + cellW
            if (i == selectedIdx) {
                keyPaint.color = palette.accentSoft
                scratchRect.set(cellLeft, top + pad, cellRight, top + railH - pad)
                canvas.drawRoundRect(scratchRect, dp(8f), dp(8f), keyPaint)
            }
            drawCenteredLabel(
                canvas, popupTextPaint, sym, sp(18f),
                if (i == selectedIdx) palette.accentPrimary else palette.textPrimary,
                (cellLeft + cellRight) * 0.5f, top + railH * 0.5f,
            )
        }
    }

    private fun drawPopupCardSurface(canvas: Canvas, left: Float, top: Float, right: Float, bottom: Float, radius: Float, highlighted: Boolean) {
        popupShadowPaint.color = palette.popupShadow
        if (!palette.isDark) {
            val baseAlpha = popupShadowPaint.alpha
            popupShadowPaint.alpha = (baseAlpha * 0.35f).toInt()
            scratchRect.set(left - dp(1.5f), top + dp(2f), right + dp(1.5f), bottom + dp(4.5f))
            canvas.drawRoundRect(scratchRect, radius + dp(1.5f), radius + dp(1.5f), popupShadowPaint)
            popupShadowPaint.alpha = (baseAlpha * 0.65f).toInt()
            scratchRect.set(left - dp(0.5f), top + dp(1f), right + dp(0.5f), bottom + dp(2.2f))
            canvas.drawRoundRect(scratchRect, radius + dp(0.5f), radius + dp(0.5f), popupShadowPaint)
        } else {
            scratchRect.set(left - dp(1f), top + dp(2f), right + dp(1f), bottom + dp(4f))
            canvas.drawRoundRect(scratchRect, radius + dp(1f), radius + dp(1f), popupShadowPaint)
        }
        tmpRect.set(left, top, right, bottom)
        popupFillPaint.color = palette.popupBg
        popupStrokePaint.color = if (highlighted) palette.accentPrimary else palette.popupBorder
        canvas.drawRoundRect(tmpRect, radius, radius, popupFillPaint)
        canvas.drawRoundRect(tmpRect, radius, radius, popupStrokePaint)
    }

    private fun resolveTextOutput(role: KeyRole.Text, useFlick: Boolean): String {
        if (useFlick && !role.flickUp.isNullOrEmpty()) return role.flickUp
        if (layer == KeyboardLayer.QWERTY && role.primary.length == 1 && role.primary[0].isLetter() && shiftState != ShiftState.OFF) {
            return role.primary.uppercase()
        }
        return role.primary
    }

    @SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(event: MotionEvent): Boolean {
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                val x = event.getX(0); val y = event.getY(0)
                val gutterAct = findGutterActionAt(x, y)
                if (gutterAct != 0) { activeGutterAction = gutterAct; performTapFeedback(); invalidate(); return true }
                startTrackingPointer(event.getPointerId(0), x, y)
                return true
            }
            MotionEvent.ACTION_POINTER_DOWN -> {
                if (activeGutterAction != 0) activeGutterAction = 0
                else if (activePointerId != MotionEvent.INVALID_POINTER_ID) commitActivePointerKey()
                val idx = event.actionIndex
                startTrackingPointer(event.getPointerId(idx), event.getX(idx), event.getY(idx))
                return true
            }
            MotionEvent.ACTION_MOVE -> {
                if (activeGutterAction != 0) return true
                val idx = event.findPointerIndex(activePointerId)
                if (idx < 0) return true
                curX = event.getX(idx); curY = event.getY(idx)
                val key = activeKey ?: return true
                val dx = curX - downX; val dy = curY - downY

                when (val role = key.spec.role) {
                    is KeyRole.Space -> if (!isComposing && !spaceLongPressConsumed) {
                        if (!spaceScrubActive) {
                            if (abs(dx) >= spaceScrubActivationPx && abs(dx) > abs(dy) * 1.15f) {
                                handler.removeCallbacks(keyLongPressRunnable)
                                spaceScrubActive = true; spaceScrubAnchorX = curX; spaceAccumulatedSteps = 0
                                val dir = if (dx > 0f) 1 else -1
                                spaceLastDeltaDir = dir; performTickFeedback(); listener?.onMoveCursor(dir); invalidate()
                            }
                        } else {
                            val steps = ((curX - spaceScrubAnchorX) / spaceCursorStepPx).toInt()
                            if (steps != spaceAccumulatedSteps) {
                                val delta = steps - spaceAccumulatedSteps
                                spaceAccumulatedSteps = steps; spaceLastDeltaDir = if (delta > 0) 1 else -1
                                performTickFeedback(); listener?.onMoveCursor(delta); invalidate()
                            }
                        }
                    }
                    is KeyRole.Backspace -> if (isComposing) {
                        if (!backspaceRepeated && dx < -backspaceClearSwipePx && abs(dx) > abs(dy)) {
                            handler.removeCallbacks(backspaceRepeatRunnable)
                            backspaceRepeated = true; performTapFeedback(); listener?.onClearPreedit()
                        }
                    } else if (dx < -backspaceScrubStepPx && abs(dx) > abs(dy)) {
                        handler.removeCallbacks(backspaceRepeatRunnable)
                        val steps = (-dx / backspaceScrubStepPx).toInt()
                        if (steps > backspaceScrubSteps) {
                            val diff = steps - backspaceScrubSteps
                            backspaceScrubSteps = steps; backspaceRepeated = true; performTickFeedback()
                            repeat(diff) { listener?.onBackspace() }
                        }
                    }
                    is KeyRole.Text -> if (isLongPressRailOpen && role.longPressOptions.isNotEmpty()) {
                        val left = railLeft(key, role.longPressOptions.size)
                        val nextIdx = ((curX - (left + dp(4f))) / dp(38f)).toInt().coerceIn(0, role.longPressOptions.lastIndex)
                        if (nextIdx != longPressRailIndex) { longPressRailIndex = nextIdx; performTickFeedback(); invalidate() }
                    } else {
                        val nextFlick = !role.flickUp.isNullOrEmpty() && dy < -flickThresholdPx && abs(dy) > abs(dx) * 0.85f
                        if (nextFlick != isFlickingUp) {
                            handler.removeCallbacks(keyLongPressRunnable)
                            isFlickingUp = nextFlick
                            if (nextFlick) performTickFeedback()
                            invalidate()
                        } else if (!nextFlick && !key.hitBounds.contains(curX, curY)) {
                            val neighbor = findKeyAt(curX, curY)
                            if (neighbor != null && neighbor !== activeKey && neighbor.spec.role is KeyRole.Text) {
                                handler.removeCallbacks(keyLongPressRunnable)
                                activeKey = neighbor; downX = curX; downY = curY
                                handler.postDelayed(keyLongPressRunnable, longPressDelayMs)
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
                if (event.getPointerId(upIndex) == activePointerId) {
                    curX = event.getX(upIndex); curY = event.getY(upIndex)
                    commitActivePointerKey()
                }
                return true
            }
            MotionEvent.ACTION_UP -> {
                if (activeGutterAction != 0) {
                    val act = activeGutterAction
                    activeGutterAction = 0
                    if (findGutterActionAt(event.x, event.y) == act) {
                        val nextMode = if (act == 1) (if (oneHandedMode == "left") "right" else "left") else "off"
                        oneHandedMode = nextMode
                        listener?.onOneHandedModeChanged(nextMode)
                    } else invalidate()
                    return true
                }
                val idx = event.findPointerIndex(activePointerId)
                if (idx >= 0) { curX = event.getX(idx); curY = event.getY(idx) }
                commitActivePointerKey()
                return true
            }
            MotionEvent.ACTION_CANCEL -> { activeGutterAction = 0; cancelActiveGesture(); return true }
        }
        return super.onTouchEvent(event)
    }

    private fun resetPointerState() {
        handler.removeCallbacks(backspaceRepeatRunnable)
        handler.removeCallbacks(keyLongPressRunnable)
        activePointerId = MotionEvent.INVALID_POINTER_ID
        activeKey = null; isFlickingUp = false; isLongPressRailOpen = false; longPressRailIndex = 0
        spaceScrubActive = false; spaceAccumulatedSteps = 0; spaceLastDeltaDir = 0; spaceLongPressConsumed = false
        backspaceRepeated = false; backspaceRepeatCount = 0; backspaceScrubSteps = 0
    }

    private fun startTrackingPointer(pointerId: Int, x: Float, y: Float) {
        releaseAnimator.cancel(); releasingKey = null
        resetPointerState()
        activePointerId = pointerId
        downX = x; downY = y; curX = x; curY = y
        val key = findKeyAt(x, y)
        activeKey = key
        if (key != null) {
            performTapFeedback()
            when (val role = key.spec.role) {
                KeyRole.Backspace -> handler.postDelayed(backspaceRepeatRunnable, 360L)
                KeyRole.Space -> if (!isComposing) handler.postDelayed(keyLongPressRunnable, 380L)
                is KeyRole.Text -> if (role.longPressOptions.isNotEmpty() || !role.flickUp.isNullOrEmpty()) {
                    handler.postDelayed(keyLongPressRunnable, longPressDelayMs)
                }
                else -> {}
            }
        }
        invalidate()
    }

    private fun commitActivePointerKey() {
        val key = activeKey; val flick = isFlickingUp; val railOpen = isLongPressRailOpen; val railIdx = longPressRailIndex
        val scrubConsumed = spaceScrubActive || spaceLongPressConsumed; val bsConsumed = backspaceRepeated
        resetPointerState()

        if (key != null && ValueAnimator.areAnimatorsEnabled()) {
            releasingKey = key; releaseProgress = 1f; releaseAnimator.start()
        } else {
            releasingKey = null; invalidate()
        }
        if (key == null) return

        when (val role = key.spec.role) {
            is KeyRole.Text -> {
                val out = if (railOpen && role.longPressOptions.isNotEmpty()) {
                    role.longPressOptions[railIdx.coerceIn(0, role.longPressOptions.lastIndex)]
                } else resolveTextOutput(role, flick)
                if (!flick && !railOpen && shiftState == ShiftState.SINGLE && out.length == 1 && out[0].isLetter()) {
                    shiftState = ShiftState.OFF
                }
                listener?.onTextInput(when (out) { "“”" -> "\""; "‘’" -> "'"; else -> out })
            }
            KeyRole.Shift -> {
                val now = System.currentTimeMillis()
                shiftState = when (shiftState) {
                    ShiftState.OFF -> { lastShiftTapMs = now; ShiftState.SINGLE }
                    ShiftState.SINGLE -> if (now - lastShiftTapMs <= 340L) ShiftState.CAPS_LOCK else ShiftState.OFF
                    ShiftState.CAPS_LOCK -> ShiftState.OFF
                }
                invalidate()
            }
            KeyRole.Backspace -> if (!bsConsumed) listener?.onBackspace()
            KeyRole.Space -> if (!scrubConsumed) listener?.onSpace()
            KeyRole.Enter -> listener?.onEnter()
            is KeyRole.SwitchLayer -> setKeyboardLayer(role.target)
        }
    }

    private fun cancelActiveGesture() {
        activeGutterAction = 0; releaseAnimator.cancel(); releasingKey = null; resetPointerState(); invalidate()
    }

    fun performTapFeedback() {
        performImeHaptic(this, hapticStrength, vibrator = vibrator)
        if (soundEnabled) audioManager?.playSoundEffect(AudioManager.FX_KEYPRESS_STANDARD)
    }

    fun performTickFeedback() = performImeHaptic(this, hapticStrength, tick = true, vibrator = vibrator)
}
