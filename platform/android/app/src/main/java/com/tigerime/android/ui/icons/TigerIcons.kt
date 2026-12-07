package com.tigerime.android.ui.icons

import android.content.Context
import android.graphics.Canvas
import android.graphics.ColorFilter
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PixelFormat
import android.graphics.RectF
import android.graphics.drawable.Drawable

enum class TigerIcon {
    SHIFT_OFF,
    SHIFT_SINGLE,
    SHIFT_CAPS,
    BACKSPACE,
    ENTER_RETURN,
    ENTER_SEARCH,
    ENTER_SEND,
    ENTER_NEXT,
    ENTER_DONE,
    CLOSE,
    CHEVRON_DOWN,
    CHEVRON_UP,
    CHEVRON_LEFT,
    CHEVRON_RIGHT,
    BACK_ARROW,
    CLIPBOARD,
    GLOBE,
    SETTINGS,
    CURSOR_EDIT,
    ONE_HAND_LEFT,
    ONE_HAND_RIGHT,
    EXPAND_FULL,
    REVERSE_LOOKUP,
    SHIELD_LOCK,
    CHECK,
}

object TigerIcons {

    fun drawable(
        context: Context,
        icon: TigerIcon,
        color: Int,
        sizeDp: Float = 18f,
        strokeDp: Float = 1.85f,
    ): Drawable {
        val density = context.resources.displayMetrics.density
        val sizePx = (sizeDp * density + 0.5f).toInt().coerceAtLeast(1)
        val strokePx = strokeDp * density
        return object : Drawable() {
            private var tintColor: Int = color
            private var alphaVal: Int = 255
            private val path = Path()
            private val rect = RectF()
            private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                style = Paint.Style.STROKE
                strokeCap = Paint.Cap.ROUND
                strokeJoin = Paint.Join.ROUND
                strokeWidth = strokePx
            }
            private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                style = Paint.Style.FILL
            }

            override fun getIntrinsicWidth(): Int = sizePx
            override fun getIntrinsicHeight(): Int = sizePx

            override fun draw(canvas: Canvas) {
                val b = bounds
                val s = minOf(b.width(), b.height()).toFloat()
                if (s <= 0f) return
                strokePaint.color = tintColor
                strokePaint.alpha = (strokePaint.alpha * alphaVal) / 255
                fillPaint.color = tintColor
                fillPaint.alpha = (fillPaint.alpha * alphaVal) / 255
                drawAt(
                    canvas = canvas,
                    icon = icon,
                    cx = b.exactCenterX(),
                    cy = b.exactCenterY(),
                    sizePx = s,
                    strokePaint = strokePaint,
                    fillPaint = fillPaint,
                    scratchPath = path,
                    scratchRect = rect,
                )
            }

            override fun setAlpha(alpha: Int) {
                alphaVal = alpha
                invalidateSelf()
            }

            override fun setColorFilter(colorFilter: ColorFilter?) {
                strokePaint.colorFilter = colorFilter
                fillPaint.colorFilter = colorFilter
                invalidateSelf()
            }

            @Deprecated("Deprecated in Drawable")
            override fun getOpacity(): Int = PixelFormat.TRANSLUCENT
        }
    }

    /**
     * Draw `icon` centered at `(cx, cy)` inside a `sizePx × sizePx` box (`24×24` virtual grid).
     * Zero heap allocations during `onDraw`.
     */
    fun drawCentered(
        canvas: Canvas,
        icon: TigerIcon,
        cx: Float,
        cy: Float,
        sizePx: Float,
        color: Int,
        strokeWidthPx: Float,
        strokePaint: Paint,
        fillPaint: Paint,
        scratchPath: Path,
        scratchRect: RectF,
    ) {
        strokePaint.style = Paint.Style.STROKE
        strokePaint.strokeCap = Paint.Cap.ROUND
        strokePaint.strokeJoin = Paint.Join.ROUND
        strokePaint.strokeWidth = strokeWidthPx
        strokePaint.color = color
        fillPaint.style = Paint.Style.FILL
        fillPaint.color = color
        drawAt(canvas, icon, cx, cy, sizePx, strokePaint, fillPaint, scratchPath, scratchRect)
    }

    private fun drawAt(
        canvas: Canvas,
        icon: TigerIcon,
        cx: Float,
        cy: Float,
        sizePx: Float,
        strokePaint: Paint,
        fillPaint: Paint,
        scratchPath: Path,
        scratchRect: RectF,
    ) {
        val u = sizePx / 24f
        val left = cx - 12f * u
        val top = cy - 12f * u
        fun x(v: Float): Float = left + v * u
        fun y(v: Float): Float = top + v * u

        scratchPath.reset()
        when (icon) {
            TigerIcon.SHIFT_OFF -> {
                buildShiftArrow(scratchPath, ::x, ::y, yOffset = 0f)
                canvas.drawPath(scratchPath, strokePaint)
            }

            TigerIcon.SHIFT_SINGLE -> {
                buildShiftArrow(scratchPath, ::x, ::y, yOffset = 0f)
                canvas.drawPath(scratchPath, fillPaint)
                canvas.drawPath(scratchPath, strokePaint)
            }

            TigerIcon.SHIFT_CAPS -> {
                buildShiftArrow(scratchPath, ::x, ::y, yOffset = -1.5f)
                canvas.drawPath(scratchPath, fillPaint)
                canvas.drawPath(scratchPath, strokePaint)
                canvas.drawLine(x(8.2f), y(20.2f), x(15.8f), y(20.2f), strokePaint)
            }

            TigerIcon.BACKSPACE -> {
                // Tag body
                scratchPath.moveTo(x(8.6f), y(6f))
                scratchPath.lineTo(x(19.2f), y(6f))
                scratchPath.quadTo(x(20.8f), y(6f), x(20.8f), y(7.6f))
                scratchPath.lineTo(x(20.8f), y(16.4f))
                scratchPath.quadTo(x(20.8f), y(18f), x(19.2f), y(18f))
                scratchPath.lineTo(x(8.6f), y(18f))
                scratchPath.lineTo(x(3.4f), y(12f))
                scratchPath.close()
                canvas.drawPath(scratchPath, strokePaint)
                // Inner X
                canvas.drawLine(x(11.4f), y(9.7f), x(16.0f), y(14.3f), strokePaint)
                canvas.drawLine(x(16.0f), y(9.7f), x(11.4f), y(14.3f), strokePaint)
            }

            TigerIcon.ENTER_RETURN -> {
                scratchPath.moveTo(x(19f), y(6.5f))
                scratchPath.lineTo(x(19f), y(12.2f))
                scratchPath.quadTo(x(19f), y(14.5f), x(16.7f), y(14.5f))
                scratchPath.lineTo(x(5.5f), y(14.5f))
                canvas.drawPath(scratchPath, strokePaint)

                scratchPath.reset()
                scratchPath.moveTo(x(9.5f), y(10.3f))
                scratchPath.lineTo(x(5.2f), y(14.5f))
                scratchPath.lineTo(x(9.5f), y(18.7f))
                canvas.drawPath(scratchPath, strokePaint)
            }

            TigerIcon.ENTER_SEARCH -> {
                canvas.drawCircle(x(10.8f), y(10.8f), 5.6f * u, strokePaint)
                canvas.drawLine(x(15.0f), y(15.0f), x(19.6f), y(19.6f), strokePaint)
            }

            TigerIcon.ENTER_SEND -> {
                // Optically nudged +0.6u right for triangle visual center
                scratchPath.moveTo(x(4.2f), y(11.5f))
                scratchPath.lineTo(x(20.2f), y(4.6f))
                scratchPath.lineTo(x(14.4f), y(20.0f))
                scratchPath.lineTo(x(11.1f), y(13.3f))
                scratchPath.close()
                canvas.drawPath(scratchPath, strokePaint)
                canvas.drawLine(x(11.1f), y(13.3f), x(20.0f), y(4.8f), strokePaint)
            }

            TigerIcon.ENTER_NEXT -> {
                canvas.drawLine(x(4.5f), y(12f), x(18.5f), y(12f), strokePaint)
                scratchPath.moveTo(x(13.5f), y(7.0f))
                scratchPath.lineTo(x(18.8f), y(12f))
                scratchPath.lineTo(x(13.5f), y(17.0f))
                canvas.drawPath(scratchPath, strokePaint)
            }

            TigerIcon.ENTER_DONE, TigerIcon.CHECK -> {
                scratchPath.moveTo(x(5.2f), y(12.6f))
                scratchPath.lineTo(x(9.8f), y(17.2f))
                scratchPath.lineTo(x(19.0f), y(7.4f))
                canvas.drawPath(scratchPath, strokePaint)
            }

            TigerIcon.CLOSE -> {
                canvas.drawLine(x(6.8f), y(6.8f), x(17.2f), y(17.2f), strokePaint)
                canvas.drawLine(x(17.2f), y(6.8f), x(6.8f), y(17.2f), strokePaint)
            }

            TigerIcon.CHEVRON_DOWN -> {
                scratchPath.moveTo(x(6.5f), y(9.5f))
                scratchPath.lineTo(x(12f), y(15.0f))
                scratchPath.lineTo(x(17.5f), y(9.5f))
                canvas.drawPath(scratchPath, strokePaint)
            }

            TigerIcon.CHEVRON_UP -> {
                scratchPath.moveTo(x(6.5f), y(14.5f))
                scratchPath.lineTo(x(12f), y(9.0f))
                scratchPath.lineTo(x(17.5f), y(14.5f))
                canvas.drawPath(scratchPath, strokePaint)
            }

            TigerIcon.CHEVRON_LEFT -> {
                scratchPath.moveTo(x(14.6f), y(6.5f))
                scratchPath.lineTo(x(9.2f), y(12f))
                scratchPath.lineTo(x(14.6f), y(17.5f))
                canvas.drawPath(scratchPath, strokePaint)
            }

            TigerIcon.CHEVRON_RIGHT -> {
                scratchPath.moveTo(x(9.4f), y(6.5f))
                scratchPath.lineTo(x(14.8f), y(12f))
                scratchPath.lineTo(x(9.4f), y(17.5f))
                canvas.drawPath(scratchPath, strokePaint)
            }

            TigerIcon.BACK_ARROW -> {
                canvas.drawLine(x(19f), y(12f), x(5.5f), y(12f), strokePaint)
                scratchPath.moveTo(x(10.8f), y(6.8f))
                scratchPath.lineTo(x(5.2f), y(12f))
                scratchPath.lineTo(x(10.8f), y(17.2f))
                canvas.drawPath(scratchPath, strokePaint)
            }

            TigerIcon.CLIPBOARD -> {
                scratchRect.set(x(6f), y(5.6f), x(18f), y(20f))
                canvas.drawRoundRect(scratchRect, 2.2f * u, 2.2f * u, strokePaint)
                scratchRect.set(x(9.2f), y(3.6f), x(14.8f), y(6.8f))
                canvas.drawRoundRect(scratchRect, 1.2f * u, 1.2f * u, strokePaint)
                canvas.drawLine(x(9.2f), y(11.4f), x(14.8f), y(11.4f), strokePaint)
                canvas.drawLine(x(9.2f), y(15.2f), x(13.4f), y(15.2f), strokePaint)
            }

            TigerIcon.GLOBE -> {
                canvas.drawCircle(x(12f), y(12f), 8.2f * u, strokePaint)
                canvas.drawLine(x(3.9f), y(12f), x(20.1f), y(12f), strokePaint)
                scratchRect.set(x(8.4f), y(3.8f), x(15.6f), y(20.2f))
                canvas.drawOval(scratchRect, strokePaint)
            }

            TigerIcon.SETTINGS -> {
                // Clean 2-track horizontal tuning sliders (crisper than tiny gear teeth at 16dp)
                canvas.drawLine(x(4.5f), y(8.2f), x(19.5f), y(8.2f), strokePaint)
                canvas.drawCircle(x(9.5f), y(8.2f), 2.3f * u, fillPaint)
                canvas.drawLine(x(4.5f), y(15.8f), x(19.5f), y(15.8f), strokePaint)
                canvas.drawCircle(x(15.0f), y(15.8f), 2.3f * u, fillPaint)
            }

            TigerIcon.CURSOR_EDIT -> {
                // I-beam cursor flanked by left/right nudges
                canvas.drawLine(x(12f), y(5.2f), x(12f), y(18.8f), strokePaint)
                canvas.drawLine(x(9.4f), y(5.2f), x(14.6f), y(5.2f), strokePaint)
                canvas.drawLine(x(9.4f), y(18.8f), x(14.6f), y(18.8f), strokePaint)

                scratchPath.moveTo(x(7.4f), y(9.4f))
                scratchPath.lineTo(x(4.6f), y(12f))
                scratchPath.lineTo(x(7.4f), y(14.6f))
                scratchPath.moveTo(x(16.6f), y(9.4f))
                scratchPath.lineTo(x(19.4f), y(12f))
                scratchPath.lineTo(x(16.6f), y(14.6f))
                canvas.drawPath(scratchPath, strokePaint)
            }

            TigerIcon.ONE_HAND_LEFT -> {
                scratchRect.set(x(4.2f), y(5.2f), x(19.8f), y(18.8f))
                canvas.drawRoundRect(scratchRect, 2.4f * u, 2.4f * u, strokePaint)
                scratchRect.set(x(6.2f), y(7.4f), x(14.2f), y(16.6f))
                canvas.drawRoundRect(scratchRect, 1.4f * u, 1.4f * u, fillPaint)
            }

            TigerIcon.ONE_HAND_RIGHT -> {
                scratchRect.set(x(4.2f), y(5.2f), x(19.8f), y(18.8f))
                canvas.drawRoundRect(scratchRect, 2.4f * u, 2.4f * u, strokePaint)
                scratchRect.set(x(9.8f), y(7.4f), x(17.8f), y(16.6f))
                canvas.drawRoundRect(scratchRect, 1.4f * u, 1.4f * u, fillPaint)
            }

            TigerIcon.EXPAND_FULL -> {
                scratchPath.moveTo(x(9f), y(5.5f))
                scratchPath.lineTo(x(5.5f), y(5.5f))
                scratchPath.lineTo(x(5.5f), y(9f))
                scratchPath.moveTo(x(15f), y(5.5f))
                scratchPath.lineTo(x(18.5f), y(5.5f))
                scratchPath.lineTo(x(18.5f), y(9f))
                scratchPath.moveTo(x(9f), y(18.5f))
                scratchPath.lineTo(x(5.5f), y(18.5f))
                scratchPath.lineTo(x(5.5f), y(15f))
                scratchPath.moveTo(x(15f), y(18.5f))
                scratchPath.lineTo(x(18.5f), y(18.5f))
                scratchPath.lineTo(x(18.5f), y(15f))
                canvas.drawPath(scratchPath, strokePaint)
            }

            TigerIcon.REVERSE_LOOKUP -> {
                // Magnifying glass with root cross inside
                canvas.drawCircle(x(10.6f), y(10.6f), 5.6f * u, strokePaint)
                canvas.drawLine(x(14.8f), y(14.8f), x(19.5f), y(19.5f), strokePaint)
                canvas.drawLine(x(8.4f), y(10.6f), x(12.8f), y(10.6f), strokePaint)
                canvas.drawLine(x(10.6f), y(8.4f), x(10.6f), y(12.8f), strokePaint)
            }

            TigerIcon.SHIELD_LOCK -> {
                scratchRect.set(x(6.2f), y(11.0f), x(17.8f), y(19.4f))
                canvas.drawRoundRect(scratchRect, 2.0f * u, 2.0f * u, strokePaint)
                scratchRect.set(x(8.6f), y(5.2f), x(15.4f), y(12.6f))
                canvas.drawArc(scratchRect, 180f, 180f, false, strokePaint)
            }
        }
    }

    private inline fun buildShiftArrow(
        path: Path,
        x: (Float) -> Float,
        y: (Float) -> Float,
        yOffset: Float,
    ) {
        path.moveTo(x(12f), y(5.2f + yOffset))
        path.lineTo(x(19.2f), y(12.6f + yOffset))
        path.lineTo(x(15.0f), y(12.6f + yOffset))
        path.lineTo(x(15.0f), y(17.6f + yOffset))
        path.lineTo(x(9.0f), y(17.6f + yOffset))
        path.lineTo(x(9.0f), y(12.6f + yOffset))
        path.lineTo(x(4.8f), y(12.6f + yOffset))
        path.close()
    }
}
