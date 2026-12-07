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
    SHIFT_OFF, SHIFT_SINGLE, SHIFT_CAPS, BACKSPACE, ENTER_RETURN, ENTER_SEARCH,
    ENTER_SEND, ENTER_NEXT, ENTER_DONE, CLOSE, CHEVRON_DOWN, CHEVRON_UP,
    CHEVRON_LEFT, CHEVRON_RIGHT, BACK_ARROW, CLIPBOARD, GLOBE, SETTINGS,
    CURSOR_EDIT, ONE_HAND_LEFT, ONE_HAND_RIGHT, EXPAND_FULL, REVERSE_LOOKUP,
    SHIELD_LOCK, CHECK,
}

object TigerIcons {
    fun drawable(context: Context, icon: TigerIcon, color: Int, sizeDp: Float = 18f, strokeDp: Float = 1.85f): Drawable {
        val d = context.resources.displayMetrics.density
        val sizePx = (sizeDp * d + 0.5f).toInt().coerceAtLeast(1)
        return object : Drawable() {
            private var alphaVal = 255
            private val path = Path()
            private val rect = RectF()
            private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                style = Paint.Style.STROKE; strokeCap = Paint.Cap.ROUND; strokeJoin = Paint.Join.ROUND; strokeWidth = strokeDp * d
            }
            private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
            override fun getIntrinsicWidth(): Int = sizePx
            override fun getIntrinsicHeight(): Int = sizePx
            override fun draw(canvas: Canvas) {
                val b = bounds
                val s = minOf(b.width(), b.height()).toFloat()
                if (s <= 0f) return
                strokePaint.color = color; strokePaint.alpha = (strokePaint.alpha * alphaVal) / 255
                fillPaint.color = color; fillPaint.alpha = (fillPaint.alpha * alphaVal) / 255
                drawAt(canvas, icon, b.exactCenterX(), b.exactCenterY(), s, strokePaint, fillPaint, path, rect)
            }
            override fun setAlpha(alpha: Int) { alphaVal = alpha; invalidateSelf() }
            override fun setColorFilter(cf: ColorFilter?) { strokePaint.colorFilter = cf; fillPaint.colorFilter = cf; invalidateSelf() }
            @Deprecated("Deprecated in Drawable") override fun getOpacity(): Int = PixelFormat.TRANSLUCENT
        }
    }

    fun drawCentered(
        canvas: Canvas, icon: TigerIcon, cx: Float, cy: Float, sizePx: Float, color: Int,
        strokeWidthPx: Float, strokePaint: Paint, fillPaint: Paint, scratchPath: Path, scratchRect: RectF,
    ) {
        strokePaint.apply {
            style = Paint.Style.STROKE; strokeCap = Paint.Cap.ROUND; strokeJoin = Paint.Join.ROUND
            strokeWidth = strokeWidthPx; this.color = color
        }
        fillPaint.apply { style = Paint.Style.FILL; this.color = color }
        drawAt(canvas, icon, cx, cy, sizePx, strokePaint, fillPaint, scratchPath, scratchRect)
    }

    private fun drawAt(
        canvas: Canvas, icon: TigerIcon, cx: Float, cy: Float, sizePx: Float,
        sp: Paint, fp: Paint, p: Path, r: RectF,
    ) {
        val u = sizePx / 24f
        val left = cx - 12f * u
        val top = cy - 12f * u
        fun x(v: Float): Float = left + v * u
        fun y(v: Float): Float = top + v * u
        fun line(x1: Float, y1: Float, x2: Float, y2: Float) = canvas.drawLine(x(x1), y(y1), x(x2), y(y2), sp)
        fun poly(vararg pts: Float) {
            p.reset(); p.moveTo(x(pts[0]), y(pts[1]))
            var i = 2
            while (i < pts.size) { p.lineTo(x(pts[i]), y(pts[i + 1])); i += 2 }
            canvas.drawPath(p, sp)
        }
        fun rrect(l: Float, t: Float, ri: Float, b: Float, rad: Float, paint: Paint = sp) {
            r.set(x(l), y(t), x(ri), y(b))
            canvas.drawRoundRect(r, rad * u, rad * u, paint)
        }

        p.reset()
        when (icon) {
            TigerIcon.SHIFT_OFF -> { buildShiftArrow(p, ::x, ::y, 0f); canvas.drawPath(p, sp) }
            TigerIcon.SHIFT_SINGLE -> { buildShiftArrow(p, ::x, ::y, 0f); canvas.drawPath(p, fp); canvas.drawPath(p, sp) }
            TigerIcon.SHIFT_CAPS -> {
                buildShiftArrow(p, ::x, ::y, -1.5f); canvas.drawPath(p, fp); canvas.drawPath(p, sp)
                line(8.2f, 20.2f, 15.8f, 20.2f)
            }
            TigerIcon.BACKSPACE -> {
                p.moveTo(x(8.6f), y(6f)); p.lineTo(x(19.2f), y(6f)); p.quadTo(x(20.8f), y(6f), x(20.8f), y(7.6f))
                p.lineTo(x(20.8f), y(16.4f)); p.quadTo(x(20.8f), y(18f), x(19.2f), y(18f))
                p.lineTo(x(8.6f), y(18f)); p.lineTo(x(3.4f), y(12f)); p.close()
                canvas.drawPath(p, sp); line(11.4f, 9.7f, 16.0f, 14.3f); line(16.0f, 9.7f, 11.4f, 14.3f)
            }
            TigerIcon.ENTER_RETURN -> {
                p.moveTo(x(19f), y(6.5f)); p.lineTo(x(19f), y(12.2f)); p.quadTo(x(19f), y(14.5f), x(16.7f), y(14.5f))
                p.lineTo(x(5.5f), y(14.5f)); canvas.drawPath(p, sp)
                poly(9.5f, 10.3f, 5.2f, 14.5f, 9.5f, 18.7f)
            }
            TigerIcon.ENTER_SEARCH -> { canvas.drawCircle(x(10.8f), y(10.8f), 5.6f * u, sp); line(15.0f, 15.0f, 19.6f, 19.6f) }
            TigerIcon.ENTER_SEND -> {
                p.moveTo(x(4.2f), y(11.5f)); p.lineTo(x(20.2f), y(4.6f)); p.lineTo(x(14.4f), y(20.0f)); p.lineTo(x(11.1f), y(13.3f)); p.close()
                canvas.drawPath(p, sp); line(11.1f, 13.3f, 20.0f, 4.8f)
            }
            TigerIcon.ENTER_NEXT -> { line(4.5f, 12f, 18.5f, 12f); poly(13.5f, 7.0f, 18.8f, 12f, 13.5f, 17.0f) }
            TigerIcon.ENTER_DONE, TigerIcon.CHECK -> poly(5.2f, 12.6f, 9.8f, 17.2f, 19.0f, 7.4f)
            TigerIcon.CLOSE -> { line(6.8f, 6.8f, 17.2f, 17.2f); line(17.2f, 6.8f, 6.8f, 17.2f) }
            TigerIcon.CHEVRON_DOWN -> poly(6.5f, 9.5f, 12f, 15.0f, 17.5f, 9.5f)
            TigerIcon.CHEVRON_UP -> poly(6.5f, 14.5f, 12f, 9.0f, 17.5f, 14.5f)
            TigerIcon.CHEVRON_LEFT -> poly(14.6f, 6.5f, 9.2f, 12f, 14.6f, 17.5f)
            TigerIcon.CHEVRON_RIGHT -> poly(9.4f, 6.5f, 14.8f, 12f, 9.4f, 17.5f)
            TigerIcon.BACK_ARROW -> { line(19f, 12f, 5.5f, 12f); poly(10.8f, 6.8f, 5.2f, 12f, 10.8f, 17.2f) }
            TigerIcon.CLIPBOARD -> {
                rrect(6f, 5.6f, 18f, 20f, 2.2f); rrect(9.2f, 3.6f, 14.8f, 6.8f, 1.2f)
                line(9.2f, 11.4f, 14.8f, 11.4f); line(9.2f, 15.2f, 13.4f, 15.2f)
            }
            TigerIcon.GLOBE -> {
                canvas.drawCircle(x(12f), y(12f), 8.2f * u, sp); line(3.9f, 12f, 20.1f, 12f)
                r.set(x(8.4f), y(3.8f), x(15.6f), y(20.2f)); canvas.drawOval(r, sp)
            }
            TigerIcon.SETTINGS -> {
                line(4.5f, 8.2f, 19.5f, 8.2f); canvas.drawCircle(x(9.5f), y(8.2f), 2.3f * u, fp)
                line(4.5f, 15.8f, 19.5f, 15.8f); canvas.drawCircle(x(15.0f), y(15.8f), 2.3f * u, fp)
            }
            TigerIcon.CURSOR_EDIT -> {
                line(12f, 5.2f, 12f, 18.8f); line(9.4f, 5.2f, 14.6f, 5.2f); line(9.4f, 18.8f, 14.6f, 18.8f)
                p.moveTo(x(7.4f), y(9.4f)); p.lineTo(x(4.6f), y(12f)); p.lineTo(x(7.4f), y(14.6f))
                p.moveTo(x(16.6f), y(9.4f)); p.lineTo(x(19.4f), y(12f)); p.lineTo(x(16.6f), y(14.6f))
                canvas.drawPath(p, sp)
            }
            TigerIcon.ONE_HAND_LEFT -> { rrect(4.2f, 5.2f, 19.8f, 18.8f, 2.4f); rrect(6.2f, 7.4f, 14.2f, 16.6f, 1.4f, fp) }
            TigerIcon.ONE_HAND_RIGHT -> { rrect(4.2f, 5.2f, 19.8f, 18.8f, 2.4f); rrect(9.8f, 7.4f, 17.8f, 16.6f, 1.4f, fp) }
            TigerIcon.EXPAND_FULL -> {
                p.moveTo(x(9f), y(5.5f)); p.lineTo(x(5.5f), y(5.5f)); p.lineTo(x(5.5f), y(9f))
                p.moveTo(x(15f), y(5.5f)); p.lineTo(x(18.5f), y(5.5f)); p.lineTo(x(18.5f), y(9f))
                p.moveTo(x(9f), y(18.5f)); p.lineTo(x(5.5f), y(18.5f)); p.lineTo(x(5.5f), y(15f))
                p.moveTo(x(15f), y(18.5f)); p.lineTo(x(18.5f), y(18.5f)); p.lineTo(x(18.5f), y(15f))
                canvas.drawPath(p, sp)
            }
            TigerIcon.REVERSE_LOOKUP -> {
                canvas.drawCircle(x(10.6f), y(10.6f), 5.6f * u, sp); line(14.8f, 14.8f, 19.5f, 19.5f)
                line(8.4f, 10.6f, 12.8f, 10.6f); line(10.6f, 8.4f, 10.6f, 12.8f)
            }
            TigerIcon.SHIELD_LOCK -> {
                rrect(6.2f, 11.0f, 17.8f, 19.4f, 2.0f)
                r.set(x(8.6f), y(5.2f), x(15.4f), y(12.6f)); canvas.drawArc(r, 180f, 180f, false, sp)
            }
        }
    }

    private inline fun buildShiftArrow(path: Path, x: (Float) -> Float, y: (Float) -> Float, dy: Float) {
        path.moveTo(x(12f), y(5.2f + dy)); path.lineTo(x(19.2f), y(12.6f + dy)); path.lineTo(x(15.0f), y(12.6f + dy))
        path.lineTo(x(15.0f), y(17.6f + dy)); path.lineTo(x(9.0f), y(17.6f + dy)); path.lineTo(x(9.0f), y(12.6f + dy))
        path.lineTo(x(4.8f), y(12.6f + dy)); path.close()
    }
}
