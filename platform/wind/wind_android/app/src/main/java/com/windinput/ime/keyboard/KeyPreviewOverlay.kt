package com.windinput.ime.keyboard

import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface

/**
 * 根层自绘按键预览气泡的状态机与几何计算（纯 JVM，零 `android.*` 依赖）。
 *
 * 采用单气泡即时切换模型：
 * - [show] 立即替换当前气泡，`alpha = 1f`，记录 `shownAtMs`。
 * - [release] 从 `max(shownAtMs + MIN_VISIBLE_MS, nowMs)` 开始淡出，经 [FADE_OUT_MS] 缓出归零，
 *   期间气泡轻微回落 [RELEASE_DROP_DP] 并微缩 `1.0f -> 0.94f`。
 * - [cancel] 0ms 瞬时清空状态。
 */
class KeyPreviewState {

    /** 纯 JVM 矩形边界，避免依赖 `android.graphics.RectF`。 */
    data class Bounds(
        val left: Float,
        val top: Float,
        val right: Float,
        val bottom: Float,
    ) {
        val width: Float get() = right - left
        val height: Float get() = bottom - top
        val centerX: Float get() = (left + right) * 0.5f
        val centerY: Float get() = (top + bottom) * 0.5f
    }

    /** 供 [KeyPreviewRenderer] 复用的采样快照，零对象分配。 */
    class RenderFrame(
        var left: Float = 0f,
        var top: Float = 0f,
        var right: Float = 0f,
        var bottom: Float = 0f,
        var alpha: Float = 0f,
        var scale: Float = 1f,
        var offsetY: Float = 0f,
        var textSizePx: Float = 0f,
        var density: Float = 1f,
        var label: String = "",
    ) {
        val centerX: Float get() = (left + right) * 0.5f
        val centerY: Float get() = (top + bottom) * 0.5f
    }

    private var visible = false
    private var label = ""
    private var bubble = Bounds(0f, 0f, 0f, 0f)
    private var textSizePx = 0f
    private var density = 1f
    private var shownAtMs = 0L
    private var fadeStartMs = NOT_RELEASING

    val isVisible: Boolean get() = visible

    /** 立即显示并替换当前气泡。 */
    fun show(
        keyRect: Bounds,
        clampBounds: Bounds,
        label: String,
        textWidthPx: Float,
        density: Float,
        nowMs: Long,
    ) {
        if (label.isEmpty()) {
            cancel()
            return
        }
        val safeDensity = density.coerceAtLeast(0.5f)
        this.label = label
        this.bubble = computeBubbleBounds(keyRect, clampBounds, textWidthPx, safeDensity)
        this.textSizePx = textSizeDp(label) * safeDensity
        this.density = safeDensity
        this.shownAtMs = nowMs
        this.fadeStartMs = NOT_RELEASING
        this.visible = true
    }

    /** 正常抬手后进入最短驻留 + 淡出阶段；重复调用不会顺延结束时间。 */
    fun release(nowMs: Long): Boolean {
        if (!visible || fadeStartMs != NOT_RELEASING) return false
        fadeStartMs = maxOf(shownAtMs + MIN_VISIBLE_MS, nowMs)
        return true
    }

    /** 0ms 瞬时清空当前气泡。 */
    fun cancel(): Boolean {
        val wasVisible = visible
        visible = false
        label = ""
        fadeStartMs = NOT_RELEASING
        return wasVisible
    }

    /** 是否仍需继续驱动动画帧（静态按住期间返回 `false`，避免无效重绘）。 */
    fun isAnimating(nowMs: Long): Boolean =
        visible && fadeStartMs != NOT_RELEASING && nowMs < fadeStartMs + FADE_OUT_MS

    /** 采样 [nowMs] 时刻的渲染参数写入 [out]；若气泡已结束或不可见则返回 `false`。 */
    fun sample(nowMs: Long, out: RenderFrame): Boolean {
        if (!visible) return false
        val fadeStart = fadeStartMs
        if (fadeStart == NOT_RELEASING || nowMs < fadeStart) {
            fillFrame(out, alpha = 1f, scale = 1f, offsetY = 0f)
            return true
        }
        val elapsed = (nowMs - fadeStart).coerceAtLeast(0L)
        if (elapsed >= FADE_OUT_MS) {
            cancel()
            return false
        }
        val t = (elapsed.toFloat() / FADE_OUT_MS.toFloat()).coerceIn(0f, 1f)
        val eased = 1f - (1f - t) * (1f - t)
        val alpha = (1f - eased).coerceIn(0f, 1f)
        val scale = 1f + (RELEASE_END_SCALE - 1f) * eased
        val offsetY = RELEASE_DROP_DP * density * eased
        fillFrame(out, alpha = alpha, scale = scale, offsetY = offsetY)
        return true
    }

    private fun fillFrame(out: RenderFrame, alpha: Float, scale: Float, offsetY: Float) {
        out.left = bubble.left
        out.top = bubble.top
        out.right = bubble.right
        out.bottom = bubble.bottom
        out.alpha = alpha
        out.scale = scale
        out.offsetY = offsetY
        out.textSizePx = textSizePx
        out.density = density
        out.label = label
    }

    companion object {
        private const val NOT_RELEASING = -1L

        const val MIN_VISIBLE_MS = 60L
        const val FADE_OUT_MS = 60L

        const val BUBBLE_HEIGHT_DP = 48f
        const val MIN_BUBBLE_WIDTH_DP = 46f
        const val HORIZONTAL_PAD_DP = 18f
        const val CORNER_RADIUS_DP = 13f
        const val GAP_ABOVE_KEY_DP = 6f
        const val SIDE_MARGIN_DP = 4f
        const val TOP_CLAMP_DP = 2f
        const val STROKE_WIDTH_DP = 1f

        const val RELEASE_DROP_DP = 2f
        const val RELEASE_END_SCALE = 0.94f

        const val TEXT_SIZE_SINGLE_DP = 25f
        const val TEXT_SIZE_DOUBLE_DP = 18f
        const val TEXT_SIZE_MULTI_DP = 14f

        /** 按 Unicode 码点数选择气泡字号（单位 dp，严禁使用 sp 以防系统字体放大溢出）。 */
        fun textSizeDp(label: String): Float {
            val count = label.codePointCount(0, label.length)
            return when {
                count <= 1 -> TEXT_SIZE_SINGLE_DP
                count == 2 -> TEXT_SIZE_DOUBLE_DP
                else -> TEXT_SIZE_MULTI_DP
            }
        }

        /** 计算悬浮圆角胶囊在容器坐标系内的位置与尺寸。 */
        fun computeBubbleBounds(
            keyRect: Bounds,
            clampBounds: Bounds,
            textWidthPx: Float,
            density: Float,
        ): Bounds {
            val width = maxOf(MIN_BUBBLE_WIDTH_DP * density, textWidthPx + HORIZONTAL_PAD_DP * density)
            val height = BUBBLE_HEIGHT_DP * density
            val sideMargin = SIDE_MARGIN_DP * density
            val minLeft = clampBounds.left + sideMargin
            val maxLeft = clampBounds.right - sideMargin - width
            val desiredLeft = keyRect.centerX - width * 0.5f
            val left = if (maxLeft >= minLeft) {
                desiredLeft.coerceIn(minLeft, maxLeft)
            } else {
                // 极端窄容器（如超窄单手宽度 + 长提示文案）：居中于容器避免 coerceIn 异常
                clampBounds.centerX - width * 0.5f
            }
            val desiredTop = keyRect.top - GAP_ABOVE_KEY_DP * density - height
            val top = maxOf(TOP_CLAMP_DP * density, desiredTop)
            return Bounds(left = left, top = top, right = left + width, bottom = top + height)
        }

        /** 按 [factor]（0..1）缩放 ARGB 颜色的 alpha 通道。 */
        fun scaleColorAlpha(color: Int, factor: Float): Int {
            val origA = (color ushr 24) and 0xFF
            val newA = (origA * factor.coerceIn(0f, 1f)).toInt().coerceIn(0, 255)
            return (color and 0x00FFFFFF) or (newA shl 24)
        }
    }
}

/**
 * 根层自绘按键预览气泡渲染器（零对象分配 [draw]）：
 * 在 [InputRootView.dispatchDraw] 末尾直接画到 Canvas 上，零额外子 View、零 PopupWindow IPC。
 * 硬件加速下使用柔和 `setShadowLayer`（不开 `LAYER_TYPE_SOFTWARE`）+ 1dp 描边 + 圆角填充。
 */
class KeyPreviewRenderer(initialDensity: Float) {

    val state = KeyPreviewState()

    private val frame = KeyPreviewState.RenderFrame()
    private val drawRect = RectF()
    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
    }
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        typeface = Typeface.DEFAULT
    }

    private var baseFillColor = 0
    private var baseBorderColor = 0
    private var baseTextColor = 0
    private var baseShadowColor = 0
    private var shadowRadiusPx = 0f
    private var shadowDyPx = 0f
    private var lastShadowColor = 0
    private var lastShadowRadius = -1f
    private var lastShadowDy = -1f

    init {
        applyTheme(initialDensity)
    }

    /** 主题切换或密度变化时刷新配色与阴影参数。 */
    fun applyTheme(density: Float) {
        val safeDensity = density.coerceAtLeast(0.5f)
        val p = Palette.current
        baseFillColor = p.popupBackground
        baseBorderColor = p.popupBorder
        baseTextColor = p.popupText
        baseShadowColor = p.popupShadow
        shadowRadiusPx = SHADOW_RADIUS_DP * safeDensity
        shadowDyPx = SHADOW_DY_DP * safeDensity
        strokePaint.strokeWidth = KeyPreviewState.STROKE_WIDTH_DP * safeDensity
        updateShadow(baseShadowColor)
    }

    /** 显示/替换当前预览气泡，[keyRect] 与 [clampBounds] 须已换算到根视图坐标系。 */
    fun show(
        keyRect: KeyPreviewState.Bounds,
        clampBounds: KeyPreviewState.Bounds,
        label: String,
        density: Float,
        nowMs: Long,
    ) {
        if (label.isEmpty()) {
            state.cancel()
            return
        }
        val safeDensity = density.coerceAtLeast(0.5f)
        textPaint.textSize = KeyPreviewState.textSizeDp(label) * safeDensity
        val textWidth = textPaint.measureText(label)
        state.show(keyRect, clampBounds, label, textWidth, safeDensity, nowMs)
    }

    fun release(nowMs: Long): Boolean = state.release(nowMs)

    fun cancel(): Boolean = state.cancel()

    /** 绘制当前气泡；返回 `true` 表示仍在驻留或淡出动画中，宿主应继续 `postInvalidateOnAnimation()`。 */
    fun draw(canvas: Canvas, nowMs: Long): Boolean {
        if (!state.sample(nowMs, frame)) return false

        val d = frame.density
        val alpha = frame.alpha
        val radius = KeyPreviewState.CORNER_RADIUS_DP * d
        val strokeWidth = KeyPreviewState.STROKE_WIDTH_DP * d
        val halfStroke = strokeWidth * 0.5f

        val fillColor = KeyPreviewState.scaleColorAlpha(baseFillColor, alpha)
        val borderColor = KeyPreviewState.scaleColorAlpha(baseBorderColor, alpha)
        val textColor = KeyPreviewState.scaleColorAlpha(baseTextColor, alpha)
        val shadowColor = KeyPreviewState.scaleColorAlpha(baseShadowColor, alpha)

        fillPaint.color = fillColor
        strokePaint.color = borderColor
        strokePaint.strokeWidth = strokeWidth
        textPaint.color = textColor
        textPaint.textSize = frame.textSizePx
        updateShadow(shadowColor)

        val needTransform = frame.offsetY != 0f || frame.scale != 1f
        val saveCount = if (needTransform) canvas.save() else 0
        if (needTransform) {
            if (frame.offsetY != 0f) {
                canvas.translate(0f, frame.offsetY)
            }
            if (frame.scale != 1f) {
                canvas.scale(frame.scale, frame.scale, frame.centerX, frame.bottom)
            }
        }

        drawRect.set(frame.left, frame.top, frame.right, frame.bottom)
        canvas.drawRoundRect(drawRect, radius, radius, fillPaint)

        drawRect.inset(halfStroke, halfStroke)
        val innerRadius = (radius - halfStroke).coerceAtLeast(0f)
        canvas.drawRoundRect(drawRect, innerRadius, innerRadius, strokePaint)

        val baseline = drawRect.centerY() - (textPaint.descent() + textPaint.ascent()) * 0.5f
        canvas.drawText(frame.label, drawRect.centerX(), baseline, textPaint)

        if (needTransform) {
            canvas.restoreToCount(saveCount)
        }
        return state.isAnimating(nowMs)
    }

    private fun updateShadow(shadowColor: Int) {
        if (shadowColor == lastShadowColor &&
            shadowRadiusPx == lastShadowRadius &&
            shadowDyPx == lastShadowDy
        ) {
            return
        }
        lastShadowColor = shadowColor
        lastShadowRadius = shadowRadiusPx
        lastShadowDy = shadowDyPx
        fillPaint.setShadowLayer(shadowRadiusPx, 0f, shadowDyPx, shadowColor)
    }

    private companion object {
        const val SHADOW_RADIUS_DP = 6f
        const val SHADOW_DY_DP = 2f
    }
}
