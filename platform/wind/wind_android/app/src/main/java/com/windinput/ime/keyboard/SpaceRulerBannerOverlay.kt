package com.windinput.ime.keyboard

import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RectF
import android.text.TextPaint
import android.text.TextUtils

/**
 * 根层空格刻度选词预览胶囊（平行于 `KeyPreviewRenderer`，零 IPC、零修改后者）。
 *
 * 在 `InputRootView.dispatchDraw` 中绘制于空格键正上方（跨 `KeyboardView` 顶边不被裁切，
 * 左右自动钳在根视图边界内），用于消除 Hex 双手满宽「手向左、顶栏向右」的视觉反向感与拇指遮挡。
 */
internal class SpaceRulerBannerOverlay(private var density: Float) {

    private var visible = false
    private var cancelled = false
    private var slotIndex = 0
    private var rawText = ""
    private var displayText = ""

    private var anchorLeft = 0f
    private var anchorTop = 0f
    private var anchorRight = 0f
    private var rootWidth = 0f

    private val rect = RectF()
    private val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val borderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
    }
    private val shadowPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val badgePaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        isFakeBoldText = true
    }
    private val textPaint = TextPaint(Paint.ANTI_ALIAS_FLAG)

    private var badgeWidth = 0f
    private var textWidth = 0f

    init {
        applyTheme(density)
    }

    fun applyTheme(density: Float) {
        this.density = density.coerceAtLeast(0.5f)
        val p = Palette.current
        bgPaint.color = p.popupBackground
        borderPaint.color = p.accent
        borderPaint.strokeWidth = 1.25f * this.density
        shadowPaint.color = p.popupShadow
        badgePaint.color = p.accentText
        badgePaint.textSize = 14f * this.density
        textPaint.color = p.popupText
        textPaint.textSize = 14.5f * this.density
        remeasure()
    }

    fun show(
        spaceRectInRoot: RectF,
        rootWidthPx: Float,
        slotIndex: Int,
        candidateText: String,
        cancelled: Boolean,
    ) {
        this.anchorLeft = spaceRectInRoot.left
        this.anchorTop = spaceRectInRoot.top
        this.anchorRight = spaceRectInRoot.right
        this.rootWidth = rootWidthPx
        this.slotIndex = slotIndex
        this.rawText = candidateText
        this.cancelled = cancelled
        this.visible = true
        val p = Palette.current
        borderPaint.color = if (cancelled) p.border else p.accent
        badgePaint.color = if (cancelled) p.hint else p.accentText
        textPaint.color = if (cancelled) p.hint else p.popupText
        remeasure()
    }

    fun hide(): Boolean {
        val was = visible
        visible = false
        rawText = ""
        displayText = ""
        return was
    }

    private fun badgeText(): String =
        if (cancelled) "×" else SpaceCandidateRuler.circledBadge(slotIndex)

    private fun bodyText(): String =
        if (cancelled) "松手取消" else rawText

    private fun remeasure() {
        if (!visible || rootWidth <= 0f) return
        val sideMargin = 8f * density
        val padH = 12f * density
        val gap = 6f * density
        val maxBannerW = (rootWidth - sideMargin * 2f).coerceAtLeast(80f * density)
        val badge = badgeText()
        badgeWidth = badgePaint.measureText(badge)
        val maxTextW = (maxBannerW - padH * 2f - badgeWidth - gap).coerceAtLeast(24f * density)
        displayText = TextUtils.ellipsize(bodyText(), textPaint, maxTextW, TextUtils.TruncateAt.END).toString()
        textWidth = textPaint.measureText(displayText)
    }

    fun draw(canvas: Canvas) {
        if (!visible || rootWidth <= 0f) return
        val padH = 12f * density
        val gap = 6f * density
        val sideMargin = 8f * density
        val bannerH = 34f * density
        val aboveGap = 10f * density
        val bannerW = (padH * 2f + badgeWidth + gap + textWidth)
            .coerceAtMost((rootWidth - sideMargin * 2f).coerceAtLeast(60f * density))

        val centerX = (anchorLeft + anchorRight) * 0.5f
        val left = (centerX - bannerW * 0.5f).coerceIn(sideMargin, (rootWidth - sideMargin - bannerW).coerceAtLeast(sideMargin))
        val bottom = (anchorTop - aboveGap).coerceAtLeast(bannerH + 2f * density)
        val top = bottom - bannerH
        rect.set(left, top, left + bannerW, bottom)
        val radius = bannerH * 0.5f

        canvas.save()
        canvas.translate(0f, 2f * density)
        canvas.drawRoundRect(rect, radius, radius, shadowPaint)
        canvas.restore()

        canvas.drawRoundRect(rect, radius, radius, bgPaint)
        canvas.drawRoundRect(rect, radius, radius, borderPaint)

        val badgeX = left + padH
        val badgeY = rect.centerY() - (badgePaint.ascent() + badgePaint.descent()) * 0.5f
        canvas.drawText(badgeText(), badgeX, badgeY, badgePaint)

        val textX = badgeX + badgeWidth + gap
        val textY = rect.centerY() - (textPaint.ascent() + textPaint.descent()) * 0.5f
        canvas.drawText(displayText, textX, textY, textPaint)
    }
}
