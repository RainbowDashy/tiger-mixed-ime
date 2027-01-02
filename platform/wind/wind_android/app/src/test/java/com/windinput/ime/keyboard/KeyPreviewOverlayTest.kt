package com.windinput.ime.keyboard

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class KeyPreviewOverlayTest {

    private val frame = KeyPreviewState.RenderFrame()
    private val defaultClamp = KeyPreviewState.Bounds(0f, 0f, 360f, 240f)

    @Test
    fun singleBubbleReplacesImmediatelyAtFullAlpha() {
        val state = KeyPreviewState()
        val keyA = KeyPreviewState.Bounds(20f, 120f, 56f, 171f)
        val keyB = KeyPreviewState.Bounds(120f, 120f, 156f, 171f)

        state.show(keyA, defaultClamp, "a", textWidthPx = 12f, density = 1f, nowMs = 100L)
        assertTrue(state.release(110L))
        assertTrue(state.isAnimating(120L))

        // 立即切换到新键：重置为静态全不透明，不再处于淡出态
        state.show(keyB, defaultClamp, "b", textWidthPx = 12f, density = 1f, nowMs = 125L)
        assertFalse(state.isAnimating(125L))
        assertTrue(state.sample(125L, frame))
        assertEquals("b", frame.label)
        assertEquals(1f, frame.alpha, 1e-4f)
        assertEquals(1f, frame.scale, 1e-4f)
        assertEquals(0f, frame.offsetY, 1e-4f)
        assertEquals(keyB.centerX, frame.centerX, 1e-4f)
    }

    @Test
    fun fastTapHoldsMinVisibleThenFadesWithDropAndScale() {
        val state = KeyPreviewState()
        val key = KeyPreviewState.Bounds(100f, 140f, 140f, 190f)
        val density = 2f

        state.show(key, KeyPreviewState.Bounds(0f, 0f, 720f, 480f), "k", textWidthPx = 24f, density = density, nowMs = 100L)
        assertTrue(state.release(115L))

        // 驻留期：shownAtMs + 60 = 160ms 前维持满不透明、零位移、1.0x
        assertTrue(state.isAnimating(159L))
        assertTrue(state.sample(159L, frame))
        assertEquals(1f, frame.alpha, 1e-4f)
        assertEquals(1f, frame.scale, 1e-4f)
        assertEquals(0f, frame.offsetY, 1e-4f)

        // 淡出中点（160 + 30 = 190ms）：t=0.5, eased=0.75
        assertTrue(state.isAnimating(190L))
        assertTrue(state.sample(190L, frame))
        assertEquals(0.25f, frame.alpha, 1e-4f)
        assertEquals(0.955f, frame.scale, 1e-4f)
        assertEquals(1.5f * density, frame.offsetY, 1e-4f)

        // 重复 release 不顺延结束时间
        assertFalse(state.release(200L))

        // 结束点（160 + 60 = 220ms）彻底清除
        assertFalse(state.isAnimating(220L))
        assertFalse(state.sample(220L, frame))
        assertFalse(state.isVisible)
    }

    @Test
    fun longHoldFadesImmediatelyAndCancelClearsInstantly() {
        val state = KeyPreviewState()
        val key = KeyPreviewState.Bounds(100f, 140f, 140f, 190f)

        state.show(key, defaultClamp, "m", textWidthPx = 12f, density = 1f, nowMs = 100L)
        assertTrue(state.release(500L))
        assertTrue(state.sample(530L, frame))
        assertTrue("expected fading alpha in (0, 1), got ${frame.alpha}", frame.alpha > 0f && frame.alpha < 1f)
        assertFalse(state.sample(560L, frame))

        state.show(key, defaultClamp, "n", textWidthPx = 12f, density = 1f, nowMs = 600L)
        assertTrue(state.cancel())
        assertFalse(state.isVisible)
        assertFalse(state.isAnimating(600L))
        assertFalse(state.sample(600L, frame))
    }

    @Test
    fun geometryExpandsForWideLabelAndClampsEdgesAndTop() {
        // 常规居中键：minWidth = 46dp, height = 48dp, gap = 6dp
        val center = KeyPreviewState.computeBubbleBounds(
            keyRect = KeyPreviewState.Bounds(160f, 120f, 200f, 170f),
            clampBounds = defaultClamp,
            textWidthPx = 12f,
            density = 1f,
        )
        assertEquals(46f, center.width, 1e-4f)
        assertEquals(48f, center.height, 1e-4f)
        assertEquals(180f, center.centerX, 1e-4f)
        assertEquals(114f, center.bottom, 1e-4f)

        // 宽提示文案（如 "↵ 换行"）：自动撑宽为 textWidth + 18dp
        val wide = KeyPreviewState.computeBubbleBounds(
            keyRect = KeyPreviewState.Bounds(160f, 120f, 200f, 170f),
            clampBounds = defaultClamp,
            textWidthPx = 60f,
            density = 1f,
        )
        assertEquals(78f, wide.width, 1e-4f)

        // 左边缘键（模拟右手单手模式整体右偏 100px）：水平钳制在 clampBounds.left + 4dp
        val oneHandClamp = KeyPreviewState.Bounds(100f, 42f, 360f, 240f)
        val leftEdge = KeyPreviewState.computeBubbleBounds(
            keyRect = KeyPreviewState.Bounds(102f, 120f, 130f, 170f),
            clampBounds = oneHandClamp,
            textWidthPx = 10f,
            density = 1f,
        )
        assertEquals(104f, leftEdge.left, 1e-4f)

        // 右边缘键：水平钳制在 clampBounds.right - 4dp
        val rightEdge = KeyPreviewState.computeBubbleBounds(
            keyRect = KeyPreviewState.Bounds(330f, 120f, 358f, 170f),
            clampBounds = oneHandClamp,
            textWidthPx = 10f,
            density = 1f,
        )
        assertEquals(356f, rightEdge.right, 1e-4f)

        // 顶排 + 极矮条区（42dp）：顶边钳制在 y >= 2dp
        val topRow = KeyPreviewState.computeBubbleBounds(
            keyRect = KeyPreviewState.Bounds(160f, 46f, 200f, 96f),
            clampBounds = oneHandClamp,
            textWidthPx = 12f,
            density = 1f,
        )
        assertEquals(2f, topRow.top, 1e-4f)
        assertEquals(50f, topRow.bottom, 1e-4f)

        // 极端窄容器：不抛异常，居中摆放
        val ultraNarrow = KeyPreviewState.computeBubbleBounds(
            keyRect = KeyPreviewState.Bounds(10f, 120f, 30f, 170f),
            clampBounds = KeyPreviewState.Bounds(0f, 0f, 40f, 240f),
            textWidthPx = 60f,
            density = 1f,
        )
        assertEquals(20f, ultraNarrow.centerX, 1e-4f)
    }

    @Test
    fun textSizeUsesDpByCodePointCount() {
        assertEquals(25f, KeyPreviewState.textSizeDp("a"), 1e-4f)
        assertEquals(25f, KeyPreviewState.textSizeDp("中"), 1e-4f)
        assertEquals(25f, KeyPreviewState.textSizeDp("😀"), 1e-4f)
        assertEquals(18f, KeyPreviewState.textSizeDp("ab"), 1e-4f)
        assertEquals(18f, KeyPreviewState.textSizeDp("换行"), 1e-4f)
        assertEquals(14f, KeyPreviewState.textSizeDp("↵ 换行"), 1e-4f)
    }

    @Test
    fun scaleColorAlphaPreservesRgbAndClamps() {
        assertEquals(0x80123456.toInt(), KeyPreviewState.scaleColorAlpha(0xFF123456.toInt(), 0.502f))
        assertEquals(0x00123456, KeyPreviewState.scaleColorAlpha(0xFF123456.toInt(), -1f))
        assertEquals(0xFF123456.toInt(), KeyPreviewState.scaleColorAlpha(0xFF123456.toInt(), 2f))
    }
}
