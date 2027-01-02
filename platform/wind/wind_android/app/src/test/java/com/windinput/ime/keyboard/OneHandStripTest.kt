package com.windinput.ime.keyboard

import android.view.View
import android.view.ViewGroup
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class OneHandStripTest {

    /** 开关：关着 → 上次那一侧（没用过是右手）；开着 → 关 */
    @Test
    fun toggleRemembersLastSide() {
        assertEquals(OneHandStrip.RIGHT, OneHandStrip.toggled(OneHandStrip.OFF, ""))
        assertEquals(OneHandStrip.LEFT, OneHandStrip.toggled(OneHandStrip.OFF, OneHandStrip.LEFT))
        assertEquals(OneHandStrip.OFF, OneHandStrip.toggled(OneHandStrip.RIGHT, OneHandStrip.RIGHT))
        assertEquals(OneHandStrip.OFF, OneHandStrip.toggled(OneHandStrip.LEFT, OneHandStrip.RIGHT))
    }

    @Test
    fun switchSideFlips() {
        assertEquals(OneHandStrip.LEFT, OneHandStrip.otherSide(OneHandStrip.RIGHT))
        assertEquals(OneHandStrip.RIGHT, OneHandStrip.otherSide(OneHandStrip.LEFT))
    }

    @Test
    fun widthPercentClampsAndSplitsComplementarily() {
        assertEquals(OneHandStrip.MIN_WIDTH_PERCENT, OneHandStrip.clampWidthPercent(20))
        assertEquals(OneHandStrip.MAX_WIDTH_PERCENT, OneHandStrip.clampWidthPercent(99))
        assertEquals(75, OneHandStrip.clampWidthPercent(75))

        assertEquals(0.82f, OneHandStrip.keyboardFraction(OneHandStrip.DEFAULT_WIDTH_PERCENT), 1e-6f)
        assertEquals(0.18f, OneHandStrip.stripFraction(OneHandStrip.DEFAULT_WIDTH_PERCENT), 1e-6f)
        assertEquals(OneHandStrip.WIDTH_FRACTION, OneHandStrip.stripFraction(OneHandStrip.DEFAULT_WIDTH_PERCENT), 1e-6f)

        assertEquals(0.60f, OneHandStrip.keyboardFraction(50), 1e-6f)
        assertEquals(0.40f, OneHandStrip.stripFraction(50), 1e-6f)
        assertEquals(0.90f, OneHandStrip.keyboardFraction(95), 1e-6f)
        assertEquals(0.10f, OneHandStrip.stripFraction(95), 1e-6f)
    }

    @Test
    fun dragDirectionMatchesRightAndLeftHandModes() {
        // 右手模式（侧栏在左、键盘在右）：向右拖（+delta）放大侧栏 → 键盘变窄；向左拖（-delta）→ 键盘变宽
        assertEquals(72, OneHandStrip.widthPercentFromDrag(82, deltaPx = 100f, containerWidthPx = 1000, mode = OneHandStrip.RIGHT))
        assertEquals(87, OneHandStrip.widthPercentFromDrag(82, deltaPx = -50f, containerWidthPx = 1000, mode = OneHandStrip.RIGHT))

        // 左手模式（键盘在左、侧栏在右）：向右拖（+delta）→ 键盘变宽；向左拖（-delta）→ 键盘变窄
        assertEquals(87, OneHandStrip.widthPercentFromDrag(82, deltaPx = 50f, containerWidthPx = 1000, mode = OneHandStrip.LEFT))
        assertEquals(72, OneHandStrip.widthPercentFromDrag(82, deltaPx = -100f, containerWidthPx = 1000, mode = OneHandStrip.LEFT))
    }

    @Test
    fun dragClampsToBoundsAndIgnoresInvalidInputs() {
        assertEquals(OneHandStrip.MIN_WIDTH_PERCENT, OneHandStrip.widthPercentFromDrag(70, deltaPx = 500f, containerWidthPx = 1000, mode = OneHandStrip.RIGHT))
        assertEquals(OneHandStrip.MAX_WIDTH_PERCENT, OneHandStrip.widthPercentFromDrag(85, deltaPx = -500f, containerWidthPx = 1000, mode = OneHandStrip.RIGHT))
        assertEquals(OneHandStrip.MAX_WIDTH_PERCENT, OneHandStrip.widthPercentFromDrag(85, deltaPx = 500f, containerWidthPx = 1000, mode = OneHandStrip.LEFT))
        assertEquals(OneHandStrip.MIN_WIDTH_PERCENT, OneHandStrip.widthPercentFromDrag(70, deltaPx = -500f, containerWidthPx = 1000, mode = OneHandStrip.LEFT))

        // 无效容器宽或关闭态保持原值（且钳制到合法范围）
        assertEquals(82, OneHandStrip.widthPercentFromDrag(82, deltaPx = 200f, containerWidthPx = 0, mode = OneHandStrip.RIGHT))
        assertEquals(82, OneHandStrip.widthPercentFromDrag(82, deltaPx = 200f, containerWidthPx = 1000, mode = OneHandStrip.OFF))
        assertEquals(OneHandStrip.MIN_WIDTH_PERCENT, OneHandStrip.widthPercentFromDrag(40, deltaPx = 0f, containerWidthPx = 0, mode = OneHandStrip.RIGHT))
    }

    @Test
    fun layoutSpecIgnoresUnspecifiedWidthAndAtMostHeightToAvoidThrashing() {
        val d = 3f
        // UNSPECIFIED 探测轮即使带了大 widthSize，也不应判定宽/紧凑，且保持默认紧凑高 40dp
        val probe = OneHandStrip.computeLayoutSpec(
            widthMode = View.MeasureSpec.UNSPECIFIED,
            widthSize = 1080,
            heightMode = View.MeasureSpec.UNSPECIFIED,
            heightSize = 0,
            density = d,
        )
        assertEquals(ViewGroup.LayoutParams.MATCH_PARENT, probe.btnW)
        assertEquals(120, probe.btnH)
        assertFalse(probe.compact)

        // AT_MOST 高度轮（剩余屏幕高 ~2100px）不应提前拉到 56dp
        val atMost = OneHandStrip.computeLayoutSpec(
            widthMode = View.MeasureSpec.EXACTLY,
            widthSize = 120, // 40dp < 46dp → compact
            heightMode = View.MeasureSpec.AT_MOST,
            heightSize = 2100,
            density = d,
        )
        assertEquals(120, atMost.btnW)
        assertEquals(120, atMost.btnH)
        assertTrue(atMost.compact)

        // EXACTLY 轮：竖屏正常高度（240dp = 720px）→ 按钮高封顶 56dp（168px）；宽侧栏（120dp = 360px）→ 宽封顶 76dp（228px）
        val tallWide = OneHandStrip.computeLayoutSpec(
            widthMode = View.MeasureSpec.EXACTLY,
            widthSize = 360,
            heightMode = View.MeasureSpec.EXACTLY,
            heightSize = 720,
            density = d,
        )
        assertEquals(228, tallWide.btnW)
        assertEquals(168, tallWide.btnH)
        assertFalse(tallWide.compact)

        // EXACTLY 轮：极矮横屏（120dp = 360px）→ 按钮高下限 34dp（102px）
        val shortLand = OneHandStrip.computeLayoutSpec(
            widthMode = View.MeasureSpec.EXACTLY,
            widthSize = 180, // 60dp
            heightMode = View.MeasureSpec.EXACTLY,
            heightSize = 360,
            density = d,
        )
        assertEquals(180, shortLand.btnW)
        assertEquals(102, shortLand.btnH)
        assertFalse(shortLand.compact)
    }

    @Test
    fun dragTrackerHandlesTapCommitCancelAndMultiTouch() {
        val tracker = OneHandStrip.DragTracker(touchSlop = 20f)

        // 1. 轻点（未超 touchSlop）→ Tapped
        tracker.onDown(pointerId = 1, screenX = 100f, currentPercent = 82)
        assertEquals(OneHandStrip.DragOutcome.None, tracker.onMove(110f, 1000, OneHandStrip.RIGHT))
        assertEquals(OneHandStrip.DragOutcome.Tapped, tracker.onUp())
        assertFalse(tracker.isActive)

        // 2. 拖动并抬手 → Started → Moved → Committed
        tracker.onDown(pointerId = 2, screenX = 100f, currentPercent = 82)
        assertEquals(OneHandStrip.DragOutcome.Started(77), tracker.onMove(150f, 1000, OneHandStrip.RIGHT))
        assertEquals(OneHandStrip.DragOutcome.Moved(72), tracker.onMove(200f, 1000, OneHandStrip.RIGHT))
        // 同百分比不再重复发射
        assertEquals(OneHandStrip.DragOutcome.None, tracker.onMove(202f, 1000, OneHandStrip.RIGHT))
        assertEquals(OneHandStrip.DragOutcome.Committed(72), tracker.onUp())

        // 3. 拖动中途取消（如系统打断）→ 回滚到起始值 82，不提交
        tracker.onDown(pointerId = 3, screenX = 100f, currentPercent = 82)
        assertEquals(OneHandStrip.DragOutcome.Started(70), tracker.onMove(220f, 1000, OneHandStrip.RIGHT))
        assertEquals(OneHandStrip.DragOutcome.Cancelled(82), tracker.onCancel())
        assertFalse(tracker.isActive)

        // 4. 多指：忽略非主手指抬起；主手指提前抬起时立即提交，后续移动忽略
        tracker.onDown(pointerId = 4, screenX = 100f, currentPercent = 80)
        assertEquals(OneHandStrip.DragOutcome.Started(85), tracker.onMove(150f, 1000, OneHandStrip.LEFT))
        assertEquals(OneHandStrip.DragOutcome.None, tracker.onPointerUp(pointerId = 99))
        assertTrue(tracker.isActive)
        assertEquals(OneHandStrip.DragOutcome.Committed(85), tracker.onPointerUp(pointerId = 4))
        assertFalse(tracker.isActive)
        assertEquals(OneHandStrip.DragOutcome.None, tracker.onMove(300f, 1000, OneHandStrip.LEFT))
    }

    @Test
    fun verticalConfiguredGatesRequireOneHandPortraitSettingAndSoftKeyboard() {
        assertEquals("ui.android.one_hand_vertical_candidates", OneHandStrip.KEY_VERTICAL_CANDIDATES)
        assertTrue(OneHandStrip.isVerticalConfigured(OneHandStrip.RIGHT, true, landscape = false, hardKeyboardOnly = false))
        assertTrue(OneHandStrip.isVerticalConfigured(OneHandStrip.LEFT, true, landscape = false, hardKeyboardOnly = false))
        assertFalse(OneHandStrip.isVerticalConfigured(OneHandStrip.OFF, true, landscape = false, hardKeyboardOnly = false))
        assertFalse(OneHandStrip.isVerticalConfigured(OneHandStrip.RIGHT, false, landscape = false, hardKeyboardOnly = false))
        assertFalse(OneHandStrip.isVerticalConfigured(OneHandStrip.RIGHT, true, landscape = true, hardKeyboardOnly = false))
        assertFalse(OneHandStrip.isVerticalConfigured(OneHandStrip.RIGHT, true, landscape = false, hardKeyboardOnly = true))
    }

    /** P0 回归：60% 单手 + 侧边留空 / 大字体导致弹窗宽于锚点时，水平坐标钉在 minX 不抛空区间异常 */
    @Test
    fun clampHorizontalPopupXHandlesPopupWiderThanNarrowAnchor() {
        assertEquals(300, clampHorizontalPopupX(desiredX = 320, minX = 300, anchorWidth = 170, popupWidth = 220))
        assertEquals(300, clampHorizontalPopupX(desiredX = 250, minX = 300, anchorWidth = 170, popupWidth = 220))
        // 正常宽度下钳制到 [minX, minX + anchorWidth - popupWidth]
        assertEquals(350, clampHorizontalPopupX(desiredX = 400, minX = 200, anchorWidth = 300, popupWidth = 150))
        assertEquals(200, clampHorizontalPopupX(desiredX = 100, minX = 200, anchorWidth = 300, popupWidth = 150))
    }
}
