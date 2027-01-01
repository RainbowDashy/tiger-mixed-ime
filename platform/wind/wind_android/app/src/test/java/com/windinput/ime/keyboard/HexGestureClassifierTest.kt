package com.windinput.ime.keyboard

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin

class HexGestureClassifierTest {

    private fun classifier(density: Float = 1f) =
        HexGestureClassifier(HexGestureClassifier.Config(density = density))

    private fun feedCircle(
        c: HexGestureClassifier,
        cx: Float,
        cy: Float,
        radius: Float,
        startDeg: Float,
        sweepDeg: Float,
        steps: Int = 36,
        t0: Long = 0L,
        dtMs: Long = 10L,
        driftXPerStep: Float = 0f,
    ): List<HexGestureClassifier.Event> {
        val all = mutableListOf<HexGestureClassifier.Event>()
        for (i in 1..steps) {
            val deg = startDeg + sweepDeg * (i.toFloat() / steps)
            val rad = deg * PI / 180.0
            val x = cx + driftXPerStep * i + radius * cos(rad).toFloat()
            val y = cy + radius * sin(rad).toFloat()
            all += c.onMove(x, y, t0 + i * dtMs, leftStartKey = true)
        }
        return all
    }

    private fun feedLine(
        c: HexGestureClassifier,
        x0: Float,
        y0: Float,
        x1: Float,
        y1: Float,
        steps: Int,
        t0: Long = 0L,
        t1: Long = 100L,
        leftAfterPx: Float = 20f,
    ): List<HexGestureClassifier.Event> {
        val all = mutableListOf<HexGestureClassifier.Event>()
        for (i in 1..steps) {
            val f = i.toFloat() / steps
            val x = x0 + (x1 - x0) * f
            val y = y0 + (y1 - y0) * f
            val t = t0 + ((t1 - t0) * f).toLong()
            all += c.onMove(x, y, t, leftStartKey = hypot(x - x0, y - y0) > leftAfterPx)
        }
        return all
    }

    // ── 基础点按与滑出取消 ──

    @Test
    fun tapAndDriftCancel() {
        val c = classifier()
        c.onDown(100f, 100f, 0L, isTopRow = false, hasSwipeUp = true, glideEligible = false, isSpaceKey = false, lrGesture = HexLrGesture.OFF)
        assertTrue(c.onMove(103f, 102f, 20L, leftStartKey = false).isEmpty())
        assertEquals(listOf(HexGestureClassifier.Event.TapCommit), c.onUp(103f, 102f, 40L, leftStartKey = false))

        c.onDown(100f, 100f, 0L, isTopRow = false, hasSwipeUp = false, glideEligible = false, isSpaceKey = false, lrGesture = HexLrGesture.OFF)
        val drift = c.onMove(100f, 130f, 30L, leftStartKey = true)
        assertTrue(drift.contains(HexGestureClassifier.Event.CancelTap))
        val up = c.onUp(100f, 130f, 60L, leftStartKey = true)
        assertTrue(up.contains(HexGestureClassifier.Event.CancelTap))
        assertFalse(up.contains(HexGestureClassifier.Event.TapCommit))
    }

    // ── 任意位置画圈棘轮旋钮（顺时针 / 逆时针 / 反转 / 圆心漂移） ──

    @Test
    fun normalRatchetClockWiseCounterClockWiseAndSmoothReversal() {
        val c = classifier()
        val r = 24f
        val cx = 100f
        val cy = 100f
        // 从 12 点钟位置（-90°）开始顺时针画圈
        c.onDown(cx, cy - r, 0L, isTopRow = false, hasSwipeUp = false, glideEligible = false, isSpaceKey = false, lrGesture = HexLrGesture.CURSOR)
        val cwEvents = feedCircle(c, cx, cy, r, startDeg = -90f, sweepDeg = 270f, steps = 36)
        assertEquals(HexGestureClassifier.Mode.RATCHET, c.mode)
        assertEquals(HexGestureClassifier.Event.RatchetStart(1), cwEvents.first { it is HexGestureClassifier.Event.RatchetStart })
        val cwSteps = cwEvents.filterIsInstance<HexGestureClassifier.Event.RatchetStep>()
        assertTrue("expected CW ratchet steps, got $cwSteps", cwSteps.size >= 2 && cwSteps.all { it.delta == 1 })

        // 平滑逆时针反转 200°（从 180° 退回 -20°）
        val revEvents = feedCircle(c, cx, cy, r, startDeg = 180f, sweepDeg = -200f, steps = 30, t0 = 400L)
        val revSteps = revEvents.filterIsInstance<HexGestureClassifier.Event.RatchetStep>()
        assertTrue("expected CCW reversal steps, got $revSteps", revSteps.size >= 2 && revSteps.all { it.delta == -1 })
        assertTrue(c.onUp(cx + r, cy, 800L, leftStartKey = true).isEmpty())

        // 逆时针起手（起点 12 点钟向左侧画圈，伴随圆心右移漂移）
        c.onDown(cx, cy - r, 0L, isTopRow = false, hasSwipeUp = false, glideEligible = false, isSpaceKey = false, lrGesture = HexLrGesture.OFF)
        val ccwEvents = feedCircle(c, cx, cy, r, startDeg = -90f, sweepDeg = -280f, steps = 40, driftXPerStep = 0.6f)
        assertEquals(HexGestureClassifier.Mode.RATCHET, c.mode)
        assertEquals(HexGestureClassifier.Event.RatchetStart(-1), ccwEvents.first { it is HexGestureClassifier.Event.RatchetStart })
        val ccwSteps = ccwEvents.filterIsInstance<HexGestureClassifier.Event.RatchetStep>()
        assertTrue("expected CCW ratchet steps with drifting center, got $ccwSteps", ccwSteps.size >= 2 && ccwSteps.all { it.delta == -1 })
    }

    // ── 英文滑行态画圈接管 & 常见滑行词不误触发 ──

    @Test
    fun glideModeRatchetTakesOverAndCancelsGlide() {
        val c = classifier()
        val r = 28f
        val cx = 120f
        val cy = 120f
        c.onDown(cx, cy - r, 0L, isTopRow = false, hasSwipeUp = true, glideEligible = true, isSpaceKey = false, lrGesture = HexLrGesture.CURSOR)
        val events = feedCircle(c, cx, cy, r, startDeg = -90f, sweepDeg = 270f, steps = 40)
        assertEquals(HexGestureClassifier.Mode.RATCHET, c.mode)
        assertTrue("should emit GlideCancel before RatchetStart", events.contains(HexGestureClassifier.Event.GlideCancel))
        assertTrue(events.contains(HexGestureClassifier.Event.RatchetStart(1)))
        assertTrue(events.indexOf(HexGestureClassifier.Event.GlideCancel) < events.indexOf(HexGestureClassifier.Event.RatchetStart(1)))
    }

    @Test
    fun commonEnglishGlideWordsDoNotTriggerRatchet() {
        val grid = HexGeometry.layout(KeyboardLayouts.hex, 360f, 1f, 3.4f, 3f, 3.2f)
        val byChar = grid.cells.mapNotNull { cell ->
            val ch = (cell.key.action as? KeyAction.Text)?.char ?: return@mapNotNull null
            if (ch in 'a'..'z') ch to cell else null
        }.toMap()

        for (word in listOf("you", "around", "cool", "world", "hello")) {
            val c = classifier()
            val pts = word.map { byChar.getValue(it) }
            c.onDown(pts.first().cx, pts.first().cy, 0L, isTopRow = pts.first().row == 0, hasSwipeUp = true, glideEligible = true, isSpaceKey = false, lrGesture = HexLrGesture.CURSOR)
            var t = 0L
            var sawRatchet = false
            for (i in 0 until pts.lastIndex) {
                val a = pts[i]
                val b = pts[i + 1]
                val evs = feedLine(c, a.cx, a.cy, b.cx, b.cy, steps = 8, t0 = t, t1 = t + 80L)
                t += 80L
                if (evs.any { it is HexGestureClassifier.Event.RatchetStart }) sawRatchet = true
            }
            assertFalse("word '$word' must not trigger ratchet (mode=${c.mode})", sawRatchet)
            val up = c.onUp(pts.last().cx, pts.last().cy, t + 10L, leftStartKey = true)
            assertEquals("word '$word' should commit glide", listOf(HexGestureClassifier.Event.GlideCommit), up)
        }
    }

    // ── 英文滑行共存：复活顶排数字 & 其余 21 键短直划符号 ──

    @Test
    fun glideModeTopRowLongNorthSwipeAlwaysCommitsDigit() {
        val c = classifier()
        c.onDown(100f, 120f, 0L, isTopRow = true, hasSwipeUp = true, glideEligible = true, isSpaceKey = false, lrGesture = HexLrGesture.CURSOR)
        val moves = feedLine(c, 100f, 120f, 104f, 10f, steps = 12, t0 = 0L, t1 = 320L)
        assertTrue(moves.any { it is HexGestureClassifier.Event.SwipeUpPreview && it.armed })
        assertFalse(moves.contains(HexGestureClassifier.Event.GlideStart))
        assertEquals(listOf(HexGestureClassifier.Event.SwipeUpCommit), c.onUp(104f, 10f, 330L, leftStartKey = true))
    }

    @Test
    fun glideModeNonTopRowShortNorthCommitsSymbolWhileLongSlowOrDiagonalHandsOffToGlide() {
        // 1. 合法短直划：45dp, 140ms, 直北 -> SwipeUpCommit
        val ok = classifier()
        ok.onDown(100f, 150f, 0L, isTopRow = false, hasSwipeUp = true, glideEligible = true, isSpaceKey = false, lrGesture = HexLrGesture.CURSOR)
        val okMoves = feedLine(ok, 100f, 150f, 102f, 105f, steps = 8, t0 = 0L, t1 = 140L)
        assertFalse(okMoves.contains(HexGestureClassifier.Event.GlideStart))
        assertEquals(listOf(HexGestureClassifier.Event.SwipeUpCommit), ok.onUp(102f, 105f, 150L, leftStartKey = true))

        // 2. 非顶排超过 70dp -> 取消预览并无缝移交 GLIDE，保留从 ACTION_DOWN 起的全部点列
        val tooLong = classifier()
        tooLong.onDown(100f, 200f, 0L, isTopRow = false, hasSwipeUp = true, glideEligible = true, isSpaceKey = false, lrGesture = HexLrGesture.CURSOR)
        val longMoves = feedLine(tooLong, 100f, 200f, 100f, 115f, steps = 10, t0 = 0L, t1 = 120L)
        assertTrue(longMoves.contains(HexGestureClassifier.Event.SwipeUpCancel))
        assertTrue(longMoves.contains(HexGestureClassifier.Event.GlideStart))
        val bx = FloatArray(128)
        val by = FloatArray(128)
        val bt = LongArray(128)
        val copied = tooLong.copyBufferedPoints(bx, by, bt)
        assertTrue("must preserve initial ACTION_DOWN point and trajectory", copied >= 2)
        assertEquals(100f, bx[0], 1e-4f)
        assertEquals(200f, by[0], 1e-4f)
        assertEquals(0L, bt[0])
        assertEquals(listOf(HexGestureClassifier.Event.GlideCommit), tooLong.onUp(100f, 115f, 130L, leftStartKey = true))

        // 3. 耗时 >= 220ms -> 移交 GLIDE
        val tooSlow = classifier()
        tooSlow.onDown(100f, 150f, 0L, isTopRow = false, hasSwipeUp = true, glideEligible = true, isSpaceKey = false, lrGesture = HexLrGesture.CURSOR)
        val slowMoves = feedLine(tooSlow, 100f, 150f, 100f, 105f, steps = 8, t0 = 0L, t1 = 260L)
        assertTrue(slowMoves.contains(HexGestureClassifier.Event.GlideStart))
        assertEquals(listOf(HexGestureClassifier.Event.GlideCommit), tooSlow.onUp(100f, 105f, 270L, leftStartKey = true))

        // 4. 斜向（>25°）-> 直接移交 GLIDE
        val diag = classifier()
        diag.onDown(100f, 150f, 0L, isTopRow = false, hasSwipeUp = true, glideEligible = true, isSpaceKey = false, lrGesture = HexLrGesture.CURSOR)
        val diagMoves = feedLine(diag, 100f, 150f, 140f, 110f, steps = 6, t0 = 0L, t1 = 90L)
        assertTrue(diagMoves.contains(HexGestureClassifier.Event.GlideStart))
        assertEquals(listOf(HexGestureClassifier.Event.GlideCommit), diag.onUp(140f, 110f, 100L, leftStartKey = true))

        // 5. 先直上后弯折（直度 < 0.92）-> 移交 GLIDE
        val bent = classifier()
        bent.onDown(100f, 150f, 0L, isTopRow = false, hasSwipeUp = true, glideEligible = true, isSpaceKey = false, lrGesture = HexLrGesture.CURSOR)
        val m1 = feedLine(bent, 100f, 150f, 100f, 110f, steps = 5, t0 = 0L, t1 = 70L)
        assertFalse(m1.contains(HexGestureClassifier.Event.GlideStart))
        val m2 = feedLine(bent, 100f, 110f, 125f, 110f, steps = 5, t0 = 70L, t1 = 130L)
        assertTrue(m2.contains(HexGestureClassifier.Event.GlideStart))
        assertEquals(listOf(HexGestureClassifier.Event.GlideCommit), bent.onUp(125f, 110f, 140L, leftStartKey = true))
    }

    // ── 左右直滑三模式：CURSOR / DELETE_RESTORE / OFF ──

    @Test
    fun cursorModeStepsContinuouslyAndReverses() {
        val c = classifier()
        c.onDown(200f, 100f, 0L, isTopRow = false, hasSwipeUp = false, glideEligible = false, isSpaceKey = false, lrGesture = HexLrGesture.CURSOR)
        val ev1 = c.onMove(165f, 102f, 30L, leftStartKey = true)
        assertEquals(listOf(HexGestureClassifier.Event.CursorStep(-1)), ev1)
        val ev2 = c.onMove(117f, 102f, 60L, leftStartKey = true)
        assertEquals(listOf(HexGestureClassifier.Event.CursorStep(-1), HexGestureClassifier.Event.CursorStep(-1)), ev2)
        val ev3 = c.onMove(141f, 102f, 90L, leftStartKey = true)
        assertEquals(listOf(HexGestureClassifier.Event.CursorStep(1)), ev3)
        assertTrue(c.onUp(141f, 102f, 100L, leftStartKey = true).isEmpty())
    }

    @Test
    fun deleteRestoreModeFiresOnlyOnUpAndNeverFiresWhenCurvingIntoRatchet() {
        // 左滑直划 45dp 抬手触发 DeleteLeft，中途绝不提前发射
        val del = classifier()
        del.onDown(200f, 100f, 0L, isTopRow = false, hasSwipeUp = false, glideEligible = false, isSpaceKey = false, lrGesture = HexLrGesture.DELETE_RESTORE)
        val delMoves = feedLine(del, 200f, 100f, 155f, 102f, steps = 8, t0 = 0L, t1 = 100L)
        assertFalse("must never emit DeleteLeft during onMove", delMoves.contains(HexGestureClassifier.Event.DeleteLeft))
        assertEquals(listOf(HexGestureClassifier.Event.DeleteLeft), del.onUp(155f, 102f, 110L, leftStartKey = true))

        // 右滑直划 45dp 抬手触发 RestoreRight
        val res = classifier()
        res.onDown(100f, 100f, 0L, isTopRow = false, hasSwipeUp = false, glideEligible = false, isSpaceKey = false, lrGesture = HexLrGesture.DELETE_RESTORE)
        val resMoves = feedLine(res, 100f, 100f, 145f, 98f, steps = 8, t0 = 0L, t1 = 100L)
        assertFalse(resMoves.contains(HexGestureClassifier.Event.RestoreRight))
        assertEquals(listOf(HexGestureClassifier.Event.RestoreRight), res.onUp(145f, 98f, 110L, leftStartKey = true))

        // 超出 65dp 范围不触发误删
        val tooFar = classifier()
        tooFar.onDown(200f, 100f, 0L, isTopRow = false, hasSwipeUp = false, glideEligible = false, isSpaceKey = false, lrGesture = HexLrGesture.DELETE_RESTORE)
        feedLine(tooFar, 200f, 100f, 120f, 100f, steps = 10, t0 = 0L, t1 = 120L)
        assertFalse(tooFar.onUp(120f, 100f, 130L, leftStartKey = true).contains(HexGestureClassifier.Event.DeleteLeft))

        // 水平起手接弯画圈进入 RATCHET 时绝不发射 DeleteLeft
        val curve = classifier()
        curve.onDown(200f, 100f, 0L, isTopRow = false, hasSwipeUp = false, glideEligible = false, isSpaceKey = false, lrGesture = HexLrGesture.DELETE_RESTORE)
        val straight = feedLine(curve, 200f, 100f, 170f, 100f, steps = 4, t0 = 0L, t1 = 40L)
        assertFalse(straight.contains(HexGestureClassifier.Event.DeleteLeft))
        val arc = feedCircle(curve, cx = 170f, cy = 124f, radius = 24f, startDeg = -90f, sweepDeg = -180f, steps = 20, t0 = 40L)
        assertEquals(HexGestureClassifier.Mode.RATCHET, curve.mode)
        assertTrue(arc.any { it is HexGestureClassifier.Event.RatchetStart })
        assertFalse(arc.contains(HexGestureClassifier.Event.DeleteLeft))
        val curveUp = curve.onUp(170f, 148f, 300L, leftStartKey = true)
        assertFalse(curveUp.contains(HexGestureClassifier.Event.DeleteLeft))
    }

    @Test
    fun offModeDisablesHorizontalSwipeWhileKeepingRatchetAndSwipeUp() {
        val c = classifier()
        c.onDown(200f, 100f, 0L, isTopRow = false, hasSwipeUp = true, glideEligible = false, isSpaceKey = false, lrGesture = HexLrGesture.OFF)
        val lrMoves = feedLine(c, 200f, 100f, 140f, 100f, steps = 8, t0 = 0L, t1 = 100L)
        assertTrue(lrMoves.none { it is HexGestureClassifier.Event.CursorStep || it is HexGestureClassifier.Event.DeleteLeft })
        val lrUp = c.onUp(140f, 100f, 110L, leftStartKey = true)
        assertTrue(lrUp.none { it is HexGestureClassifier.Event.DeleteLeft || it is HexGestureClassifier.Event.RestoreRight })

        // 画圈仍然有效
        c.onDown(100f, 76f, 0L, isTopRow = false, hasSwipeUp = false, glideEligible = false, isSpaceKey = false, lrGesture = HexLrGesture.OFF)
        val circle = feedCircle(c, 100f, 100f, 24f, startDeg = -90f, sweepDeg = 180f, steps = 24)
        assertTrue(circle.any { it is HexGestureClassifier.Event.RatchetStart })

        // 上滑仍然有效
        c.onDown(100f, 150f, 0L, isTopRow = false, hasSwipeUp = true, glideEligible = false, isSpaceKey = false, lrGesture = HexLrGesture.OFF)
        feedLine(c, 100f, 150f, 100f, 100f, steps = 8, t0 = 0L, t1 = 100L)
        assertEquals(listOf(HexGestureClassifier.Event.SwipeUpCommit), c.onUp(100f, 100f, 110L, leftStartKey = true))
    }

    @Test
    fun configParsingDefaultsToCursor() {
        assertEquals(HexLrGesture.CURSOR, HexLrGesture.fromConfig(null))
        assertEquals(HexLrGesture.CURSOR, HexLrGesture.fromConfig("unknown"))
        assertEquals(HexLrGesture.CURSOR, HexLrGesture.fromConfig("cursor"))
        assertEquals(HexLrGesture.DELETE_RESTORE, HexLrGesture.fromConfig("delete_restore"))
        assertEquals(HexLrGesture.OFF, HexLrGesture.fromConfig("off"))
    }

    // ── P0-2：CURSOR 模式下正常半径（40/60dp）从 12 点与 6 点起手画圈抢占进入 RATCHET ──

    @Test
    fun cursorModeLargeCirclesFrom12And6PreemptIntoRatchetAndBackForthStaysCursor() {
        for (radius in listOf(40f, 60f)) {
            for (startDeg in listOf(-90f, 90f)) {
                val c = classifier()
                val cx = 200f
                val cy = 200f
                val sx = cx + radius * cos(startDeg * PI / 180.0).toFloat()
                val sy = cy + radius * sin(startDeg * PI / 180.0).toFloat()
                c.onDown(sx, sy, 0L, isTopRow = false, hasSwipeUp = false, glideEligible = false, isSpaceKey = false, lrGesture = HexLrGesture.CURSOR)
                val evs = feedCircle(c, cx, cy, radius, startDeg = startDeg, sweepDeg = 300f, steps = 48)
                assertEquals("r=$radius start=$startDeg must preempt into RATCHET", HexGestureClassifier.Mode.RATCHET, c.mode)
                assertTrue("r=$radius start=$startDeg must emit RatchetStart(1)", evs.contains(HexGestureClassifier.Event.RatchetStart(1)))
                val steps = evs.filterIsInstance<HexGestureClassifier.Event.RatchetStep>()
                assertTrue("r=$radius start=$startDeg expected >=2 CW steps, got $steps", steps.size >= 2 && steps.all { it.delta == 1 })
            }
        }

        // 直线来回横滑：180° 折返被滤掉，稳定留在 CURSOR 不误触发 RATCHET
        val c = classifier()
        c.onDown(200f, 100f, 0L, isTopRow = false, hasSwipeUp = false, glideEligible = false, isSpaceKey = false, lrGesture = HexLrGesture.CURSOR)
        val e1 = feedLine(c, 200f, 100f, 280f, 100f, steps = 10, t0 = 0L, t1 = 100L)
        val e2 = feedLine(c, 280f, 100f, 120f, 100f, steps = 20, t0 = 100L, t1 = 300L)
        val e3 = feedLine(c, 120f, 100f, 260f, 100f, steps = 16, t0 = 300L, t1 = 460L)
        val all = e1 + e2 + e3
        assertEquals(HexGestureClassifier.Mode.CURSOR, c.mode)
        assertTrue(all.none { it is HexGestureClassifier.Event.RatchetStart })
        assertTrue(all.any { it is HexGestureClassifier.Event.CursorStep })
    }

    // ── P0-3：Space 与非 Space 横滑彻底解耦 + Space 小圆（22dp）进 RATCHET ──

    @Test
    fun spaceKeyDecoupledFromHexLrGestureAndSmallCircleEntersRatchet() {
        // Space + r=22dp 画圈在 CURSOR 模式下抢占进入 RATCHET
        val circle = classifier()
        circle.onDown(100f, 78f, 0L, isTopRow = false, hasSwipeUp = false, glideEligible = false, isSpaceKey = true, lrGesture = HexLrGesture.CURSOR, spaceCursorEnabled = true)
        val circleEvs = feedCircle(circle, 100f, 100f, 22f, startDeg = -90f, sweepDeg = 280f, steps = 36)
        assertEquals(HexGestureClassifier.Mode.RATCHET, circle.mode)
        assertTrue(circleEvs.contains(HexGestureClassifier.Event.RatchetStart(1)))

        // Space 在 OFF 与 DELETE_RESTORE 模式下仍只受 spaceCursorEnabled 控制，绝不发 DeleteLeft/RestoreRight
        for (lr in listOf(HexLrGesture.OFF, HexLrGesture.DELETE_RESTORE)) {
            val cOn = classifier()
            cOn.onDown(200f, 100f, 0L, isTopRow = false, hasSwipeUp = false, glideEligible = false, isSpaceKey = true, lrGesture = lr, spaceCursorEnabled = true)
            val mOn = feedLine(cOn, 200f, 100f, 155f, 100f, steps = 8, t0 = 0L, t1 = 100L)
            assertEquals("Space with spaceCursorEnabled=true & lr=$lr must enter CURSOR", HexGestureClassifier.Mode.CURSOR, cOn.mode)
            assertTrue(mOn.any { it is HexGestureClassifier.Event.CursorStep })
            assertTrue(cOn.onUp(155f, 100f, 110L, leftStartKey = true).none { it == HexGestureClassifier.Event.DeleteLeft || it == HexGestureClassifier.Event.RestoreRight })

            val cOff = classifier()
            cOff.onDown(200f, 100f, 0L, isTopRow = false, hasSwipeUp = false, glideEligible = false, isSpaceKey = true, lrGesture = lr, spaceCursorEnabled = false)
            val mOff = feedLine(cOff, 200f, 100f, 155f, 100f, steps = 8, t0 = 0L, t1 = 100L)
            assertEquals("Space with spaceCursorEnabled=false & lr=$lr must not enter CURSOR", HexGestureClassifier.Mode.UNDECIDED, cOff.mode)
            assertTrue(mOff.none { it is HexGestureClassifier.Event.CursorStep })
            val uOff = cOff.onUp(155f, 100f, 110L, leftStartKey = true)
            assertTrue("Space must never emit DeleteLeft/RestoreRight under lr=$lr", uOff.none { it == HexGestureClassifier.Event.DeleteLeft || it == HexGestureClassifier.Event.RestoreRight })
        }

        // 非 Space 键在 spaceCursorEnabled=false && lrGesture=CURSOR 时仍正常横滑移光标
        val nonSpace = classifier()
        nonSpace.onDown(200f, 100f, 0L, isTopRow = false, hasSwipeUp = false, glideEligible = false, isSpaceKey = false, lrGesture = HexLrGesture.CURSOR, spaceCursorEnabled = false)
        val nsMoves = feedLine(nonSpace, 200f, 100f, 150f, 100f, steps = 8, t0 = 0L, t1 = 100L)
        assertEquals(HexGestureClassifier.Mode.CURSOR, nonSpace.mode)
        assertTrue(nsMoves.any { it is HexGestureClassifier.Event.CursorStep })
    }

    // ── P0-4：英文滑行态预览反悔取消不误触 GlideStart/GlideCommit + 交接去重与 140° 抢占 ──

    @Test
    fun glidePreviewPullbackAndInKeyTimeoutDoNotTriggerGlide() {
        // 1. 轻上滑 20dp 亮预览后向下回拉（仍在起始键内）
        val pull = classifier()
        pull.onDown(100f, 150f, 0L, isTopRow = false, hasSwipeUp = true, glideEligible = true, isSpaceKey = false, lrGesture = HexLrGesture.CURSOR)
        val p1 = pull.onMove(100f, 130f, 40L, leftStartKey = false)
        assertTrue("expected SwipeUpPreview", p1.any { it is HexGestureClassifier.Event.SwipeUpPreview })
        val p2 = pull.onMove(100f, 134f, 70L, leftStartKey = false)
        val p3 = pull.onMove(100f, 148f, 110L, leftStartKey = false)
        val pUp = pull.onUp(100f, 148f, 130L, leftStartKey = false)
        val pullAll = p1 + p2 + p3 + pUp
        assertTrue(pullAll.contains(HexGestureClassifier.Event.SwipeUpCancel))
        assertFalse("pullback must not emit GlideStart", pullAll.contains(HexGestureClassifier.Event.GlideStart))
        assertFalse("pullback must not emit GlideCommit", pullAll.contains(HexGestureClassifier.Event.GlideCommit))

        // 2. 轻上滑 20dp 亮预览后在键内停顿超时（>=220ms）
        val hold = classifier()
        hold.onDown(100f, 150f, 0L, isTopRow = false, hasSwipeUp = true, glideEligible = true, isSpaceKey = false, lrGesture = HexLrGesture.CURSOR)
        val h1 = hold.onMove(100f, 130f, 40L, leftStartKey = false)
        assertTrue(h1.any { it is HexGestureClassifier.Event.SwipeUpPreview })
        val h2 = hold.onMove(100f, 130f, 250L, leftStartKey = false)
        val hUp = hold.onUp(100f, 130f, 270L, leftStartKey = false)
        val holdAll = h1 + h2 + hUp
        assertTrue(holdAll.contains(HexGestureClassifier.Event.SwipeUpCancel))
        assertFalse("in-key timeout must not emit GlideStart", holdAll.contains(HexGestureClassifier.Event.GlideStart))
        assertFalse("in-key timeout must not emit GlideCommit", holdAll.contains(HexGestureClassifier.Event.GlideCommit))
    }

    @Test
    fun glideHandoffHasNoDuplicatePointsAndStillSupports140DegRatchetPreemption() {
        val c = classifier()
        val r = 28f
        val cx = 140f
        val cy = 140f
        c.onDown(cx, cy - r, 0L, isTopRow = false, hasSwipeUp = true, glideEligible = true, isSpaceKey = false, lrGesture = HexLrGesture.CURSOR)
        var enteredGlide = false
        var enteredRatchet = false
        var sawGlideCancel = false
        val bx = FloatArray(128)
        val by = FloatArray(128)
        val bt = LongArray(128)
        var copiedAtGlideStart = 0
        for (i in 1..48) {
            val deg = -90f + 300f * (i.toFloat() / 48f)
            val rad = deg * PI / 180.0
            val x = cx + r * cos(rad).toFloat()
            val y = cy + r * sin(rad).toFloat()
            val evs = c.onMove(x, y, i * 10L, leftStartKey = true)
            if (evs.contains(HexGestureClassifier.Event.GlideStart)) {
                enteredGlide = true
                copiedAtGlideStart = c.copyBufferedPoints(bx, by, bt)
                assertTrue(copiedAtGlideStart >= 2)
                for (j in 1 until copiedAtGlideStart) {
                    val dup = bx[j] == bx[j - 1] && by[j] == by[j - 1] && bt[j] == bt[j - 1]
                    assertFalse("duplicate point at index $j: (${bx[j]}, ${by[j]}, ${bt[j]})", dup)
                }
            }
            if (evs.contains(HexGestureClassifier.Event.GlideCancel)) sawGlideCancel = true
            if (evs.any { it is HexGestureClassifier.Event.RatchetStart }) enteredRatchet = true
        }
        assertTrue("must enter GLIDE before 140deg ratchet preemption", enteredGlide)
        assertTrue("must emit GlideCancel on 140deg ratchet preemption", sawGlideCancel)
        assertTrue("must enter RATCHET after 140deg circle", enteredRatchet)
        assertEquals(HexGestureClassifier.Mode.RATCHET, c.mode)
        assertEquals("buffer must not keep growing after entering GLIDE", copiedAtGlideStart, c.bufferedCount)
    }
}
