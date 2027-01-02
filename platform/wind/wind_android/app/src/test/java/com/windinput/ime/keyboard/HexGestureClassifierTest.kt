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

    // ── 英文滑行态锁定不误触棘轮 & 常见折返/兜圈词回归 ──

    @Test
    fun glideModeClosedLoopStaysInGlideAndNeverTriggersRatchet() {
        val c = classifier()
        val r = 28f
        val cx = 120f
        val cy = 120f
        c.onDown(cx, cy - r, 0L, isTopRow = false, hasSwipeUp = true, glideEligible = true, isSpaceKey = false, lrGesture = HexLrGesture.CURSOR)
        val events = feedCircle(c, cx, cy, r, startDeg = -90f, sweepDeg = 420f, steps = 60)
        assertEquals(HexGestureClassifier.Mode.GLIDE, c.mode)
        assertTrue(
            "glide mode must never emit ratchet/cursor events on closed loop, got $events",
            events.none {
                it is HexGestureClassifier.Event.RatchetStart ||
                    it is HexGestureClassifier.Event.RatchetStep ||
                    it is HexGestureClassifier.Event.CursorStep
            },
        )
        assertTrue(events.contains(HexGestureClassifier.Event.GlideStart))
        assertTrue(events.contains(HexGestureClassifier.Event.GlideMove))
        assertEquals(listOf(HexGestureClassifier.Event.GlideCommit), c.onUp(cx, cy - r, 620L, leftStartKey = true))
    }

    @Test
    fun hexGlideWordYouAndWhyStayInGlideWithoutCursorMovement() {
        val grid = HexGeometry.layout(KeyboardLayouts.hex, 360f, 1f, 3.4f, 3f, 3.2f)
        val byChar = grid.cells.mapNotNull { cell ->
            val ch = (cell.key.action as? KeyAction.Text)?.char ?: return@mapNotNull null
            if (ch in 'a'..'z') ch to cell else null
        }.toMap()

        for (word in listOf("you", "why")) {
            val c = classifier()
            val pts = word.map { byChar.getValue(it) }
            c.onDown(
                pts.first().cx,
                pts.first().cy,
                0L,
                isTopRow = pts.first().row == 0,
                hasSwipeUp = true,
                glideEligible = true,
                isSpaceKey = false,
                lrGesture = HexLrGesture.CURSOR,
            )
            var t = 0L
            var enteredGlide = false
            val allEvents = mutableListOf<HexGestureClassifier.Event>()
            for (i in 0 until pts.lastIndex) {
                val a = pts[i]
                val b = pts[i + 1]
                val evs = feedLine(c, a.cx, a.cy, b.cx, b.cy, steps = 8, t0 = t, t1 = t + 80L)
                t += 80L
                allEvents += evs
                if (evs.contains(HexGestureClassifier.Event.GlideStart)) enteredGlide = true
                if (enteredGlide) {
                    assertEquals("word '$word' must stay in Mode.GLIDE", HexGestureClassifier.Mode.GLIDE, c.mode)
                }
            }
            assertTrue("word '$word' must enter GLIDE", enteredGlide)
            assertEquals("word '$word' must end move in Mode.GLIDE", HexGestureClassifier.Mode.GLIDE, c.mode)
            assertTrue(
                "word '$word' must never emit RatchetStart/RatchetStep/CursorStep, got $allEvents",
                allEvents.none {
                    it is HexGestureClassifier.Event.RatchetStart ||
                        it is HexGestureClassifier.Event.RatchetStep ||
                        it is HexGestureClassifier.Event.CursorStep
                },
            )
            assertEquals(
                "word '$word' should commit glide",
                listOf(HexGestureClassifier.Event.GlideCommit),
                c.onUp(pts.last().cx, pts.last().cy, t + 10L, leftStartKey = true),
            )
        }
    }

    @Test
    fun commonEnglishGlideWordsDoNotTriggerRatchet() {
        val grid = HexGeometry.layout(KeyboardLayouts.hex, 360f, 1f, 3.4f, 3f, 3.2f)
        val byChar = grid.cells.mapNotNull { cell ->
            val ch = (cell.key.action as? KeyAction.Text)?.char ?: return@mapNotNull null
            if (ch in 'a'..'z') ch to cell else null
        }.toMap()

        for (word in listOf("you", "why", "for", "and", "the", "try", "true", "year", "were", "that", "around", "people", "cool", "world", "hello", "good", "look", "moon", "loop", "google")) {
            val c = classifier()
            val pts = word.map { byChar.getValue(it) }
            c.onDown(pts.first().cx, pts.first().cy, 0L, isTopRow = pts.first().row == 0, hasSwipeUp = true, glideEligible = true, isSpaceKey = false, lrGesture = HexLrGesture.CURSOR)
            var t = 0L
            var sawBadEvent = false
            for (i in 0 until pts.lastIndex) {
                val a = pts[i]
                val b = pts[i + 1]
                val evs = feedLine(c, a.cx, a.cy, b.cx, b.cy, steps = 8, t0 = t, t1 = t + 80L)
                t += 80L
                if (evs.any {
                        it is HexGestureClassifier.Event.RatchetStart ||
                            it is HexGestureClassifier.Event.RatchetStep ||
                            it is HexGestureClassifier.Event.CursorStep
                    }
                ) {
                    sawBadEvent = true
                }
            }
            assertFalse("word '$word' must not trigger ratchet/cursor (mode=${c.mode})", sawBadEvent)
            val up = c.onUp(pts.last().cx, pts.last().cy, t + 10L, leftStartKey = true)
            assertEquals("word '$word' should commit glide", listOf(HexGestureClassifier.Event.GlideCommit), up)
        }
    }

    @Test
    fun nonGlideKeysKeepRatchetAndCursorPreemption() {
        // 1. 空格键、2. 非字母键、3. 关闭滑行后的字母键
        val cases = listOf(
            Triple("space", true, false),
            Triple("non-letter", false, true),
            Triple("glide-disabled", false, true),
        )
        for ((label, isSpace, hasSwipeUp) in cases) {
            val c = classifier()
            val cx = 140f
            val cy = 140f
            val r = 28f
            c.onDown(cx, cy - r, 0L, isTopRow = false, hasSwipeUp = hasSwipeUp, glideEligible = false, isSpaceKey = isSpace, lrGesture = HexLrGesture.CURSOR, spaceCursorEnabled = true)
            val evs = feedCircle(c, cx, cy, r, startDeg = -90f, sweepDeg = 270f, steps = 36)
            assertEquals("$label must enter RATCHET", HexGestureClassifier.Mode.RATCHET, c.mode)
            assertTrue("$label must emit RatchetStart(1)", evs.contains(HexGestureClassifier.Event.RatchetStart(1)))
            val steps = evs.filterIsInstance<HexGestureClassifier.Event.RatchetStep>()
            assertTrue("$label expected >=2 CW steps at 60deg, got $steps", steps.size >= 2 && steps.all { it.delta == 1 })

            // CURSOR -> RATCHET 抢占
            val c2 = classifier()
            c2.onDown(100f, 100f, 0L, isTopRow = false, hasSwipeUp = hasSwipeUp, glideEligible = false, isSpaceKey = isSpace, lrGesture = HexLrGesture.CURSOR, spaceCursorEnabled = true)
            val straight = feedLine(c2, 100f, 100f, 145f, 100f, steps = 6, t0 = 0L, t1 = 60L)
            assertEquals("$label straight drag must enter CURSOR", HexGestureClassifier.Mode.CURSOR, c2.mode)
            assertTrue("$label straight drag must emit CursorStep", straight.any { it is HexGestureClassifier.Event.CursorStep })
            val arc = feedCircle(c2, cx = 145f, cy = 136f, radius = 36f, startDeg = -90f, sweepDeg = 260f, steps = 36, t0 = 60L)
            assertEquals("$label curve after cursor must preempt into RATCHET", HexGestureClassifier.Mode.RATCHET, c2.mode)
            assertTrue("$label curve must emit RatchetStart", arc.any { it is HexGestureClassifier.Event.RatchetStart })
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

    // ── P0-4：英文滑行态预览反悔取消不误触 GlideStart/GlideCommit + 交接去重与锁定 GLIDE ──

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
    fun glideHandoffHasNoDuplicatePointsAndFullCircleStaysInGlide() {
        val c = classifier()
        val r = 28f
        val cx = 140f
        val cy = 140f
        c.onDown(cx, cy - r, 0L, isTopRow = false, hasSwipeUp = true, glideEligible = true, isSpaceKey = false, lrGesture = HexLrGesture.CURSOR)
        var enteredGlide = false
        var sawRatchetOrCursor = false
        val bx = FloatArray(128)
        val by = FloatArray(128)
        val bt = LongArray(128)
        var copiedAtGlideStart = 0
        for (i in 1..48) {
            val deg = -90f + 360f * (i.toFloat() / 48f)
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
            if (evs.any {
                    it is HexGestureClassifier.Event.RatchetStart ||
                        it is HexGestureClassifier.Event.RatchetStep ||
                        it is HexGestureClassifier.Event.CursorStep
                }
            ) {
                sawRatchetOrCursor = true
            }
        }
        assertTrue("must enter GLIDE", enteredGlide)
        assertFalse("must never emit ratchet or cursor events during glide circle", sawRatchetOrCursor)
        assertEquals(HexGestureClassifier.Mode.GLIDE, c.mode)
        assertEquals("buffer must not keep growing after entering GLIDE", copiedAtGlideStart, c.bufferedCount)
        assertEquals(listOf(HexGestureClassifier.Event.GlideCommit), c.onUp(cx, cy - r, 500L, leftStartKey = true))
    }

    // ── 任务一：正下滑 ↓ 零 Shift 大写（滑行开启 & 关闭双模式） ──

    @Test
    fun swipeDownCapInGlideModeValidAngleDistanceDurationAndHandoff() {
        // 1. 合法正下滑（40dp, 140ms, 0°）-> Preview(false/true) -> Commit，不触发 GlideStart
        val ok = classifier()
        ok.onDown(100f, 100f, 0L, isTopRow = false, hasSwipeUp = true, glideEligible = true, isSpaceKey = false, lrGesture = HexLrGesture.CURSOR, hasSwipeDownCap = true)
        val m1 = ok.onMove(100f, 118f, 40L, leftStartKey = false)
        assertTrue(m1.contains(HexGestureClassifier.Event.SwipeDownCapPreview(armed = false)))
        assertTrue("isGestureActive must be true during swipe-down preview", ok.isGestureActive)
        val m2 = ok.onMove(100f, 140f, 120L, leftStartKey = true)
        assertTrue(m2.contains(HexGestureClassifier.Event.SwipeDownCapPreview(armed = true)))
        assertFalse(m2.contains(HexGestureClassifier.Event.GlideStart))
        assertEquals(listOf(HexGestureClassifier.Event.SwipeDownCapCommit), ok.onUp(100f, 140f, 140L, leftStartKey = true))

        // 2. 角度 20°（<=22°）仍命中正下滑；25°（>22°）撤回预览并无缝交接 GlideStart 零丢点
        val angOk = classifier()
        angOk.onDown(100f, 100f, 0L, isTopRow = false, hasSwipeUp = true, glideEligible = true, isSpaceKey = false, lrGesture = HexLrGesture.CURSOR, hasSwipeDownCap = true)
        val dx20 = (40f * kotlin.math.tan(20.0 * PI / 180.0)).toFloat()
        feedLine(angOk, 100f, 100f, 100f + dx20, 140f, steps = 6, t0 = 0L, t1 = 120L)
        assertEquals(listOf(HexGestureClassifier.Event.SwipeDownCapCommit), angOk.onUp(100f + dx20, 140f, 130L, leftStartKey = true))

        val angBad = classifier()
        angBad.onDown(100f, 100f, 0L, isTopRow = false, hasSwipeUp = true, glideEligible = true, isSpaceKey = false, lrGesture = HexLrGesture.CURSOR, hasSwipeDownCap = true)
        val dx25 = (40f * kotlin.math.tan(25.0 * PI / 180.0)).toFloat()
        val badMoves = feedLine(angBad, 100f, 100f, 100f + dx25, 140f, steps = 6, t0 = 0L, t1 = 100L)
        assertTrue(badMoves.contains(HexGestureClassifier.Event.GlideStart))
        val bx = FloatArray(64)
        val by = FloatArray(64)
        val bt = LongArray(64)
        assertTrue(angBad.copyBufferedPoints(bx, by, bt) >= 2)
        assertEquals(100f, bx[0], 1e-4f)
        assertEquals(100f, by[0], 1e-4f)
        assertEquals(0L, bt[0])

        // 3. 超距（>65dp）-> 撤回预览并无缝交接 GlideStart
        val tooLong = classifier()
        tooLong.onDown(100f, 100f, 0L, isTopRow = false, hasSwipeUp = true, glideEligible = true, isSpaceKey = false, lrGesture = HexLrGesture.CURSOR, hasSwipeDownCap = true)
        val longMoves = feedLine(tooLong, 100f, 100f, 100f, 180f, steps = 10, t0 = 0L, t1 = 130L)
        assertTrue(longMoves.contains(HexGestureClassifier.Event.SwipeDownCapCancel))
        assertTrue(longMoves.contains(HexGestureClassifier.Event.GlideStart))
        assertEquals(listOf(HexGestureClassifier.Event.GlideCommit), tooLong.onUp(100f, 180f, 140L, leftStartKey = true))

        // 4. 超时（>=220ms）且已出键 -> 撤回预览并交接 GlideStart
        val tooSlow = classifier()
        tooSlow.onDown(100f, 100f, 0L, isTopRow = false, hasSwipeUp = true, glideEligible = true, isSpaceKey = false, lrGesture = HexLrGesture.CURSOR, hasSwipeDownCap = true)
        val slowMoves = feedLine(tooSlow, 100f, 100f, 100f, 140f, steps = 8, t0 = 0L, t1 = 260L)
        assertTrue(slowMoves.contains(HexGestureClassifier.Event.SwipeDownCapCancel))
        assertTrue(slowMoves.contains(HexGestureClassifier.Event.GlideStart))

        // 5. 弯折（直度 < 0.92）-> 撤回预览并交接 GlideStart
        val bent = classifier()
        bent.onDown(100f, 100f, 0L, isTopRow = false, hasSwipeUp = true, glideEligible = true, isSpaceKey = false, lrGesture = HexLrGesture.CURSOR, hasSwipeDownCap = true)
        val b1 = feedLine(bent, 100f, 100f, 100f, 138f, steps = 5, t0 = 0L, t1 = 70L)
        assertFalse(b1.contains(HexGestureClassifier.Event.GlideStart))
        val b2 = feedLine(bent, 100f, 138f, 126f, 138f, steps = 5, t0 = 70L, t1 = 130L)
        assertTrue(b2.contains(HexGestureClassifier.Event.SwipeDownCapCancel))
        assertTrue(b2.contains(HexGestureClassifier.Event.GlideStart))

        // 6. hasSwipeDownCap=false（SlotFocus / 非字母）不触发正下滑
        val off = classifier()
        off.onDown(100f, 100f, 0L, isTopRow = false, hasSwipeUp = true, glideEligible = true, isSpaceKey = false, lrGesture = HexLrGesture.CURSOR, hasSwipeDownCap = false)
        val offMoves = feedLine(off, 100f, 100f, 100f, 145f, steps = 6, t0 = 0L, t1 = 100L)
        assertTrue(offMoves.none { it is HexGestureClassifier.Event.SwipeDownCapPreview })
        assertTrue(offMoves.contains(HexGestureClassifier.Event.GlideStart))
    }

    @Test
    fun swipeDownCapInStandardModeAllowsSlowInspectAndCancelsOnOverDistOrRatchetOrCursor() {
        // 1. 非滑行态允许慢速查看气泡（500ms > 220ms 仍提交 SwipeDownCapCommit），且 leftStartKey 不误判 CancelTap
        val slow = classifier()
        slow.onDown(100f, 100f, 0L, isTopRow = false, hasSwipeUp = true, glideEligible = false, isSpaceKey = false, lrGesture = HexLrGesture.DELETE_RESTORE, hasSwipeDownCap = true)
        val slowMoves = feedLine(slow, 100f, 100f, 100f, 140f, steps = 8, t0 = 0L, t1 = 480L, leftAfterPx = 10f)
        assertFalse(slowMoves.contains(HexGestureClassifier.Event.CancelTap))
        assertTrue(slowMoves.contains(HexGestureClassifier.Event.SwipeDownCapPreview(armed = true)))
        assertEquals(listOf(HexGestureClassifier.Event.SwipeDownCapCommit), slow.onUp(100f, 140f, 520L, leftStartKey = true))

        // 2. 非滑行态超距（>65dp）立即撤回预览，抬手绝不提交大写
        val over = classifier()
        over.onDown(100f, 100f, 0L, isTopRow = false, hasSwipeUp = false, glideEligible = false, isSpaceKey = false, lrGesture = HexLrGesture.CURSOR, hasSwipeDownCap = true)
        val overMoves = feedLine(over, 100f, 100f, 100f, 175f, steps = 10, t0 = 0L, t1 = 160L)
        assertTrue(overMoves.contains(HexGestureClassifier.Event.SwipeDownCapCancel))
        val overUp = over.onUp(100f, 175f, 180L, leftStartKey = true)
        assertFalse(overUp.contains(HexGestureClassifier.Event.SwipeDownCapCommit))

        // 3. 棘轮打断先撤回 SwipeDownCapPreview 再发 RatchetStart
        val rat = classifier()
        rat.onDown(100f, 100f, 0L, isTopRow = false, hasSwipeUp = false, glideEligible = false, isSpaceKey = false, lrGesture = HexLrGesture.CURSOR, hasSwipeDownCap = true)
        val r1 = feedLine(rat, 100f, 100f, 100f, 122f, steps = 4, t0 = 0L, t1 = 40L)
        assertTrue(r1.contains(HexGestureClassifier.Event.SwipeDownCapPreview(armed = false)))
        val r2 = feedCircle(rat, cx = 124f, cy = 122f, radius = 24f, startDeg = 180f, sweepDeg = -200f, steps = 24, t0 = 40L)
        assertTrue(r2.contains(HexGestureClassifier.Event.SwipeDownCapCancel))
        assertTrue(r2.any { it is HexGestureClassifier.Event.RatchetStart })
        assertTrue(r2.indexOf(HexGestureClassifier.Event.SwipeDownCapCancel) < r2.indexOfFirst { it is HexGestureClassifier.Event.RatchetStart })

        // 4. 未 armed 时 90° L 形横拐撤回 SwipeDownCapPreview 且不误触 CURSOR（受 cursorMaxTurnDeg 保护）；直接横滑仍正常进 CURSOR
        val cur = classifier()
        cur.onDown(100f, 100f, 0L, isTopRow = false, hasSwipeUp = false, glideEligible = false, isSpaceKey = false, lrGesture = HexLrGesture.CURSOR, hasSwipeDownCap = true)
        val c1 = cur.onMove(100f, 118f, 30L, leftStartKey = false)
        assertTrue(c1.contains(HexGestureClassifier.Event.SwipeDownCapPreview(armed = false)))
        val c2 = cur.onMove(140f, 118f, 60L, leftStartKey = true)
        assertTrue(c2.contains(HexGestureClassifier.Event.SwipeDownCapCancel))
        assertTrue(c2.none { it is HexGestureClassifier.Event.CursorStep })

        val horiz = classifier()
        horiz.onDown(100f, 100f, 0L, isTopRow = false, hasSwipeUp = false, glideEligible = false, isSpaceKey = false, lrGesture = HexLrGesture.CURSOR, hasSwipeDownCap = true)
        val h1 = horiz.onMove(140f, 104f, 60L, leftStartKey = true)
        assertTrue(h1.none { it is HexGestureClassifier.Event.SwipeDownCapPreview })
        assertTrue(h1.any { it is HexGestureClassifier.Event.CursorStep })
    }

    @Test
    fun standardModeFastSouthFlickOnUpCommitsAndOverDistPullbackStaysCancelled() {
        // 1. 单帧 move <30dp 后在 onUp 跨过 30dp -> 正常提交 SwipeDownCapCommit
        val oneMove = classifier()
        oneMove.onDown(100f, 100f, 0L, isTopRow = false, hasSwipeUp = true, glideEligible = false, isSpaceKey = false, lrGesture = HexLrGesture.DELETE_RESTORE, hasSwipeDownCap = true)
        val m = oneMove.onMove(100f, 122f, 16L, leftStartKey = false)
        assertTrue(m.contains(HexGestureClassifier.Event.SwipeDownCapPreview(armed = false)))
        assertEquals(listOf(HexGestureClassifier.Event.SwipeDownCapCommit), oneMove.onUp(100f, 138f, 32L, leftStartKey = true))

        // 2. 直接 onDown -> onUp 跨过 30dp -> 正常提交 SwipeDownCapCommit
        val directUp = classifier()
        directUp.onDown(100f, 100f, 0L, isTopRow = false, hasSwipeUp = true, glideEligible = false, isSpaceKey = false, lrGesture = HexLrGesture.CURSOR, hasSwipeDownCap = true)
        assertEquals(listOf(HexGestureClassifier.Event.SwipeDownCapCommit), directUp.onUp(100f, 140f, 25L, leftStartKey = true))

        // 3. 超距取消（>65dp）后拉回 30..65dp 区间 -> 不得复活提交大写
        val overPull = classifier()
        overPull.onDown(100f, 100f, 0L, isTopRow = false, hasSwipeUp = false, glideEligible = false, isSpaceKey = false, lrGesture = HexLrGesture.CURSOR, hasSwipeDownCap = true)
        val o1 = overPull.onMove(100f, 136f, 20L, leftStartKey = true)
        assertTrue(o1.contains(HexGestureClassifier.Event.SwipeDownCapPreview(armed = true)))
        val o2 = overPull.onMove(100f, 175f, 40L, leftStartKey = true)
        assertTrue(o2.contains(HexGestureClassifier.Event.SwipeDownCapCancel))
        assertTrue(o2.contains(HexGestureClassifier.Event.CancelTap))
        overPull.onMove(100f, 145f, 60L, leftStartKey = true)
        val overUp = overPull.onUp(100f, 145f, 80L, leftStartKey = true)
        assertFalse(overUp.contains(HexGestureClassifier.Event.SwipeDownCapCommit))
        assertTrue(overUp.contains(HexGestureClassifier.Event.CancelTap))
    }

    @Test
    fun glideModePreviewCancelledInKeyLeavesStartKeyIntoGlideAndNorthToSouthHandsOff() {
        // 1. 滑行态键内正下滑预览撤回（previewCancelledInKey）后移出起始键 -> 无缝进入 GlideStart
        val southCancel = classifier()
        southCancel.onDown(100f, 100f, 0L, isTopRow = false, hasSwipeUp = true, glideEligible = true, isSpaceKey = false, lrGesture = HexLrGesture.CURSOR, hasSwipeDownCap = true)
        val s1 = southCancel.onMove(100f, 120f, 30L, leftStartKey = false)
        assertTrue(s1.contains(HexGestureClassifier.Event.SwipeDownCapPreview(armed = false)))
        val s2 = southCancel.onMove(100f, 120f, 250L, leftStartKey = false)
        assertTrue(s2.contains(HexGestureClassifier.Event.SwipeDownCapCancel))
        assertFalse(s2.contains(HexGestureClassifier.Event.GlideStart))
        val s3 = southCancel.onMove(135f, 120f, 280L, leftStartKey = true)
        assertTrue(s3.contains(HexGestureClassifier.Event.GlideStart))
        assertEquals(listOf(HexGestureClassifier.Event.GlideCommit), southCancel.onUp(135f, 120f, 300L, leftStartKey = true))

        // 2. 正北预览撤回后转正南/滑行（交叉路径）：键内不误触发滑行，出键后交接 GlideStart 且不误提交正南大写
        val northToSouth = classifier()
        northToSouth.onDown(100f, 150f, 0L, isTopRow = false, hasSwipeUp = true, glideEligible = true, isSpaceKey = false, lrGesture = HexLrGesture.CURSOR, hasSwipeDownCap = true)
        val n1 = northToSouth.onMove(100f, 130f, 30L, leftStartKey = false)
        assertTrue(n1.contains(HexGestureClassifier.Event.SwipeUpPreview(armed = false)))
        // 键内回拉至正南方向 -> 撤回正北预览且留在键内暂不启滑行
        val n2 = northToSouth.onMove(100f, 160f, 70L, leftStartKey = false)
        assertTrue(n2.contains(HexGestureClassifier.Event.SwipeUpCancel))
        assertFalse(n2.contains(HexGestureClassifier.Event.GlideStart))
        // 继续南向出键 -> 无缝进入 GlideStart，抬手提交 GlideCommit 而非 SwipeDownCapCommit
        val n3 = northToSouth.onMove(100f, 190f, 110L, leftStartKey = true)
        assertTrue(n3.contains(HexGestureClassifier.Event.GlideStart))
        assertEquals(listOf(HexGestureClassifier.Event.GlideCommit), northToSouth.onUp(100f, 190f, 130L, leftStartKey = true))
    }

    // ── 动态光标步长（F5 空格移光标灵敏度） ──

    @Test
    fun updateCursorStepPxOverridesSpaceAndGridThresholdsWithoutMutatingDefaults() {
        val c = classifier(density = 1f)
        val defaultSpace = c.config.spaceCursorStepPx
        val defaultGrid = c.config.cursorStepPx
        assertEquals(KeyboardDimens.CURSOR_STEP_DP, defaultSpace, 1e-4f)
        assertEquals(24f, defaultGrid, 1e-4f)

        // 空格更灵敏（8px），网格键更沉稳（40px）
        c.updateCursorStepPx(spaceStepPx = 8f, gridStepPx = 40f)
        assertEquals(defaultSpace, c.config.spaceCursorStepPx, 1e-4f)
        assertEquals(defaultGrid, c.config.cursorStepPx, 1e-4f)

        // 空格键按新步长 8px 触发
        c.onDown(200f, 100f, 0L, isTopRow = false, hasSwipeUp = false, glideEligible = false, isSpaceKey = true, lrGesture = HexLrGesture.CURSOR, spaceCursorEnabled = true)
        assertEquals(listOf(HexGestureClassifier.Event.CursorStep(1)), c.onMove(220f, 100f, 20L, leftStartKey = true))
        assertTrue(c.onMove(227f, 100f, 40L, leftStartKey = true).isEmpty())
        assertEquals(listOf(HexGestureClassifier.Event.CursorStep(1), HexGestureClassifier.Event.CursorStep(1)), c.onMove(236f, 100f, 60L, leftStartKey = true))
        assertEquals(listOf(HexGestureClassifier.Event.CursorStep(-1), HexGestureClassifier.Event.CursorStep(-1)), c.onMove(220f, 100f, 80L, leftStartKey = true))

        // 手势途中动态调大空格步长为 30px，立即生效
        c.updateCursorStepPx(spaceStepPx = 30f, gridStepPx = 40f)
        assertTrue(c.onMove(249f, 100f, 100L, leftStartKey = true).isEmpty())
        assertEquals(listOf(HexGestureClassifier.Event.CursorStep(1)), c.onMove(250f, 100f, 120L, leftStartKey = true))
        c.onUp(250f, 100f, 130L, leftStartKey = true)

        // 网格键按新步长 40px 触发
        c.onDown(200f, 100f, 0L, isTopRow = false, hasSwipeUp = false, glideEligible = false, isSpaceKey = false, lrGesture = HexLrGesture.CURSOR)
        assertEquals(listOf(HexGestureClassifier.Event.CursorStep(1)), c.onMove(235f, 100f, 20L, leftStartKey = true))
        assertTrue(c.onMove(274f, 100f, 40L, leftStartKey = true).isEmpty())
        assertEquals(listOf(HexGestureClassifier.Event.CursorStep(1)), c.onMove(275f, 100f, 60L, leftStartKey = true))
        c.onUp(275f, 100f, 70L, leftStartKey = true)
    }

    @Test
    fun ratchetDisabledPreventsRatchetAndPreservesCursorMode() {
        val c = classifier()
        val cx = 140f
        val cy = 140f
        val r = 28f
        // 直接画圈：ratchetEnabled = false 时不得进入 Mode.RATCHET
        c.onDown(
            cx,
            cy - r,
            0L,
            isTopRow = false,
            hasSwipeUp = false,
            glideEligible = false,
            isSpaceKey = false,
            lrGesture = HexLrGesture.OFF,
            ratchetEnabled = false,
        )
        val circleEvents = feedCircle(c, cx, cy, r, startDeg = -90f, sweepDeg = 300f, steps = 40)
        assertTrue(
            "expected no ratchet events when ratchetEnabled=false, got $circleEvents",
            circleEvents.none { it is HexGestureClassifier.Event.RatchetStart || it is HexGestureClassifier.Event.RatchetStep },
        )
        assertTrue(c.mode != HexGestureClassifier.Mode.RATCHET)
        c.onUp(cx, cy, 450L, leftStartKey = true)

        // 先横滑进 CURSOR 后再画圈：ratchetEnabled = false 时不得打断 CURSOR
        val c2 = classifier()
        c2.onDown(
            100f,
            100f,
            0L,
            isTopRow = false,
            hasSwipeUp = false,
            glideEligible = false,
            isSpaceKey = false,
            lrGesture = HexLrGesture.CURSOR,
            ratchetEnabled = false,
        )
        val straight = feedLine(c2, 100f, 100f, 145f, 100f, steps = 6, t0 = 0L, t1 = 60L)
        assertEquals(HexGestureClassifier.Mode.CURSOR, c2.mode)
        assertTrue(straight.any { it is HexGestureClassifier.Event.CursorStep })
        val arc = feedCircle(c2, cx = 145f, cy = 136f, radius = 36f, startDeg = -90f, sweepDeg = 280f, steps = 36, t0 = 60L)
        assertEquals(HexGestureClassifier.Mode.CURSOR, c2.mode)
        assertTrue(
            "expected no ratchet preemption when ratchetEnabled=false, got $arc",
            arc.none { it is HexGestureClassifier.Event.RatchetStart || it is HexGestureClassifier.Event.RatchetStep },
        )
        c2.onUp(145f, 136f, 500L, leftStartKey = true)
    }

    @Test
    fun spaceSuppressRatchetBlocksCircleAndCursorWhileOtherKeysStayActive() {
        val cx = 140f
        val cy = 140f
        val r = 28f

        // Space with suppressRatchet=true && spaceCursorEnabled=false: circle + pullback never emit ratchet/cursor.
        val space = classifier()
        space.onDown(
            cx,
            cy - r,
            0L,
            isTopRow = false,
            hasSwipeUp = true,
            glideEligible = false,
            isSpaceKey = true,
            lrGesture = HexLrGesture.CURSOR,
            spaceCursorEnabled = false,
            suppressRatchet = true,
        )
        val horiz = feedLine(space, cx, cy - r, cx - 60f, cy - r, steps = 8, t0 = 0L, t1 = 80L)
        val circle = feedCircle(space, cx - 60f, cy, r, startDeg = -90f, sweepDeg = 300f, steps = 36, t0 = 80L)
        val allSpace = horiz + circle
        assertEquals(HexGestureClassifier.Mode.UNDECIDED, space.mode)
        assertTrue(
            "space with suppressRatchet must never emit ratchet/cursor, got $allSpace",
            allSpace.none {
                it is HexGestureClassifier.Event.RatchetStart ||
                    it is HexGestureClassifier.Event.RatchetStep ||
                    it is HexGestureClassifier.Event.CursorStep
            },
        )
        space.onUp(cx - 60f, cy - r, 500L, leftStartKey = true)

        // Regular non-letter key keeps default suppressRatchet=false and still triggers RATCHET and CURSOR.
        val other = classifier()
        other.onDown(
            cx,
            cy - r,
            0L,
            isTopRow = false,
            hasSwipeUp = false,
            glideEligible = false,
            isSpaceKey = false,
            lrGesture = HexLrGesture.CURSOR,
            spaceCursorEnabled = false,
        )
        val otherEvents = feedCircle(other, cx, cy, r, startDeg = -90f, sweepDeg = 270f, steps = 36)
        assertEquals(HexGestureClassifier.Mode.RATCHET, other.mode)
        assertTrue(otherEvents.any { it is HexGestureClassifier.Event.RatchetStart })

        val otherCursor = classifier()
        otherCursor.onDown(
            100f,
            100f,
            0L,
            isTopRow = false,
            hasSwipeUp = false,
            glideEligible = false,
            isSpaceKey = false,
            lrGesture = HexLrGesture.CURSOR,
            spaceCursorEnabled = false,
        )
        val curEvents = feedLine(otherCursor, 100f, 100f, 150f, 100f, steps = 8, t0 = 0L, t1 = 80L)
        assertEquals(HexGestureClassifier.Mode.CURSOR, otherCursor.mode)
        assertTrue(curEvents.any { it is HexGestureClassifier.Event.CursorStep })
    }
}
