package com.windinput.ime.keyboard

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.hypot

class QwertyGlideGateTest {

    private fun gate(density: Float = 1f) =
        QwertyGlideGate(QwertyGlideGate.Config(density = density))

    private fun feedLine(
        g: QwertyGlideGate,
        x0: Float,
        y0: Float,
        x1: Float,
        y1: Float,
        steps: Int,
        t0: Long = 0L,
        t1: Long = 100L,
        leftAfterPx: Float = 20f,
    ): List<QwertyGlideGate.Event> {
        val all = mutableListOf<QwertyGlideGate.Event>()
        for (i in 1..steps) {
            val f = i.toFloat() / steps
            val x = x0 + (x1 - x0) * f
            val y = y0 + (y1 - y0) * f
            val t = t0 + ((t1 - t0) * f).toLong()
            all += g.onMove(x, y, t, leftStartKey = hypot(x - x0, y - y0) > leftAfterPx)
        }
        return all
    }

    @Test
    fun topRowLongOrSlowStraightNorthAlwaysCommitsDigit() {
        val g = gate()
        g.onDown(100f, 120f, 0L, isTopRow = true, hasSwipeUp = true)
        val moves = feedLine(g, 100f, 120f, 105f, 10f, steps = 12, t0 = 0L, t1 = 350L)
        assertTrue(moves.any { it is QwertyGlideGate.Event.SwipeUpPreview && it.armed })
        assertFalse(moves.contains(QwertyGlideGate.Event.GlideStart))
        assertEquals(listOf(QwertyGlideGate.Event.SwipeUpCommit), g.onUp(105f, 10f, 360L, leftStartKey = true))
    }

    @Test
    fun nonTopRowShortNorthCommitsSymbolWhileLongSlowDiagonalOrBentHandsOffToGlide() {
        // 1. Short straight north (45dp, 140ms) -> SwipeUpCommit
        val ok = gate()
        ok.onDown(100f, 150f, 0L, isTopRow = false, hasSwipeUp = true)
        val okMoves = feedLine(ok, 100f, 150f, 102f, 105f, steps = 8, t0 = 0L, t1 = 140L)
        assertFalse(okMoves.contains(QwertyGlideGate.Event.GlideStart))
        assertEquals(listOf(QwertyGlideGate.Event.SwipeUpCommit), ok.onUp(102f, 105f, 150L, leftStartKey = true))

        // 2. Exceeds 70dp -> cancel bubble + lossless handoff with zero duplicate points
        val tooLong = gate()
        tooLong.onDown(100f, 200f, 0L, isTopRow = false, hasSwipeUp = true)
        val longMoves = feedLine(tooLong, 100f, 200f, 100f, 115f, steps = 10, t0 = 0L, t1 = 120L)
        assertTrue(longMoves.contains(QwertyGlideGate.Event.SwipeUpCancel))
        assertTrue(longMoves.contains(QwertyGlideGate.Event.GlideStart))
        val bx = FloatArray(128)
        val by = FloatArray(128)
        val bt = LongArray(128)
        val n = tooLong.copyBufferedPoints(bx, by, bt)
        assertTrue(n >= 2)
        assertEquals(100f, bx[0], 1e-4f)
        assertEquals(200f, by[0], 1e-4f)
        assertEquals(0L, bt[0])
        for (i in 1 until n) {
            val dup = bx[i] == bx[i - 1] && by[i] == by[i - 1] && bt[i] == bt[i - 1]
            assertFalse("duplicate point at index $i", dup)
        }
        assertEquals(listOf(QwertyGlideGate.Event.GlideCommit), tooLong.onUp(100f, 115f, 130L, leftStartKey = true))

        // 3. Slow (>= 220ms) -> handoff to Glide
        val tooSlow = gate()
        tooSlow.onDown(100f, 150f, 0L, isTopRow = false, hasSwipeUp = true)
        val slowMoves = feedLine(tooSlow, 100f, 150f, 100f, 105f, steps = 8, t0 = 0L, t1 = 260L)
        assertTrue(slowMoves.contains(QwertyGlideGate.Event.GlideStart))
        assertEquals(listOf(QwertyGlideGate.Event.GlideCommit), tooSlow.onUp(100f, 105f, 270L, leftStartKey = true))

        // 4. Diagonal (> 25 deg) -> direct handoff to Glide
        val diag = gate()
        diag.onDown(100f, 150f, 0L, isTopRow = false, hasSwipeUp = true)
        val diagMoves = feedLine(diag, 100f, 150f, 140f, 110f, steps = 6, t0 = 0L, t1 = 90L)
        assertTrue(diagMoves.contains(QwertyGlideGate.Event.GlideStart))
        assertEquals(listOf(QwertyGlideGate.Event.GlideCommit), diag.onUp(140f, 110f, 100L, leftStartKey = true))

        // 5. Straight north then sharp bend (straightness < 0.92) -> handoff to Glide
        val bent = gate()
        bent.onDown(100f, 150f, 0L, isTopRow = false, hasSwipeUp = true)
        val m1 = feedLine(bent, 100f, 150f, 100f, 110f, steps = 5, t0 = 0L, t1 = 70L)
        assertFalse(m1.contains(QwertyGlideGate.Event.GlideStart))
        val m2 = feedLine(bent, 100f, 110f, 125f, 110f, steps = 5, t0 = 70L, t1 = 130L)
        assertTrue(m2.contains(QwertyGlideGate.Event.GlideStart))
        assertEquals(listOf(QwertyGlideGate.Event.GlideCommit), bent.onUp(125f, 110f, 140L, leftStartKey = true))
    }

    @Test
    fun previewPullbackAndInKeyTimeoutDoNotMisTriggerGlide() {
        val pull = gate()
        pull.onDown(100f, 150f, 0L, isTopRow = false, hasSwipeUp = true)
        val p1 = pull.onMove(100f, 130f, 40L, leftStartKey = false)
        assertTrue(p1.any { it is QwertyGlideGate.Event.SwipeUpPreview })
        val p2 = pull.onMove(100f, 134f, 70L, leftStartKey = false)
        val p3 = pull.onMove(100f, 148f, 110L, leftStartKey = false)
        val pUp = pull.onUp(100f, 148f, 130L, leftStartKey = false)
        val pullAll = p1 + p2 + p3 + pUp
        assertTrue(pullAll.contains(QwertyGlideGate.Event.SwipeUpCancel))
        assertFalse(pullAll.contains(QwertyGlideGate.Event.GlideStart))
        assertFalse(pullAll.contains(QwertyGlideGate.Event.GlideCommit))

        val hold = gate()
        hold.onDown(100f, 150f, 0L, isTopRow = false, hasSwipeUp = true)
        val h1 = hold.onMove(100f, 130f, 40L, leftStartKey = false)
        assertTrue(h1.any { it is QwertyGlideGate.Event.SwipeUpPreview })
        val h2 = hold.onMove(100f, 130f, 250L, leftStartKey = false)
        val hUp = hold.onUp(100f, 130f, 270L, leftStartKey = false)
        val holdAll = h1 + h2 + hUp
        assertTrue(holdAll.contains(QwertyGlideGate.Event.SwipeUpCancel))
        assertFalse(holdAll.contains(QwertyGlideGate.Event.GlideStart))
        assertFalse(holdAll.contains(QwertyGlideGate.Event.GlideCommit))
    }

    @Test
    fun tapAndDisabledSwipeSymbolsBehaveCleanly() {
        val tap = gate()
        tap.onDown(100f, 100f, 0L, isTopRow = true, hasSwipeUp = true)
        assertTrue(tap.onMove(102f, 99f, 20L, leftStartKey = false).isEmpty())
        assertEquals(listOf(QwertyGlideGate.Event.TapCommit), tap.onUp(102f, 99f, 40L, leftStartKey = false))

        val disabled = gate()
        disabled.onDown(100f, 150f, 0L, isTopRow = false, hasSwipeUp = true, swipeSymbolsEnabled = false)
        val moves = feedLine(disabled, 100f, 150f, 100f, 110f, steps = 6, t0 = 0L, t1 = 90L)
        assertTrue(moves.none { it is QwertyGlideGate.Event.SwipeUpPreview })
        assertTrue(moves.contains(QwertyGlideGate.Event.GlideStart))
        assertEquals(listOf(QwertyGlideGate.Event.GlideCommit), disabled.onUp(100f, 110f, 100L, leftStartKey = true))
    }

    @Test
    fun diagonalNorthPreviewArmedMatchesCommitThresholdUsingNetDistance() {
        val angleRad = Math.toRadians(20.0)
        val dist = 30.3f
        val x1 = 100f + (dist * kotlin.math.sin(angleRad)).toFloat()
        val y1 = 150f - (dist * kotlin.math.cos(angleRad)).toFloat()

        // netDist = 30.3dp >= 30dp even though dyUp = 28.47dp < 30dp -> preview MUST be armed and lift commits
        val g = gate()
        g.onDown(100f, 150f, 0L, isTopRow = false, hasSwipeUp = true)
        val moves = feedLine(g, 100f, 150f, x1, y1, steps = 8, t0 = 0L, t1 = 100L)
        val lastPreview = moves.filterIsInstance<QwertyGlideGate.Event.SwipeUpPreview>().lastOrNull()
        assertEquals(QwertyGlideGate.Event.SwipeUpPreview(armed = true), lastPreview)
        assertEquals(listOf(QwertyGlideGate.Event.SwipeUpCommit), g.onUp(x1, y1, 110L, leftStartKey = true))

        // Below 30dp netDist (29.5dp at 20 deg) -> preview unarmed and lift cancels rather than committing
        val shortDist = 29.5f
        val sx1 = 100f + (shortDist * kotlin.math.sin(angleRad)).toFloat()
        val sy1 = 150f - (shortDist * kotlin.math.cos(angleRad)).toFloat()
        val gShort = gate()
        gShort.onDown(100f, 150f, 0L, isTopRow = false, hasSwipeUp = true)
        val shortMoves = feedLine(gShort, 100f, 150f, sx1, sy1, steps = 8, t0 = 0L, t1 = 100L)
        val shortPreview = shortMoves.filterIsInstance<QwertyGlideGate.Event.SwipeUpPreview>().lastOrNull()
        assertEquals(QwertyGlideGate.Event.SwipeUpPreview(armed = false), shortPreview)
        val shortUp = gShort.onUp(sx1, sy1, 110L, leftStartKey = true)
        assertFalse(shortUp.contains(QwertyGlideGate.Event.SwipeUpCommit))
    }
}
