package com.windinput.ime.keyboard

import com.windinput.ime.core.TextSegment
import com.windinput.ime.keyboard.VerticalCandidateLayout.IntRect
import com.windinput.ime.keyboard.VerticalCandidateLayout.RunKind
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class VerticalCandidateLayoutTest {

    @Test
    fun tokenizesCjkTcyRotatedEnglishDigitsSurrogatesAndPunctuation() {
        val runs = VerticalCandidateLayout.tokenizeRuns("中文12月2026年5号Hello!", null)
        assertEquals(
            listOf(
                RunKind.UPRIGHT to "中",
                RunKind.UPRIGHT to "文",
                RunKind.TATE_CHU_YOKO to "12",
                RunKind.UPRIGHT to "月",
                RunKind.ROTATED_90 to "2026",
                RunKind.UPRIGHT to "年",
                RunKind.UPRIGHT to "5",
                RunKind.UPRIGHT to "号",
                RunKind.ROTATED_90 to "Hello!",
            ),
            runs.map { it.kind to it.text },
        )

        // Mixed alphanumeric stays rotated as one token (no spurious TCY split).
        val mixed = VerticalCandidateLayout.tokenizeRuns("iOS18", null)
        assertEquals(1, mixed.size)
        assertEquals(RunKind.ROTATED_90, mixed[0].kind)
        assertEquals("iOS18", mixed[0].text)

        // Surrogate pairs (CJK Ext B + Emoji) stay intact as single upright runs.
        val extB = "\uD840\uDC00" // 𠀀 U+20000
        val emoji = "\uD83D\uDE00" // 😀 U+1F600
        val surrogates = VerticalCandidateLayout.tokenizeRuns("${extB}好$emoji", null)
        assertEquals(listOf(extB, "好", emoji), surrogates.map { it.text })
        assertTrue(surrogates.all { it.kind == RunKind.UPRIGHT })

        // Vertical punctuation mapping for brackets / dash / ellipsis.
        val punct = VerticalCandidateLayout.tokenizeRuns("「甲—乙…」", null)
        assertEquals("﹁", punct[0].verticalGlyph)
        assertEquals("︱", punct[2].verticalGlyph)
        assertEquals("⋮", punct[4].verticalGlyph)
        assertEquals("﹂", punct[5].verticalGlyph)
    }

    @Test
    fun preservesDiffAndPinyinHintRolesAcrossSegments() {
        val segs = listOf(
            TextSegment("苹", null),
            TextSegment("(ping)", TextSegment.ROLE_PINYIN_HINT),
            TextSegment("果", TextSegment.ROLE_DIFF),
        )
        val runs = VerticalCandidateLayout.tokenizeRuns("苹(ping)果", segs)
        assertEquals(3, runs.size)
        assertEquals(null, runs[0].role)
        assertEquals(RunKind.UPRIGHT, runs[0].kind)
        assertEquals(TextSegment.ROLE_PINYIN_HINT, runs[1].role)
        assertEquals(RunKind.ROTATED_90, runs[1].kind)
        assertEquals(TextSegment.ROLE_DIFF, runs[2].role)
        assertEquals(RunKind.UPRIGHT, runs[2].kind)

        // Digit run split across segment boundary preserves ROLE_DIFF without smearing.
        val splitDigits = listOf(
            TextSegment("1", null),
            TextSegment("2", TextSegment.ROLE_DIFF),
        )
        val splitRuns = VerticalCandidateLayout.tokenizeRuns("12", splitDigits)
        assertEquals(2, splitRuns.size)
        assertEquals("1", splitRuns[0].text)
        assertNull(splitRuns[0].role)
        assertEquals("2", splitRuns[1].text)
        assertEquals(TextSegment.ROLE_DIFF, splitRuns[1].role)
    }

    @Test
    fun rightAndLeftMirrorCoordinatesAndGuardZoneAreSymmetric() {
        val viewportW = 240f
        val guardPx = 18f
        val colW = 84f

        // Right-hand mode (rail on LEFT): guard on RIGHT edge, #0 anchored flush at viewportW - guardPx.
        assertTrue(VerticalCandidateLayout.isRightAnchored(OneHandStrip.RIGHT))
        assertTrue(VerticalCandidateLayout.isInGuardZone(230f, viewportW, guardPx, rightAnchored = true))
        assertFalse(VerticalCandidateLayout.isInGuardZone(210f, viewportW, guardPx, rightAnchored = true))

        val r0 = VerticalCandidateLayout.columnScreenSpan(0, colW, 0f, viewportW, guardPx, rightAnchored = true)
        val r1 = VerticalCandidateLayout.columnScreenSpan(1, colW, 0f, viewportW, guardPx, rightAnchored = true)
        assertEquals(138f to 222f, r0)
        assertEquals(54f to 138f, r1)
        assertEquals(0, VerticalCandidateLayout.hitColumnIndex(200f, 10, colW, 0f, viewportW, guardPx, rightAnchored = true))
        assertEquals(1, VerticalCandidateLayout.hitColumnIndex(100f, 10, colW, 0f, viewportW, guardPx, rightAnchored = true))
        assertEquals(-1, VerticalCandidateLayout.hitColumnIndex(230f, 10, colW, 0f, viewportW, guardPx, rightAnchored = true))

        // Left-hand mode (rail on RIGHT): guard on LEFT edge, #0 anchored flush at guardPx.
        assertFalse(VerticalCandidateLayout.isRightAnchored(OneHandStrip.LEFT))
        assertTrue(VerticalCandidateLayout.isInGuardZone(5f, viewportW, guardPx, rightAnchored = false))
        assertFalse(VerticalCandidateLayout.isInGuardZone(20f, viewportW, guardPx, rightAnchored = false))

        val l0 = VerticalCandidateLayout.columnScreenSpan(0, colW, 0f, viewportW, guardPx, rightAnchored = false)
        val l1 = VerticalCandidateLayout.columnScreenSpan(1, colW, 0f, viewportW, guardPx, rightAnchored = false)
        assertEquals(18f to 102f, l0)
        assertEquals(102f to 186f, l1)
        assertEquals(0, VerticalCandidateLayout.hitColumnIndex(60f, 10, colW, 0f, viewportW, guardPx, rightAnchored = false))
        assertEquals(1, VerticalCandidateLayout.hitColumnIndex(140f, 10, colW, 0f, viewportW, guardPx, rightAnchored = false))
        assertEquals(-1, VerticalCandidateLayout.hitColumnIndex(10f, 10, colW, 0f, viewportW, guardPx, rightAnchored = false))
    }

    @Test
    fun revealAndAnchorClampKeepFirstColumnSafe() {
        val colW = 84f
        val usableW = 200f
        val count = 10

        // Target #1 always pins flush to 0.
        assertEquals(0f, VerticalCandidateLayout.scrollOffsetToRevealColumn(0, 300f, count, colW, usableW), 1e-3f)

        // Revealing far-off column #5 scrolls just enough to show its end.
        val reveal5 = VerticalCandidateLayout.scrollOffsetToRevealColumn(5, 0f, count, colW, usableW)
        assertEquals(6 * colW - usableW, reveal5, 1e-3f)

        // Already visible column keeps scroll unchanged.
        assertEquals(reveal5, VerticalCandidateLayout.scrollOffsetToRevealColumn(4, reveal5, count, colW, usableW), 1e-3f)

        // Small residual scroll near #1 snaps cleanly back to 0 on refresh/resize.
        assertEquals(0f, VerticalCandidateLayout.clampScrollPreservingAnchor(15f, count, colW, usableW), 1e-3f)
        // Larger scroll clamps strictly inside [0, maxScroll].
        val maxScroll = VerticalCandidateLayout.maxHorizontalScroll(count, colW, usableW)
        assertEquals(maxScroll, VerticalCandidateLayout.clampScrollPreservingAnchor(9999f, count, colW, usableW), 1e-3f)
    }

    @Test
    fun hysteresisCollapseColumnWidthGuardAndExclusionRectStayWithinBounds() {
        // Hysteresis: <58 collapses, >=62 expands, 58..61.9 holds previous state.
        assertTrue(VerticalCandidateLayout.nextCollapsedState(false, 57.9f))
        assertFalse(VerticalCandidateLayout.nextCollapsedState(false, 58f))
        assertFalse(VerticalCandidateLayout.nextCollapsedState(false, 61.9f))
        assertTrue(VerticalCandidateLayout.nextCollapsedState(true, 61.9f))
        assertFalse(VerticalCandidateLayout.nextCollapsedState(true, 62f))

        // Column width always within [26dp, 30dp].
        for (usableDp in listOf(40f, 54f, 60f, 75f, 100f, 140f, 220f)) {
            val w = VerticalCandidateLayout.computeColumnWidthDp(usableDp)
            assertTrue("colW=$w for usable=$usableDp", w in 26f..30f)
        }

        // Guard zone shrinks from 6dp to 4dp below 72dp rail width.
        assertEquals(4f, VerticalCandidateLayout.guardZoneDp(65f), 1e-3f)
        assertEquals(6f, VerticalCandidateLayout.guardZoneDp(72f), 1e-3f)

        // Exclusion rect: outer edge, <=28dp wide, bottom-up <=200dp tall.
        val rightExcl = VerticalCandidateLayout.computeExclusionRect(widthPx = 240, heightPx = 780, mode = OneHandStrip.RIGHT, density = 3f)
        assertNotNull(rightExcl)
        assertEquals(IntRect(0, 180, 84, 780), rightExcl)

        val leftExcl = VerticalCandidateLayout.computeExclusionRect(widthPx = 60, heightPx = 400, mode = OneHandStrip.LEFT, density = 3f)
        assertEquals(IntRect(0, 0, 60, 400), leftExcl)

        val leftWideExcl = VerticalCandidateLayout.computeExclusionRect(widthPx = 240, heightPx = 780, mode = OneHandStrip.LEFT, density = 3f)
        assertEquals(IntRect(156, 180, 240, 780), leftWideExcl)

        assertNull(VerticalCandidateLayout.computeExclusionRect(240, 780, OneHandStrip.OFF, 3f))
    }
}
