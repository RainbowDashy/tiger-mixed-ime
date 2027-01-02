package com.windinput.ime.keyboard

import com.windinput.ime.keyboard.SpaceCandidateRuler.Direction
import com.windinput.ime.keyboard.SpaceCandidateRuler.Event
import com.windinput.ime.keyboard.SpaceCandidateRuler.KeySpan
import com.windinput.ime.keyboard.SpaceCandidateRuler.Phase
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SpaceCandidateRulerTest {

    private fun hexRowSpans(leftHand: Boolean): List<KeySpan> {
        val base = LayoutTweaks.applyFieldScene(KeyboardLayouts.hex, KeyboardLayer.LETTERS, com.windinput.ime.service.EditorFieldScene.NORMAL, isHex = true)
        val rows = if (leftHand) HexGeometry.mirrorRowsForLeftHand(base) else base
        val grid = HexGeometry.layout(rows, 360f, 1f, 3.4f, 3f, 3.2f)
        val spaceRow = grid.cells.first { it.key.action == KeyAction.Space }.row
        return grid.cells.mapIndexedNotNull { idx, cell ->
            if (cell.row != spaceRow) return@mapIndexedNotNull null
            KeySpan(idx, cell.bounds.left, cell.bounds.right, isSpace = cell.key.action == KeyAction.Space)
        }
    }

    private fun qwertyBottomSpans(bottomMode: String): List<KeySpan> {
        val rows = LayoutTweaks.apply(KeyboardLayouts.qwerty, KeyboardLayer.LETTERS, bottomRow = bottomMode, numberPage = LayoutTweaks.NUMBER_PAD9)
        val row = rows.last()
        val totalW = row.sumOf { it.widthWeight.toDouble() }.toFloat()
        val unit = 360f / totalW
        var x = 0f
        return row.mapIndexed { idx, key ->
            val w = unit * key.widthWeight
            val span = KeySpan(idx, x, x + w, isSpace = key.action == KeyAction.Space)
            x += w
            span
        }
    }

    @Test
    fun directionMatrixMatchesHexAndQwertyErgonomics() {
        assertEquals(Direction.LEFT, SpaceCandidateRuler.resolveDirection(isHex = true, oneHandMode = OneHandStrip.OFF))
        assertEquals(Direction.LEFT, SpaceCandidateRuler.resolveDirection(isHex = true, oneHandMode = OneHandStrip.RIGHT))
        assertEquals(Direction.RIGHT, SpaceCandidateRuler.resolveDirection(isHex = true, oneHandMode = OneHandStrip.LEFT))

        assertEquals(Direction.RIGHT, SpaceCandidateRuler.resolveDirection(isHex = false, oneHandMode = OneHandStrip.OFF))
        assertEquals(Direction.LEFT, SpaceCandidateRuler.resolveDirection(isHex = false, oneHandMode = OneHandStrip.RIGHT))
        assertEquals(Direction.RIGHT, SpaceCandidateRuler.resolveDirection(isHex = false, oneHandMode = OneHandStrip.LEFT))
    }

    @Test
    fun extractsHexAndQwertyBottomVariantsAndRespectsCandidateCount() {
        // Hex two-hand / right-hand extracts 5 slots going left from rightmost Space.
        val hexRight = hexRowSpans(leftHand = false)
        val hexRightSlots = SpaceCandidateRuler.extractSlots(hexRight, Direction.LEFT, candidateCount = 10)
        assertEquals(5, hexRightSlots.size)
        assertTrue(hexRightSlots.first().isSpace)
        for (i in 1 until hexRightSlots.size) {
            assertTrue(hexRightSlots[i].right <= hexRightSlots[i - 1].left + 1f)
        }

        // Hex left-hand mirrored extracts 5 slots going right from leftmost Space.
        val hexLeft = hexRowSpans(leftHand = true)
        val hexLeftSlots = SpaceCandidateRuler.extractSlots(hexLeft, Direction.RIGHT, candidateCount = 10)
        assertEquals(5, hexLeftSlots.size)
        assertTrue(hexLeftSlots.first().isSpace)
        for (i in 1 until hexLeftSlots.size) {
            assertTrue(hexLeftSlots[i].left >= hexLeftSlots[i - 1].right - 1f)
        }

        // QWERTY split / sym / merge variants: never exceed real neighbor count or candidateCount.
        val splitRight = SpaceCandidateRuler.extractSlots(qwertyBottomSpans(LayoutTweaks.BOTTOM_SPLIT), Direction.RIGHT, 10)
        assertEquals(4, splitRight.size) // space + '.' + lang + enter
        val splitLeft = SpaceCandidateRuler.extractSlots(qwertyBottomSpans(LayoutTweaks.BOTTOM_SPLIT), Direction.LEFT, 10)
        assertEquals(4, splitLeft.size) // space + ',' + 123 + sym
        val symLeft = SpaceCandidateRuler.extractSlots(qwertyBottomSpans(LayoutTweaks.BOTTOM_SYM), Direction.LEFT, 10)
        assertEquals(4, symLeft.size) // space + merged + 123 + sym
        val mergeLeft = SpaceCandidateRuler.extractSlots(qwertyBottomSpans(LayoutTweaks.BOTTOM_MERGE), Direction.LEFT, 10)
        assertEquals(3, mergeLeft.size) // space + merged + 123

        // Truncates cleanly when candidateCount < available keys.
        assertEquals(2, SpaceCandidateRuler.extractSlots(hexRight, Direction.LEFT, candidateCount = 2).size)
        val ruler = SpaceCandidateRuler()
        assertFalse(ruler.onDown(300f, 100f, hexRight, Direction.LEFT, candidateCount = 1, rowBottom = 140f, viewHeight = 320f, density = 1f))
    }

    @Test
    fun armsInsideSpaceHysteresisAcrossSeamsPullbackAndSingleBoundaryBuzz() {
        val row = listOf(
            KeySpan(0, 0f, 50f),
            KeySpan(1, 50f, 100f),
            KeySpan(2, 100f, 150f),
            KeySpan(3, 150f, 250f, isSpace = true),
        )
        val ruler = SpaceCandidateRuler()
        assertTrue(ruler.onDown(200f, 100f, row, Direction.LEFT, candidateCount = 4, rowBottom = 140f, viewHeight = 360f, density = 1f))
        assertEquals(Phase.ARMED, ruler.phase)

        // Small jitter inside Space stays ARMED (locked on #1).
        assertTrue(ruler.onMove(190f, 99f).isEmpty())
        assertEquals(Phase.ARMED, ruler.phase)
        assertEquals(0, ruler.activeSlotIndex)

        // Moving past 14dp left activates slot 0, then entering neighbor key switches to slot 1.
        val act = ruler.onMove(180f, 100f)
        assertEquals(Phase.ACTIVE, ruler.phase)
        assertEquals(listOf(Event.Activated(0)), act)

        val to1 = ruler.onMove(140f, 100f)
        assertEquals(listOf(Event.SlotChanged(1)), to1)
        assertEquals(1, ruler.activeSlotIndex)

        // Jitter inside 3dp hysteresis seam around x=100 does NOT bounce to slot 2.
        assertTrue(ruler.onMove(98f, 100f).isEmpty())
        assertEquals(1, ruler.activeSlotIndex)

        // Cross past 100 - 3 = 97 -> slot 2.
        assertEquals(listOf(Event.SlotChanged(2)), ruler.onMove(94f, 100f))

        // Reach last available slot 3 -> SlotChanged(3) + single HitBoundary.
        val to3 = ruler.onMove(30f, 100f)
        assertEquals(listOf(Event.SlotChanged(3), Event.HitBoundary), to3)
        // Staying / pushing further past last slot does NOT spam HitBoundary.
        assertTrue(ruler.onMove(10f, 100f).isEmpty())
        assertTrue(ruler.onMove(-20f, 100f).isEmpty())

        // Pull all the way back into Space -> slot 0 (#1) and commit on up.
        assertEquals(listOf(Event.SlotChanged(2)), ruler.onMove(80f, 100f))
        assertEquals(listOf(Event.SlotChanged(1)), ruler.onMove(130f, 100f))
        assertEquals(listOf(Event.SlotChanged(0)), ruler.onMove(190f, 100f))
        assertEquals(listOf(Event.Committed(0)), ruler.onUp())
        assertEquals(Phase.INACTIVE, ruler.phase)
    }

    @Test
    fun cancelZoneWorksForBothHexMidRowAndQwertyBottomEdgeAndRecoversOnMoveUp() {
        val row = listOf(
            KeySpan(0, 0f, 60f, isSpace = true),
            KeySpan(1, 60f, 120f),
            KeySpan(2, 120f, 180f),
        )
        // Hex case: rulerRowBottom = 160, viewHeight = 360 -> cancels at y > 160 + 52 = 212.
        val hexRuler = SpaceCandidateRuler()
        hexRuler.onDown(30f, 140f, row, Direction.RIGHT, candidateCount = 3, rowBottom = 160f, viewHeight = 360f, density = 1f)
        hexRuler.onMove(80f, 140f)
        assertEquals(1, hexRuler.activeSlotIndex)
        val cancelEvs = hexRuler.onMove(80f, 215f)
        assertEquals(Phase.CANCELLED, hexRuler.phase)
        assertEquals(listOf(Event.CancelStateChanged(true), Event.HitBoundary), cancelEvs)
        // Further down inside cancel zone does NOT re-buzz.
        assertTrue(hexRuler.onMove(80f, 240f).isEmpty())
        // Move back up recovers ACTIVE cleanly.
        val recover = hexRuler.onMove(130f, 150f)
        assertEquals(Phase.ACTIVE, hexRuler.phase)
        assertTrue(recover.contains(Event.CancelStateChanged(false)))
        assertEquals(2, hexRuler.activeSlotIndex)
        // Drop back into cancel zone and release -> Cancelled (no commit, no space).
        hexRuler.onMove(130f, 220f)
        assertEquals(listOf(Event.Cancelled), hexRuler.onUp())

        // QWERTY bottom row case: cancels at y > viewHeight + 4.
        val qwertyRuler = SpaceCandidateRuler()
        qwertyRuler.onDown(30f, 200f, row, Direction.RIGHT, candidateCount = 3, rowBottom = 236f, viewHeight = 240f, density = 1f)
        qwertyRuler.onMove(80f, 200f)
        assertEquals(Phase.ACTIVE, qwertyRuler.phase)
        assertEquals(listOf(Event.CancelStateChanged(true), Event.HitBoundary), qwertyRuler.onMove(80f, 246f))
        assertEquals(listOf(Event.Cancelled), qwertyRuler.onUp())
    }

    @Test
    fun diagonalUpwardEntryDoesNotActivateAndDirectNeighborEmitsSingleActivatedEvent() {
        val row = listOf(
            KeySpan(0, 0f, 50f),
            KeySpan(1, 50f, 100f),
            KeySpan(2, 100f, 150f),
            KeySpan(3, 150f, 200f, isSpace = true),
        )
        // P1-1: Diagonal upward move into neighbor's X span (|dy| >= |dx|) MUST stay ARMED.
        val upRuler = SpaceCandidateRuler()
        upRuler.onDown(155f, 120f, row, Direction.LEFT, candidateCount = 4, rowBottom = 140f, viewHeight = 320f, density = 1f)
        assertTrue(upRuler.onMove(140f, 80f).isEmpty()) // dx=-15, dy=-40 -> |dy| > |dx|
        assertEquals(Phase.ARMED, upRuler.phase)

        // P1-4: Jumping straight from ARMED into slot 1 emits Activated(1) only, NOT duplicate SlotChanged(1).
        val stepEvs = upRuler.onMove(130f, 120f)
        assertEquals(Phase.ACTIVE, upRuler.phase)
        assertEquals(listOf(Event.Activated(1)), stepEvs)
        assertEquals(1, upRuler.activeSlotIndex)
    }

    @Test
    fun truncateSlotsDuringArmedShrinksOrResetsSafely() {
        val row = listOf(
            KeySpan(0, 0f, 50f),
            KeySpan(1, 50f, 100f),
            KeySpan(2, 100f, 150f),
            KeySpan(3, 150f, 220f, isSpace = true),
        )
        val ruler = SpaceCandidateRuler()
        assertTrue(ruler.onDown(180f, 100f, row, Direction.LEFT, candidateCount = 4, rowBottom = 140f, viewHeight = 320f, density = 1f))
        assertEquals(4, ruler.slots.size)

        // Shrink to 2 keeps ARMED with 2 slots.
        assertTrue(ruler.truncateSlots(2))
        assertEquals(Phase.ARMED, ruler.phase)
        assertEquals(2, ruler.slots.size)

        // Shrink to 1 (or 0) resets cleanly to INACTIVE.
        assertFalse(ruler.truncateSlots(1))
        assertEquals(Phase.INACTIVE, ruler.phase)
        assertTrue(ruler.slots.isEmpty())
    }
}
