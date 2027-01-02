package com.windinput.ime.swipe

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class EnglishCursorTrackerTest {

    @Test
    fun longGlideCommitIntermediateCallbacksKeepPhantomSpace() {
        val tracker = EnglishCursorTracker(timeoutMs = 400L)
        val sm = EnglishSpaceStateMachine()

        // User taps 'i' at 0 -> 1, settles at 1
        assertEquals(1, tracker.recordEdit(selStart = 0, selEnd = 0, deleteBefore = 0, insertLen = 1, nowMs = 100L))
        sm.onEnglishTapChar('i', "", autoSpaceEnabled = true, nowMs = 100L)
        assertFalse(tracker.onSelectionUpdate(1, 1, nowMs = 110L))
        assertFalse(tracker.awaitingOwnSelection)

        // Glide "understand": onBeforeGlideCommit rewrites "i" -> "I" (1 -> 1), then commits " understand" (11 chars)
        val preMut = sm.onBeforeGlideCommit("i", autoCapStandaloneI = true)
        assertEquals(1, preMut.deleteBefore)
        assertEquals("I", preMut.commitText)
        assertEquals(1, tracker.recordEdit(1, 1, deleteBefore = 1, insertLen = 1, nowMs = 150L))

        // Async IC still reports stale selBefore = (1, 1) when glide commit fires
        val anchor = tracker.recordEdit(1, 1, deleteBefore = 0, insertLen = " understand".length, nowMs = 155L)
        assertEquals(12, anchor)
        sm.onGlideCommitted(hadTrailingSpace = false)
        assertEquals(SpaceState.PHANTOM, sm.spaceState)
        assertTrue(tracker.awaitingMin <= 0)
        assertTrue(tracker.awaitingMax >= 14)

        // Earlier intermediate callbacks (0, 1, 3) fall outside old +-8 window of 12, must NOT reset PHANTOM
        for ((pos, ts) in listOf(0 to 160L, 1 to 165L, 3 to 170L)) {
            val shouldReset = tracker.onSelectionUpdate(pos, pos, nowMs = ts)
            assertFalse("intermediate cursor $pos must not reset", shouldReset)
            assertTrue("must stay awaiting until exact 12 arrives", tracker.awaitingOwnSelection)
        }
        assertEquals(SpaceState.PHANTOM, sm.spaceState)

        // Exact expected cursor settles cleanly without resetting PHANTOM
        assertFalse(tracker.onSelectionUpdate(12, 12, nowMs = 180L))
        assertFalse(tracker.awaitingOwnSelection)
        assertEquals(12, tracker.expectedCursor)
        assertEquals(SpaceState.PHANTOM, sm.spaceState)

        // Next tap 'a' prepends space -> "I understand a" (not "I understanda")
        val nextMut = sm.onEnglishTapChar('a', "I understand", autoSpaceEnabled = true, nowMs = 190L)
        assertEquals(" a", nextMut.commitText)
    }

    @Test
    fun longGlideAlternativeReplacementHandlesStaleSelBeforeAndIntermediates() {
        val tracker = EnglishCursorTracker(timeoutMs = 400L)
        val sm = EnglishSpaceStateMachine()

        // Initial glide "understand" (10 chars) at 0 -> 10
        assertEquals(10, tracker.recordEdit(0, 0, deleteBefore = 0, insertLen = 10, nowMs = 100L))
        sm.onGlideCommitted(hadTrailingSpace = false)

        // Before callback for 10 lands, user picks alternative "understanding" (13 chars) on stale selBefore = (0, 0)
        val replacedAnchor = tracker.recordEdit(0, 0, deleteBefore = 10, insertLen = 13, nowMs = 140L)
        assertEquals(13, replacedAnchor)
        sm.onGlideAlternativePicked(hasTrailingSpace = false)
        assertEquals(SpaceState.PHANTOM, sm.spaceState)

        // Intermediate callbacks (0, 10) must keep awaiting and keep PHANTOM
        assertFalse(tracker.onSelectionUpdate(0, 0, nowMs = 150L))
        assertTrue(tracker.awaitingOwnSelection)
        assertFalse(tracker.onSelectionUpdate(10, 10, nowMs = 160L))
        assertTrue(tracker.awaitingOwnSelection)

        // Final callback (13) settles cleanly
        assertFalse(tracker.onSelectionUpdate(13, 13, nowMs = 170L))
        assertFalse(tracker.awaitingOwnSelection)
        assertEquals(13, tracker.expectedCursor)
        assertEquals(SpaceState.PHANTOM, sm.spaceState)
    }

    @Test
    fun doubleAsyncKeycodeDelChainsFromExpectedCursorWithoutFalseReset() {
        val tracker = EnglishCursorTracker(timeoutMs = 400L)
        val sm = EnglishSpaceStateMachine()

        // Cursor settled at 10 after typing "hello worl"
        tracker.syncSettled(10)
        sm.onEnglishTapChar('l', "hello wor", autoSpaceEnabled = true, nowMs = 100L)

        // Press KEYCODE_DEL twice rapidly; async IC reports stale selBefore = (10, 10) for both
        assertEquals(9, tracker.recordEdit(10, 10, deleteBefore = 1, insertLen = 0, nowMs = 120L))
        assertEquals(8, tracker.recordEdit(10, 10, deleteBefore = 1, insertLen = 0, nowMs = 140L))
        assertEquals(6, tracker.awaitingMin)
        assertEquals(12, tracker.awaitingMax)

        // First callback (9) must NOT clear awaitingOwnSelection
        assertFalse(tracker.onSelectionUpdate(9, 9, nowMs = 155L))
        assertTrue(tracker.awaitingOwnSelection)
        assertEquals(8, tracker.expectedCursor)

        // Second callback (8) settles cleanly
        assertFalse(tracker.onSelectionUpdate(8, 8, nowMs = 170L))
        assertFalse(tracker.awaitingOwnSelection)
        assertEquals(8, tracker.expectedCursor)
    }

    @Test
    fun webViewStaleSelBeforeDoubleKeystrokeChainsAndPreservesAntiphantom() {
        val tracker = EnglishCursorTracker(timeoutMs = 400L)
        val sm = EnglishSpaceStateMachine()

        // Starting at cursor 5 ("hello")
        tracker.syncSettled(5)

        // Key 1: '.' -> ". " (ANTIPHANTOM, +2 chars -> 7)
        val dotMut = sm.onEnglishTapChar('.', "hello", autoSpaceEnabled = true, nowMs = 100L)
        assertEquals(". ", dotMut.commitText)
        assertEquals(SpaceState.ANTIPHANTOM, sm.spaceState)
        assertEquals(7, tracker.recordEdit(5, 5, dotMut.deleteBefore, dotMut.commitText.length, nowMs = 100L))

        // Key 2: 'a' before '.' callback arrives; WebView still reports stale selBefore = (5, 5)
        val aMut = sm.onEnglishTapChar('a', "hello. ", autoSpaceEnabled = true, nowMs = 120L)
        assertEquals("a", aMut.commitText)
        assertEquals(8, tracker.recordEdit(5, 5, aMut.deleteBefore, aMut.commitText.length, nowMs = 120L))

        // Callback for key 1 arrives (7) -> must stay awaiting for 8, must not reset
        assertFalse(tracker.onSelectionUpdate(7, 7, nowMs = 135L))
        assertTrue(tracker.awaitingOwnSelection)

        // Callback for key 2 arrives (8) -> settles cleanly
        assertFalse(tracker.onSelectionUpdate(8, 8, nowMs = 150L))
        assertFalse(tracker.awaitingOwnSelection)
        assertEquals(8, tracker.expectedCursor)
    }

    @Test
    fun webViewGlideFollowedByTapWithStaleSelBeforePreventsGluing() {
        val tracker = EnglishCursorTracker(timeoutMs = 400L)
        val sm = EnglishSpaceStateMachine()

        // Glide "something" (9 chars) at 0 -> 9
        assertEquals(9, tracker.recordEdit(0, 0, deleteBefore = 0, insertLen = 9, nowMs = 100L))
        sm.onGlideCommitted(hadTrailingSpace = false)
        assertEquals(SpaceState.PHANTOM, sm.spaceState)

        // User taps 'a' before glide callback lands; async IC still reports selBefore = (0, 0)
        val tapMut = sm.onEnglishTapChar('a', "something", autoSpaceEnabled = true, nowMs = 120L)
        assertEquals(" a", tapMut.commitText)
        assertEquals(11, tracker.recordEdit(0, 0, tapMut.deleteBefore, tapMut.commitText.length, nowMs = 120L))

        // Glide callback (9) arrives first -> must NOT reset tracker or FSM
        assertFalse(tracker.onSelectionUpdate(9, 9, nowMs = 135L))
        assertTrue(tracker.awaitingOwnSelection)

        // Tap callback (11) settles cleanly
        assertFalse(tracker.onSelectionUpdate(11, 11, nowMs = 150L))
        assertFalse(tracker.awaitingOwnSelection)
        assertEquals(11, tracker.expectedCursor)
    }

    @Test
    fun realUserCursorMoveAndSelectionDragAlwaysReset() {
        val tracker = EnglishCursorTracker(timeoutMs = 400L)
        val sm = EnglishSpaceStateMachine()

        // 1. User taps far outside [awaitingMin, awaitingMax] while awaiting
        tracker.recordEdit(10, 10, deleteBefore = 0, insertLen = 5, nowMs = 100L)
        sm.onGlideCommitted(hadTrailingSpace = false)
        assertTrue(tracker.onSelectionUpdate(25, 25, nowMs = 120L))
        sm.onCursorMovedOrReset()
        assertEquals(SpaceState.NONE, sm.spaceState)
        assertNull(tracker.expectedCursor)
        assertFalse(tracker.awaitingOwnSelection)

        // 2. User taps even 1 char away after settling
        tracker.syncSettled(10)
        sm.onGlideCommitted(hadTrailingSpace = false)
        assertTrue(tracker.onSelectionUpdate(9, 9, nowMs = 200L))
        sm.onCursorMovedOrReset()
        assertEquals(SpaceState.NONE, sm.spaceState)
        assertNull(tracker.expectedCursor)

        // 3. User drags a non-collapsed selection while awaiting
        tracker.recordEdit(5, 5, deleteBefore = 0, insertLen = 8, nowMs = 300L)
        sm.onGlideCommitted(hadTrailingSpace = false)
        assertTrue(tracker.onSelectionUpdate(5, 9, nowMs = 310L))
        sm.onCursorMovedOrReset()
        assertEquals(SpaceState.NONE, sm.spaceState)
        assertNull(tracker.expectedCursor)
    }

    @Test
    fun timeoutResetsStaleAwaitingWhenCursorIsNotExpected() {
        val tracker = EnglishCursorTracker(timeoutMs = 400L)

        tracker.recordEdit(10, 10, deleteBefore = 0, insertLen = 4, nowMs = 100L)
        // Within timeout and inside window -> keep awaiting
        assertFalse(tracker.onSelectionUpdate(12, 12, nowMs = 499L))
        assertTrue(tracker.awaitingOwnSelection)

        // Past timeout with non-expected cursor -> reset
        assertTrue(tracker.onSelectionUpdate(12, 12, nowMs = 501L))
        assertNull(tracker.expectedCursor)
        assertFalse(tracker.awaitingOwnSelection)
    }

    @Test
    fun syncSettledRealignsTrackerAfterGlideAnchorHit() {
        val tracker = EnglishCursorTracker(timeoutMs = 400L)

        tracker.recordEdit(0, 0, deleteBefore = 0, insertLen = 10, nowMs = 100L)
        tracker.syncSettled(10)
        assertFalse(tracker.awaitingOwnSelection)
        assertEquals(10, tracker.expectedCursor)

        // Moving away by 1 char now resets immediately
        assertTrue(tracker.onSelectionUpdate(9, 9, nowMs = 120L))
        assertNull(tracker.expectedCursor)
    }

    @Test
    fun rangeSelectionEditDoesNotChainStaleCollapsedSnapshot() {
        val tracker = EnglishCursorTracker(timeoutMs = 400L)

        // Replacing selection [5, 9] with "hello" (5 chars) -> expected 10
        assertEquals(10, tracker.recordEdit(selStart = 5, selEnd = 9, deleteBefore = 0, insertLen = 5, nowMs = 100L))
        // Next collapsed edit at (5, 5) must NOT mistake the old range start 5 for stale collapsed selBefore
        assertEquals(6, tracker.recordEdit(selStart = 5, selEnd = 5, deleteBefore = 0, insertLen = 1, nowMs = 110L))
    }

    @Test
    fun longToShortAlternativeReplacementToleratesLateOriginalCursor() {
        val tracker = EnglishCursorTracker(timeoutMs = 400L)
        val sm = EnglishSpaceStateMachine()

        // Initial glide "understanding" (0 -> 13)
        assertEquals(13, tracker.recordEdit(selStart = 0, selEnd = 0, deleteBefore = 0, insertLen = 13, nowMs = 100L))
        sm.onGlideCommitted(hadTrailingSpace = false)

        // Immediately replaced with shorter alternative "under" (13 -> 5)
        assertEquals(5, tracker.recordEdit(selStart = 13, selEnd = 13, deleteBefore = 13, insertLen = 5, nowMs = 130L))
        sm.onGlideAlternativePicked(hasTrailingSpace = false)
        assertEquals(0, tracker.awaitingMin)
        assertEquals(15, tracker.awaitingMax)

        // Late callback (13, 13) from the first word must NOT falsely reset
        assertFalse(tracker.onSelectionUpdate(13, 13, nowMs = 150L))
        assertTrue(tracker.awaitingOwnSelection)
        assertEquals(5, tracker.expectedCursor)
        assertEquals(SpaceState.PHANTOM, sm.spaceState)

        // Final callback (5, 5) settles cleanly
        assertFalse(tracker.onSelectionUpdate(5, 5, nowMs = 170L))
        assertFalse(tracker.awaitingOwnSelection)
        assertEquals(5, tracker.expectedCursor)
        assertEquals(SpaceState.PHANTOM, sm.spaceState)
    }

    @Test
    fun replacementCoversAfterDeleteIntermediateCursor() {
        val tracker = EnglishCursorTracker(timeoutMs = 400L)
        val sm = EnglishSpaceStateMachine()

        // Settled at 20, delete 10 then insert 13 -> base=20, afterDelete=10, expected=23
        tracker.syncSettled(20)
        assertEquals(23, tracker.recordEdit(selStart = 20, selEnd = 20, deleteBefore = 10, insertLen = 13, nowMs = 100L))
        sm.onGlideAlternativePicked(hasTrailingSpace = false)
        assertEquals(8, tracker.awaitingMin)
        assertEquals(25, tracker.awaitingMax)

        // Non-batched editor reporting intermediate (10, 10) after delete must NOT reset
        assertFalse(tracker.onSelectionUpdate(10, 10, nowMs = 120L))
        assertTrue(tracker.awaitingOwnSelection)
        assertEquals(23, tracker.expectedCursor)
        assertEquals(SpaceState.PHANTOM, sm.spaceState)

        // Final callback (23, 23) settles cleanly
        assertFalse(tracker.onSelectionUpdate(23, 23, nowMs = 140L))
        assertFalse(tracker.awaitingOwnSelection)
        assertEquals(23, tracker.expectedCursor)
    }

    @Test
    fun consecutiveLongThenShortGlideAndRecordAbsoluteCoverFullRange() {
        val tracker = EnglishCursorTracker(timeoutMs = 400L)

        // Consecutive glides: long (0 -> 13) followed immediately by short (13 -> 16)
        assertEquals(13, tracker.recordEdit(selStart = 0, selEnd = 0, deleteBefore = 0, insertLen = 13, nowMs = 100L))
        assertEquals(16, tracker.recordEdit(selStart = 13, selEnd = 13, deleteBefore = 0, insertLen = 3, nowMs = 120L))
        assertEquals(0, tracker.awaitingMin)
        assertEquals(18, tracker.awaitingMax)

        // Late intermediate callback (10, 10) from the long glide must NOT falsely reset
        assertFalse(tracker.onSelectionUpdate(10, 10, nowMs = 140L))
        assertTrue(tracker.awaitingOwnSelection)
        assertEquals(16, tracker.expectedCursor)
        assertFalse(tracker.onSelectionUpdate(16, 16, nowMs = 160L))
        assertFalse(tracker.awaitingOwnSelection)
        assertEquals(16, tracker.expectedCursor)

        // recordAbsolute with explicit base covers the entire [0, 12] range (plus margin)
        tracker.reset()
        tracker.recordAbsolute(expected = 12, nowMs = 200L, base = 0)
        assertEquals(12, tracker.expectedCursor)
        assertTrue(tracker.awaitingOwnSelection)
        assertEquals(0, tracker.awaitingMin)
        assertEquals(14, tracker.awaitingMax)
        assertFalse(tracker.onSelectionUpdate(0, 0, nowMs = 220L))
        assertTrue(tracker.awaitingOwnSelection)
        assertFalse(tracker.onSelectionUpdate(6, 6, nowMs = 230L))
        assertTrue(tracker.awaitingOwnSelection)
        assertFalse(tracker.onSelectionUpdate(12, 12, nowMs = 240L))
        assertFalse(tracker.awaitingOwnSelection)
        assertEquals(12, tracker.expectedCursor)
    }
}
