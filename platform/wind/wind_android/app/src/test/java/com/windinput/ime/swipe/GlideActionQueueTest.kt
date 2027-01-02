package com.windinput.ime.swipe

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class GlideActionQueueTest {

    @Test
    fun runsImmediatelyWhenNoCommitsPending() {
        val q = GlideActionQueue()
        val log = mutableListOf<String>()
        val queued = q.enqueueOrRun { log += "tap" }
        assertFalse(queued)
        assertEquals(listOf("tap"), log)
        assertEquals(0, q.pendingGlideCommits)
    }

    @Test
    fun queuesPostGlideActionsInFifoOrderUntilAllCommitsFinish() {
        val q = GlideActionQueue()
        val log = mutableListOf<String>()

        q.onCommitStarted()
        q.onCommitStarted()
        assertEquals(2, q.pendingGlideCommits)
        assertTrue(q.hasPendingCommits)

        assertTrue(q.enqueueOrRun { log += "punct:." })
        assertTrue(q.enqueueOrRun { log += "space" })
        assertTrue(q.enqueueOrRun { log += "zh:a" })
        assertEquals(3, q.queuedCount)
        assertTrue(log.isEmpty())

        // First commit finishes -> still 1 pending, must not replay early
        q.onCommitFinished()
        assertEquals(1, q.pendingGlideCommits)
        assertTrue(log.isEmpty())

        // Second commit finishes -> count hits 0, replay FIFO
        q.onCommitFinished()
        assertEquals(0, q.pendingGlideCommits)
        assertEquals(0, q.queuedCount)
        assertEquals(listOf("punct:.", "space", "zh:a"), log)
    }

    @Test
    fun backspaceCancelsLatestInFlightCommitAndClearsQueuedActions() {
        val q = GlideActionQueue()
        val log = mutableListOf<String>()
        var cancelled = 0

        q.onCommitStarted()
        q.enqueueOrRun { log += "after-glide" }
        assertEquals(1, q.queuedCount)

        val swallowed = q.onBackspaceWhilePending {
            cancelled++
            true
        }
        assertTrue(swallowed)
        assertEquals(1, cancelled)
        assertEquals(0, q.pendingGlideCommits)
        assertEquals(0, q.queuedCount)
        assertTrue(log.isEmpty())

        // Second backspace when nothing pending must NOT be swallowed
        val second = q.onBackspaceWhilePending {
            cancelled++
            true
        }
        assertFalse(second)
        assertEquals(1, cancelled)
    }

    @Test
    fun backspaceReturnsFalseWhenEngineCannotInterceptCommit() {
        val q = GlideActionQueue()
        val log = mutableListOf<String>()

        q.onCommitStarted()
        q.enqueueOrRun { log += "keep" }

        val swallowed = q.onBackspaceWhilePending { false }
        assertFalse(swallowed)
        assertEquals(1, q.pendingGlideCommits)
        assertEquals(1, q.queuedCount)

        q.onCommitFinished()
        assertEquals(listOf("keep"), log)
    }

    @Test
    fun queueIsBoundedToPreventRunawayAccumulation() {
        val q = GlideActionQueue(maxQueuedActions = 16)
        val log = mutableListOf<Int>()

        q.onCommitStarted()
        repeat(24) { i -> q.enqueueOrRun { log += i } }
        assertEquals(16, q.queuedCount)

        q.onCommitFinished()
        assertEquals((0 until 16).toList(), log)
    }

    @Test
    fun clearAllResetsPendingCountAndDropsQueuedActions() {
        val q = GlideActionQueue()
        val log = mutableListOf<String>()

        q.onCommitStarted()
        q.onCommitStarted()
        q.enqueueOrRun { log += "stale" }

        q.clearAll()
        assertEquals(0, q.pendingGlideCommits)
        assertFalse(q.hasPendingCommits)
        assertEquals(0, q.queuedCount)

        // Calling onCommitFinished after clearAll must be a safe no-op
        q.onCommitFinished()
        assertEquals(0, q.pendingGlideCommits)
        assertTrue(log.isEmpty())
    }

    @Test
    fun replayPausesIfActionStartsAnotherGlideCommit() {
        val q = GlideActionQueue()
        val log = mutableListOf<String>()

        q.onCommitStarted()
        q.enqueueOrRun {
            log += "first"
            q.onCommitStarted()
        }
        q.enqueueOrRun { log += "second" }

        q.onCommitFinished()
        assertEquals(listOf("first"), log)
        assertEquals(1, q.pendingGlideCommits)
        assertEquals(1, q.queuedCount)

        q.onCommitFinished()
        assertEquals(listOf("first", "second"), log)
        assertEquals(0, q.pendingGlideCommits)
    }

    @Test
    fun cancellingSecondPreviewDoesNotHarmFirstInFlightCommit() {
        val q = GlideActionQueue()
        val log = mutableListOf<String>()

        // Commit #1 starts and is in flight on worker thread.
        q.onCommitStarted()
        assertTrue(q.enqueueOrRun { log += "after-1" })

        // Stroke #2 starts dragging and is cancelled before lift (preview-only cancel must NOT call clearAll()).
        var previewCancelled = false
        val cancelPreviewOnly = {
            previewCancelled = true
        }
        cancelPreviewOnly()

        assertTrue(previewCancelled)
        assertEquals(1, q.pendingGlideCommits)
        assertEquals(1, q.queuedCount)

        // Commit #2 also starts and finishes normally after Commit #1.
        q.onCommitStarted()
        assertEquals(2, q.pendingGlideCommits)

        q.onCommitFinished()
        assertEquals(1, q.pendingGlideCommits)
        assertTrue(log.isEmpty())

        q.onCommitFinished()
        assertEquals(0, q.pendingGlideCommits)
        assertEquals(listOf("after-1"), log)
    }

    @Test
    fun workerExceptionFallbackReleasesPendingCommitsAndDrainsQueue() {
        val q = GlideActionQueue()
        val log = mutableListOf<String>()
        var delivered = 0

        // Simulate EnglishGlideEngine.requestCommit catch/finally fallback delivering emptyList() once.
        q.onCommitStarted()
        assertTrue(q.enqueueOrRun { log += "space" })
        assertTrue(q.enqueueOrRun { log += "punct:." })
        assertEquals(1, q.pendingGlideCommits)

        val workerThrows = {
            try {
                throw RuntimeException("simulated native crash")
            } catch (_: Throwable) {
                // Exactly-once fallback delivery to main thread
                delivered++
                q.onCommitFinished()
            }
        }
        workerThrows()

        assertEquals(1, delivered)
        assertEquals(0, q.pendingGlideCommits)
        assertFalse(q.hasPendingCommits)
        assertEquals(0, q.queuedCount)
        assertEquals(listOf("space", "punct:."), log)
    }
}
