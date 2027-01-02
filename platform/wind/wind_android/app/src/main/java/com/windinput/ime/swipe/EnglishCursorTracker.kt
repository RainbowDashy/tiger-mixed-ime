package com.windinput.ime.swipe

/**
 * Pure-JVM tracker for in-flight English editor cursor mutations under asynchronous
 * `InputConnection` implementations (e.g. WebView, Compose).
 *
 * - Chains consecutive edits that still observe the same stale collapsed `selBefore` snapshot.
 * - Maintains a dynamic `[awaitingMin, awaitingMax]` envelope covering all in-flight origins and
 *   targets so long glide commits (`>= 8` chars) and intermediate selection callbacks never falsely
 *   reset [EnglishSpaceStateMachine].
 * - Clears [awaitingOwnSelection] only when the exact [expectedCursor] arrives (or on timeout /
 *   out-of-window jump / non-collapsed selection).
 */
class EnglishCursorTracker(
    private val timeoutMs: Long = DEFAULT_AWAITING_SELECTION_TIMEOUT_MS,
) {
    companion object {
        const val DEFAULT_AWAITING_SELECTION_TIMEOUT_MS = 400L
        private const val WINDOW_MARGIN = 2
    }

    var expectedCursor: Int? = null
        private set

    var awaitingOwnSelection: Boolean = false
        private set

    private var awaitingSinceMs: Long = 0L
    private var lastEditSelBefore: Int? = null

    var awaitingMin: Int = 0
        private set

    var awaitingMax: Int = 0
        private set

    fun reset() {
        expectedCursor = null
        awaitingOwnSelection = false
        awaitingSinceMs = 0L
        lastEditSelBefore = null
        awaitingMin = 0
        awaitingMax = 0
    }

    /**
     * Record a self-initiated English edit given the `selStart..selEnd` read right before dispatch.
     *
     * If an earlier edit is still awaiting its async selection callback and the IC still reports
     * the same stale collapsed `selBefore`, chain from [expectedCursor] instead of regressing.
     */
    fun recordEdit(
        selStart: Int,
        selEnd: Int,
        deleteBefore: Int,
        insertLen: Int,
        nowMs: Long,
    ): Int {
        val isCollapsed = selStart == selEnd
        val prevExpected = expectedCursor
        val reuseStaleBase = awaitingOwnSelection &&
            prevExpected != null &&
            isCollapsed &&
            selStart == lastEditSelBefore
        val base = if (reuseStaleBase) {
            prevExpected
        } else {
            lastEditSelBefore = if (isCollapsed) selStart else null
            minOf(selStart, selEnd)
        }
        val afterDelete = (base - deleteBefore).coerceAtLeast(0)
        val newExpected = (afterDelete + insertLen).coerceAtLeast(0)
        val editMin = (minOf(base, afterDelete, newExpected) - WINDOW_MARGIN).coerceAtLeast(0)
        val editMax = maxOf(base, newExpected, selStart, selEnd) + WINDOW_MARGIN
        if (awaitingOwnSelection) {
            awaitingMin = minOf(awaitingMin, editMin)
            awaitingMax = maxOf(awaitingMax, editMax)
        } else {
            awaitingMin = editMin
            awaitingMax = editMax
        }
        expectedCursor = newExpected
        awaitingOwnSelection = true
        awaitingSinceMs = nowMs
        return newExpected
    }

    /**
     * Record a target cursor position directly when pre-edit selection was unavailable.
     */
    fun recordAbsolute(expected: Int, nowMs: Long, base: Int = expected) {
        val clampedTarget = expected.coerceAtLeast(0)
        val clampedBase = base.coerceAtLeast(0)
        val editMin = (minOf(clampedBase, clampedTarget) - WINDOW_MARGIN).coerceAtLeast(0)
        val editMax = maxOf(clampedBase, clampedTarget) + WINDOW_MARGIN
        if (awaitingOwnSelection) {
            awaitingMin = minOf(awaitingMin, editMin)
            awaitingMax = maxOf(awaitingMax, editMax)
        } else {
            awaitingMin = editMin
            awaitingMax = editMax
        }
        expectedCursor = clampedTarget
        awaitingOwnSelection = true
        awaitingSinceMs = nowMs
        lastEditSelBefore = null
    }

    /**
     * Synchronize tracker state when an authoritative owner (e.g. `onGlideSelectionUpdate`)
     * confirms the cursor has settled at [cursor].
     */
    fun syncSettled(cursor: Int) {
        val clamped = cursor.coerceAtLeast(0)
        expectedCursor = clamped
        awaitingOwnSelection = false
        awaitingSinceMs = 0L
        lastEditSelBefore = null
        awaitingMin = clamped
        awaitingMax = clamped
    }

    /**
     * Process an `onUpdateSelection` callback.
     *
     * @return `true` if the update indicates an external cursor move / range selection / timeout
     *   and the caller must reset [EnglishSpaceStateMachine].
     */
    fun onSelectionUpdate(newSelStart: Int, newSelEnd: Int, nowMs: Long): Boolean {
        if (newSelStart != newSelEnd) {
            reset()
            return true
        }
        val expected = expectedCursor ?: return false
        if (awaitingOwnSelection) {
            if (newSelStart == expected) {
                syncSettled(newSelStart)
                return false
            }
            val timedOut = nowMs - awaitingSinceMs > timeoutMs
            val outOfWindow = newSelStart < awaitingMin || newSelStart > awaitingMax
            if (timedOut || outOfWindow) {
                reset()
                return true
            }
            return false
        }
        if (newSelStart != expected) {
            reset()
            return true
        }
        return false
    }
}
