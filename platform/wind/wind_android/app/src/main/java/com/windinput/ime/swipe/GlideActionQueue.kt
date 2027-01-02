package com.windinput.ime.swipe

/**
 * Pure-JVM FIFO action queue that prevents fast post-glide taps/punct/Space/Enter/Chinese keys
 * from dropping or cancelling an in-flight glide commit, while letting an immediate Backspace
 * cancel the just-lifted glide commit without deleting an earlier character.
 *
 * Zero `android.*` dependencies so every race scenario can be unit-tested on the JVM.
 */
class GlideActionQueue(
    private val maxQueuedActions: Int = DEFAULT_MAX_QUEUED_ACTIONS,
) {
    companion object {
        const val DEFAULT_MAX_QUEUED_ACTIONS = 16
    }

    private var pendingCommits: Int = 0
    private val queuedActions = ArrayDeque<() -> Unit>()
    private var replaying = false

    val pendingGlideCommits: Int
        get() = pendingCommits

    val hasPendingCommits: Boolean
        get() = pendingCommits > 0

    val queuedCount: Int
        get() = queuedActions.size

    /** Record that a new [EnglishGlideEngine.requestCommit] has been dispatched. */
    fun onCommitStarted() {
        pendingCommits++
    }

    /**
     * Record that an in-flight commit resolved (succeeded, returned empty, or was dropped).
     * When all in-flight commits finish, replays queued actions in FIFO order (stopping if a
     * replayed action itself starts another glide commit).
     */
    fun onCommitFinished() {
        if (pendingCommits > 0) {
            pendingCommits--
        }
        if (pendingCommits == 0) {
            drainQueued()
        }
    }

    /**
     * Handle Backspace arriving while commits are in flight.
     *
     * Calls [cancelLatestCommit]; if it reports a commit was intercepted before delivery:
     * - symmetrically decrements [pendingCommits],
     * - clears queued follow-up actions so they cannot land out of order,
     * - returns `true` so the caller swallows this Backspace instead of deleting an earlier char.
     */
    fun onBackspaceWhilePending(cancelLatestCommit: () -> Boolean): Boolean {
        if (pendingCommits <= 0) return false
        if (!cancelLatestCommit()) return false
        pendingCommits = (pendingCommits - 1).coerceAtLeast(0)
        queuedActions.clear()
        return true
    }

    /**
     * Execute [action] immediately when idle, or enqueue it FIFO while glide commits are in flight.
     *
     * @return `true` if enqueued for deferred replay, `false` if executed immediately.
     */
    fun enqueueOrRun(action: () -> Unit): Boolean {
        if (pendingCommits > 0 || replaying) {
            if (queuedActions.size < maxQueuedActions) {
                queuedActions.addLast(action)
            }
            return true
        }
        action()
        return false
    }

    /** Cancel tracking and drop all queued actions (focus loss, editor switch, explicit cancel). */
    fun clearAll() {
        pendingCommits = 0
        queuedActions.clear()
    }

    private fun drainQueued() {
        if (replaying) return
        replaying = true
        try {
            while (pendingCommits == 0) {
                val next = queuedActions.removeFirstOrNull() ?: break
                next()
            }
        } finally {
            replaying = false
        }
    }
}
