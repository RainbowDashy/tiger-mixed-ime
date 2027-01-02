package com.windinput.ime.keyboard

import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot

/**
 * Pure-JVM QWERTY glide vs. straight-north short-swipe gate (zero `android.*` dependencies).
 *
 * Mirrors [HexGestureClassifier]'s north-window contract so QWERTY glide mode revives:
 * - Top row (`R0`: `qwertyuiop` -> `1–0`): straight-north swipes (`±25°`, straightness `>= 0.92`,
 *   distance `>= 30dp`) unconditionally commit digits on lift.
 * - Other letter keys with a swipe symbol: short straight-north swipes (`30–70dp`, `< 220ms`,
 *   `±25°`, straightness `>= 0.92`) show the live bubble and commit the symbol on lift.
 * - Pulling back inside the start key after lighting up the preview cancels the bubble without
 *   accidentally starting glide.
 * - Deviating off-north, bending, exceeding `70dp`, or timing out seamlessly hands the full
 *   deduplicated trajectory starting from `ACTION_DOWN` over to FUTO Swipe.
 */
class QwertyGlideGate(
    val config: Config = Config(),
) {
    data class Config(
        val density: Float = 1f,
        val touchSlopPx: Float = 8f * density,
        val swipeUpActivatePx: Float = KeyboardDimens.SWIPE_ACTIVATE_DP * density,
        val glideActivatePx: Float = maxOf(8f * density * 1.6f, 18f * density),
        val northMaxAngleDeg: Float = 25f,
        val northMinStraightness: Float = 0.92f,
        val northMinDistPx: Float = 30f * density,
        val northMaxDistPx: Float = 70f * density,
        val northMaxDurationMs: Long = 220L,
        val turnAnchorStepPx: Float = 8f * density,
    )

    sealed interface Event {
        data class SwipeUpPreview(val armed: Boolean) : Event
        data object SwipeUpCommit : Event
        data object SwipeUpCancel : Event
        data object GlideStart : Event
        data object GlideMove : Event
        data object GlideCommit : Event
        data object TapCommit : Event
        data object CancelTap : Event
    }

    enum class Mode {
        IDLE,
        UNDECIDED,
        GLIDE,
    }

    private companion object {
        const val MAX_BUFFER_POINTS = 1024
        const val MIN_POINT_DIST_SQ = 4f
        const val MIN_POINT_DT_MS = 16L
    }

    var mode: Mode = Mode.IDLE
        private set

    val isGlideActive: Boolean
        get() = mode == Mode.GLIDE

    val isSwipePreviewShown: Boolean
        get() = swipePreviewShown

    private var downX = 0f
    private var downY = 0f
    private var downT = 0L

    private var isTopRow = false
    private var hasSwipeUp = false
    private var swipeSymbolsEnabled = true

    private var swipePreviewShown = false
    private var swipeArmed = false
    private var previewCancelledInKey = false

    private var turnAnchorX = 0f
    private var turnAnchorY = 0f
    private var anchorPathLen = 0f

    private var pointCount = 0
    private var bufX = FloatArray(128)
    private var bufY = FloatArray(128)
    private var bufT = LongArray(128)

    val bufferedCount: Int get() = pointCount

    fun copyBufferedPoints(dstX: FloatArray, dstY: FloatArray, dstT: LongArray): Int {
        val n = minOf(pointCount, dstX.size, dstY.size, dstT.size)
        System.arraycopy(bufX, 0, dstX, 0, n)
        System.arraycopy(bufY, 0, dstY, 0, n)
        System.arraycopy(bufT, 0, dstT, 0, n)
        return n
    }

    fun onDown(
        x: Float,
        y: Float,
        tMs: Long,
        isTopRow: Boolean,
        hasSwipeUp: Boolean,
        swipeSymbolsEnabled: Boolean = true,
    ) {
        downX = x
        downY = y
        downT = tMs
        this.isTopRow = isTopRow
        this.hasSwipeUp = hasSwipeUp
        this.swipeSymbolsEnabled = swipeSymbolsEnabled

        mode = Mode.UNDECIDED
        swipePreviewShown = false
        swipeArmed = false
        previewCancelledInKey = false
        turnAnchorX = x
        turnAnchorY = y
        anchorPathLen = 0f

        pointCount = 0
        appendPoint(x, y, tMs, force = true)
    }

    fun onMove(x: Float, y: Float, tMs: Long, leftStartKey: Boolean): List<Event> {
        if (mode == Mode.IDLE) return emptyList()
        if (mode == Mode.UNDECIDED) {
            appendPoint(x, y, tMs, force = false)
        } else {
            return listOf(Event.GlideMove)
        }

        updatePathLen(x, y)
        val effPathLen = anchorPathLen + hypot(x - turnAnchorX, y - turnAnchorY)
        val dx = x - downX
        val dyUp = downY - y
        val netDist = hypot(dx, dyUp)
        val straightness = if (effPathLen > 1e-4f) (netDist / effPathLen).coerceIn(0f, 1f) else 1f
        val elapsed = (tMs - downT).coerceAtLeast(0L)

        val events = ArrayList<Event>(2)
        val allowSwipeUp = hasSwipeUp && swipeSymbolsEnabled
        val isNorth = allowSwipeUp &&
            dyUp > 0f &&
            northAngleDeg(dx, dyUp) <= config.northMaxAngleDeg &&
            straightness >= config.northMinStraightness
        val stillNorthWindow = isNorth && (
            isTopRow || (netDist <= config.northMaxDistPx && elapsed < config.northMaxDurationMs)
            )

        if (stillNorthWindow) {
            if (dyUp >= config.swipeUpActivatePx) {
                val armed = netDist >= config.northMinDistPx
                if (!swipePreviewShown || armed != swipeArmed) {
                    swipePreviewShown = true
                    swipeArmed = armed
                    events += Event.SwipeUpPreview(armed)
                }
            }
            return events
        }

        if (swipePreviewShown) {
            swipePreviewShown = false
            swipeArmed = false
            events += Event.SwipeUpCancel
            if (!leftStartKey) {
                previewCancelledInKey = true
                return events
            }
        }
        if (previewCancelledInKey && !leftStartKey) {
            return events
        }

        val shouldStartGlide = netDist >= config.glideActivatePx ||
            (leftStartKey && netDist >= config.touchSlopPx * 1.25f)
        if (shouldStartGlide) {
            previewCancelledInKey = false
            appendPoint(x, y, tMs, force = true)
            mode = Mode.GLIDE
            events += Event.GlideStart
        }
        return events
    }

    fun onUp(x: Float, y: Float, tMs: Long, leftStartKey: Boolean): List<Event> {
        if (mode == Mode.IDLE) return emptyList()
        val currentMode = mode
        if (currentMode == Mode.GLIDE) {
            reset()
            return listOf(Event.GlideCommit)
        }

        appendPoint(x, y, tMs, force = true)
        updatePathLen(x, y)
        val effPathLen = anchorPathLen + hypot(x - turnAnchorX, y - turnAnchorY)
        val dx = x - downX
        val dyUp = downY - y
        val netDist = hypot(dx, dyUp)
        val straightness = if (effPathLen > 1e-4f) (netDist / effPathLen).coerceIn(0f, 1f) else 1f
        val elapsed = (tMs - downT).coerceAtLeast(0L)

        val hadPreview = swipePreviewShown
        val allowSwipeUp = hasSwipeUp && swipeSymbolsEnabled
        val isNorth = dyUp > 0f &&
            northAngleDeg(dx, dyUp) <= config.northMaxAngleDeg &&
            straightness >= config.northMinStraightness
        val commitNorth = allowSwipeUp && isNorth && (
            (isTopRow && netDist >= config.northMinDistPx) ||
                (!isTopRow && netDist in config.northMinDistPx..config.northMaxDistPx &&
                    elapsed < config.northMaxDurationMs)
            )

        val events = ArrayList<Event>(2)
        when {
            commitNorth -> events += Event.SwipeUpCommit
            else -> {
                if (hadPreview) events += Event.SwipeUpCancel
                if (!leftStartKey || netDist < config.touchSlopPx * 1.25f) {
                    events += Event.TapCommit
                } else {
                    events += Event.CancelTap
                }
            }
        }
        reset()
        return events
    }

    fun reset() {
        mode = Mode.IDLE
        swipePreviewShown = false
        swipeArmed = false
        previewCancelledInKey = false
        anchorPathLen = 0f
        pointCount = 0
    }

    private fun updatePathLen(x: Float, y: Float) {
        val vLen = hypot(x - turnAnchorX, y - turnAnchorY)
        if (vLen < config.turnAnchorStepPx) return
        anchorPathLen += vLen
        turnAnchorX = x
        turnAnchorY = y
    }

    private fun appendPoint(x: Float, y: Float, tMs: Long, force: Boolean) {
        if (pointCount >= MAX_BUFFER_POINTS) return
        if (pointCount > 0) {
            val prevX = bufX[pointCount - 1]
            val prevY = bufY[pointCount - 1]
            val prevT = bufT[pointCount - 1]
            if (prevX == x && prevY == y && prevT == tMs) return
            if (!force) {
                val d2 = (x - prevX) * (x - prevX) + (y - prevY) * (y - prevY)
                if (d2 < MIN_POINT_DIST_SQ && (tMs - prevT) < MIN_POINT_DT_MS) return
            }
        }
        if (pointCount >= bufX.size) {
            val nextCap = minOf(bufX.size * 2, MAX_BUFFER_POINTS)
            bufX = bufX.copyOf(nextCap)
            bufY = bufY.copyOf(nextCap)
            bufT = bufT.copyOf(nextCap)
        }
        bufX[pointCount] = x
        bufY[pointCount] = y
        bufT[pointCount] = tMs
        pointCount++
    }

    private fun northAngleDeg(dx: Float, dyUp: Float): Float =
        Math.toDegrees(atan2(abs(dx).toDouble(), dyUp.toDouble())).toFloat()
}
