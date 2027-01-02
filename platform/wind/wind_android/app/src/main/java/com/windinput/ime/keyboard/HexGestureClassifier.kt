package com.windinput.ime.keyboard

import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot

/**
 * 蜂巢（Hex 5·5）左右直滑手势模式（对应设置项 [CONFIG_KEY]）。
 */
enum class HexLrGesture(val configValue: String) {
    CURSOR("cursor"),
    DELETE_RESTORE("delete_restore"),
    OFF("off");

    companion object {
        const val CONFIG_KEY = "ui.android.hex_lr_gesture"

        fun fromConfig(value: String?): HexLrGesture =
            entries.firstOrNull { it.configValue == value } ?: CURSOR
    }
}

/**
 * 蜂巢（Hex 5·5）全局统一手势分类器（纯 JVM，零 `android.*` 依赖）。
 *
 * 统一协调四类手势（退格键除外，由 [BackspaceGesture] 独立处理）：
 * 1. **上滑数字 / 符号 / 功能**：与英文滑行共存，顶排 `R0` 正北直划无条件出数字，
 *    其余键短直划（`30..70dp`, `<220ms`, `±25°`, 直度 `>=0.92`）出符号；
 * 2. **英文滑行无缝交接**：从 `ACTION_DOWN` 起缓冲原始轨迹点列，一旦偏离正北/正南短直划窗口即发
 *    [Event.GlideStart]，由调用方读取 [copyBufferedPoints] 零丢点移交 FUTO 滑行；进入 [Mode.GLIDE]
 *    后全程锁存至抬手，绝不被画圈棘轮或光标手势抢占（避免 `you`/`why` 等折返/兜圈词误移光标）；
 * 3. **画圈棘轮旋钮（Ratchet Dial，仅非滑行态生效）**：在 `glideEligible == false` 的按键上
 *    （空格键、非字母键、`SlotFocus` 改字态及关闭滑行时的全键盘），以 `>=8dp` 位移向量累计有符号转角
 *    `ΣΔθ`（屏幕坐标 `x→右, y→下`，CW = `+1`，CCW = `-1`），天然跟踪动态圆心；
 *    进入后每 `±60°` 发射 [Event.RatchetStep] 并支持顺逆平滑反转，也支持从 [Mode.CURSOR] 抢占进入；
 * 4. **左右直滑解耦（仅非滑行态生效）**：[HexLrGesture.CURSOR] 连续步进、[HexLrGesture.DELETE_RESTORE]
 *    仅在抬手时判定直滑（绝不中途误删）、[HexLrGesture.OFF] 禁用左右直滑。
 */
class HexGestureClassifier(
    val config: Config = Config(),
) {
    data class Config(
        val density: Float = 1f,
        val touchSlopPx: Float = 8f * density,
        val swipeUpActivatePx: Float = KeyboardDimens.SWIPE_ACTIVATE_DP * density,
        val swipeUpThresholdPx: Float = KeyboardDimens.SWIPE_THRESHOLD_DP * density,
        val cursorActivatePx: Float = 30f * density,
        val cursorStepPx: Float = 24f * density,
        val cursorHorizontalRatio: Float = 1.35f,
        val spaceCursorActivatePx: Float = KeyboardDimens.SWIPE_ACTIVATE_DP * density,
        val spaceCursorStepPx: Float = KeyboardDimens.CURSOR_STEP_DP * density,
        val glideActivatePx: Float = maxOf(8f * density * 1.6f, 18f * density),
        val turnAnchorStepPx: Float = 8f * density,
        val ratchetStepDeg: Float = 60f,
        val ratchetNormalDeg: Float = 80f,
        val ratchetNormalPathPx: Float = 36f * density,
        val ratchetNormalMaxStraightness: Float = 0.90f,
        val ratchetCursorDeg: Float = 100f,
        val ratchetCursorPathPx: Float = 44f * density,
        val ratchetCursorMaxStraightness: Float = 0.82f,
        val maxTurnSpikeDeg: Float = 135f,
        val northMaxAngleDeg: Float = 25f,
        val northMinStraightness: Float = 0.92f,
        val northMinDistPx: Float = 30f * density,
        val northMaxDistPx: Float = 70f * density,
        val northMaxDurationMs: Long = 220L,
        val southMaxAngleDeg: Float = 22f,
        val southMinStraightness: Float = 0.92f,
        val southMinDistPx: Float = 30f * density,
        val southMaxDistPx: Float = 65f * density,
        val southMaxDurationMs: Long = 220L,
        val swipeDownActivatePx: Float = KeyboardDimens.SWIPE_ACTIVATE_DP * density,
        val lrMinDistPx: Float = 30f * density,
        val lrMaxDistPx: Float = 65f * density,
        val lrMinStraightness: Float = 0.92f,
        val lrMaxAngleDeg: Float = 25f,
        val lrMaxTurnDeg: Float = 35f,
        val cursorMaxTurnDeg: Float = 45f,
    )

    sealed interface Event {
        data class SwipeUpPreview(val armed: Boolean) : Event
        data object SwipeUpCommit : Event
        data object SwipeUpCancel : Event
        data class SwipeDownCapPreview(val armed: Boolean) : Event
        data object SwipeDownCapCommit : Event
        data object SwipeDownCapCancel : Event
        data class RatchetStart(val delta: Int) : Event
        data class RatchetStep(val delta: Int) : Event
        data class CursorStep(val delta: Int) : Event
        data object DeleteLeft : Event
        data object RestoreRight : Event
        data object GlideStart : Event
        data object GlideMove : Event
        data object GlideCommit : Event
        data object TapCommit : Event
        data object CancelTap : Event
    }

    enum class Mode {
        IDLE,
        UNDECIDED,
        RATCHET,
        CURSOR,
        GLIDE,
    }

    private companion object {
        const val MAX_BUFFER_POINTS = 1024
        const val MIN_POINT_DIST_SQ = 4f
        const val MIN_POINT_DT_MS = 16L
    }

    var mode: Mode = Mode.IDLE
        private set

    val isGestureActive: Boolean
        get() = mode == Mode.RATCHET || mode == Mode.CURSOR || mode == Mode.GLIDE ||
            swipePreviewShown || swipeDownPreviewShown

    val isGlideActive: Boolean
        get() = mode == Mode.GLIDE

    val isSwipePreviewShown: Boolean
        get() = swipePreviewShown

    private var downX = 0f
    private var downY = 0f
    private var downT = 0L

    private var isTopRow = false
    private var hasSwipeUp = false
    private var hasSwipeDownCap = false
    private var glideEligible = false
    private var isSpaceKey = false
    private var lrGesture = HexLrGesture.CURSOR
    private var spaceCursorEnabled = true
    private var swipeSymbolsEnabled = true
    private var ratchetEnabled = true
    private var suppressRatchet = false
    private var tapMarginPx = 0f

    private var swipePreviewShown = false
    private var swipeArmed = false
    private var swipeDownPreviewShown = false
    private var swipeDownArmed = false
    private var previewCancelledInKey = false
    private var tapCancelled = false

    private var cursorAnchorX = 0f
    private var activeCursorStepPx = 0f
    private var dynamicSpaceCursorStepPx: Float = config.spaceCursorStepPx
    private var dynamicGridCursorStepPx: Float = config.cursorStepPx

    /** 运行时动态更新光标移动步长（空格键 / 网格键），保持 [Config] 默认值不变。 */
    fun updateCursorStepPx(spaceStepPx: Float, gridStepPx: Float) {
        dynamicSpaceCursorStepPx = if (spaceStepPx.isFinite()) spaceStepPx.coerceAtLeast(0f) else config.spaceCursorStepPx
        dynamicGridCursorStepPx = if (gridStepPx.isFinite()) gridStepPx.coerceAtLeast(0f) else config.cursorStepPx
        if (mode == Mode.CURSOR) {
            activeCursorStepPx = if (isSpaceKey) dynamicSpaceCursorStepPx else dynamicGridCursorStepPx
        }
    }

    private var turnAnchorX = 0f
    private var turnAnchorY = 0f
    private var prevVecX = 0f
    private var prevVecY = 0f
    private var hasPrevVec = false
    private var anchorPathLen = 0f
    private var signedTurnDeg = 0f
    private var absTurnDeg = 0f
    private var ratchetAccumDeg = 0f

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
        glideEligible: Boolean,
        isSpaceKey: Boolean,
        lrGesture: HexLrGesture,
        spaceCursorEnabled: Boolean = true,
        swipeSymbolsEnabled: Boolean = true,
        tapMarginPx: Float = config.touchSlopPx,
        hasSwipeDownCap: Boolean = false,
        ratchetEnabled: Boolean = true,
        suppressRatchet: Boolean = false,
    ) {
        downX = x
        downY = y
        downT = tMs
        this.isTopRow = isTopRow
        this.hasSwipeUp = hasSwipeUp
        this.hasSwipeDownCap = hasSwipeDownCap
        this.glideEligible = glideEligible
        this.isSpaceKey = isSpaceKey
        this.lrGesture = lrGesture
        this.spaceCursorEnabled = spaceCursorEnabled
        this.swipeSymbolsEnabled = swipeSymbolsEnabled
        this.ratchetEnabled = ratchetEnabled
        this.suppressRatchet = suppressRatchet
        this.tapMarginPx = tapMarginPx

        mode = Mode.UNDECIDED
        swipePreviewShown = false
        swipeArmed = false
        swipeDownPreviewShown = false
        swipeDownArmed = false
        previewCancelledInKey = false
        tapCancelled = false
        cursorAnchorX = x
        activeCursorStepPx = if (isSpaceKey) dynamicSpaceCursorStepPx else dynamicGridCursorStepPx

        turnAnchorX = x
        turnAnchorY = y
        prevVecX = 0f
        prevVecY = 0f
        hasPrevVec = false
        anchorPathLen = 0f
        signedTurnDeg = 0f
        absTurnDeg = 0f
        ratchetAccumDeg = 0f

        pointCount = 0
        if (glideEligible) {
            appendPoint(x, y, tMs, force = true)
        }
    }

    fun onMove(x: Float, y: Float, tMs: Long, leftStartKey: Boolean): List<Event> {
        if (mode == Mode.IDLE) return emptyList()
        if (mode == Mode.GLIDE) return listOf(Event.GlideMove)
        if (glideEligible && mode == Mode.UNDECIDED) {
            appendPoint(x, y, tMs, force = false)
        }
        val dTheta = updateTurn(x, y)
        val effPathLen = anchorPathLen + hypot(x - turnAnchorX, y - turnAnchorY)
        val dx = x - downX
        val dy = y - downY
        val dyUp = -dy
        val netDist = hypot(dx, dy)
        val straightness = if (effPathLen > 1e-4f) (netDist / effPathLen).coerceIn(0f, 1f) else 1f

        if (mode == Mode.RATCHET) {
            return emitRatchetSteps(dTheta)
        }

        val events = ArrayList<Event>(2)
        if (glideEligible) {
            handleGlideEligibleMove(x, y, tMs, leftStartKey, dx, dyUp, netDist, straightness, events)
        } else {
            handleStandardMove(x, y, leftStartKey, dx, dyUp, netDist, effPathLen, straightness, events)
        }
        return events
    }

    fun onUp(x: Float, y: Float, tMs: Long, leftStartKey: Boolean): List<Event> {
        if (mode == Mode.IDLE) return emptyList()
        if (glideEligible && mode == Mode.UNDECIDED) {
            appendPoint(x, y, tMs, force = true)
        }
        updateTurn(x, y)
        val effPathLen = anchorPathLen + hypot(x - turnAnchorX, y - turnAnchorY)
        val dx = x - downX
        val dy = y - downY
        val dyUp = -dy
        val netDist = hypot(dx, dy)
        val straightness = if (effPathLen > 1e-4f) (netDist / effPathLen).coerceIn(0f, 1f) else 1f
        val elapsed = (tMs - downT).coerceAtLeast(0L)

        val currentMode = mode
        val hadPreview = swipePreviewShown
        val wasArmed = swipeArmed
        val hadDownPreview = swipeDownPreviewShown
        val wasTapCancelled = tapCancelled
        val wasGlideEligible = glideEligible
        val wasTopRow = isTopRow
        val wasSpaceKey = isSpaceKey
        val hadSwipeUp = hasSwipeUp && swipeSymbolsEnabled
        val hadSwipeDownCap = hasSwipeDownCap
        val activeLr = lrGesture
        val dyDown = dy

        val events = ArrayList<Event>(2)
        when (currentMode) {
            Mode.RATCHET, Mode.CURSOR -> Unit
            Mode.GLIDE -> events += Event.GlideCommit
            Mode.UNDECIDED -> {
                if (wasGlideEligible) {
                    val isNorth = dyUp > 0f &&
                        northAngleDeg(dx, dyUp) <= config.northMaxAngleDeg &&
                        straightness >= config.northMinStraightness
                    val commitNorth = hadSwipeUp && isNorth && (
                        (wasTopRow && netDist >= config.northMinDistPx) ||
                            (!wasTopRow && netDist in config.northMinDistPx..config.northMaxDistPx &&
                                elapsed < config.northMaxDurationMs)
                        )
                    val isSouth = hadSwipeDownCap &&
                        dyDown > 0f &&
                        southAngleDeg(dx, dyDown) <= config.southMaxAngleDeg &&
                        straightness >= config.southMinStraightness
                    val commitSouth = isSouth &&
                        netDist in config.southMinDistPx..config.southMaxDistPx &&
                        elapsed < config.southMaxDurationMs
                    when {
                        commitNorth -> {
                            if (hadDownPreview) events += Event.SwipeDownCapCancel
                            events += Event.SwipeUpCommit
                        }
                        commitSouth -> {
                            if (hadPreview) events += Event.SwipeUpCancel
                            events += Event.SwipeDownCapCommit
                        }
                        else -> {
                            if (hadPreview) events += Event.SwipeUpCancel
                            if (hadDownPreview) events += Event.SwipeDownCapCancel
                            if (!leftStartKey || netDist < config.touchSlopPx * 1.25f) {
                                events += Event.TapCommit
                            } else {
                                events += Event.CancelTap
                            }
                        }
                    }
                } else {
                    val southValid = hadSwipeDownCap &&
                        dyDown > 0f &&
                        southAngleDeg(dx, dyDown) <= config.southMaxAngleDeg &&
                        straightness >= config.southMinStraightness &&
                        netDist in config.southMinDistPx..config.southMaxDistPx
                    if (hadPreview && wasArmed) {
                        if (hadDownPreview) events += Event.SwipeDownCapCancel
                        events += Event.SwipeUpCommit
                    } else if (!wasTapCancelled && southValid) {
                        if (hadPreview) events += Event.SwipeUpCancel
                        events += Event.SwipeDownCapCommit
                    } else {
                        if (hadPreview) events += Event.SwipeUpCancel
                        if (hadDownPreview) events += Event.SwipeDownCapCancel
                        val didLr = !wasSpaceKey &&
                            activeLr == HexLrGesture.DELETE_RESTORE &&
                            netDist in config.lrMinDistPx..config.lrMaxDistPx &&
                            straightness >= config.lrMinStraightness &&
                            horizAngleDeg(dx, dy) <= config.lrMaxAngleDeg &&
                            absTurnDeg < config.lrMaxTurnDeg
                        when {
                            didLr -> events += if (dx < 0f) Event.DeleteLeft else Event.RestoreRight
                            wasTapCancelled || leftStartKey -> events += Event.CancelTap
                            else -> events += Event.TapCommit
                        }
                    }
                }
            }
            Mode.IDLE -> Unit
        }
        reset()
        return events
    }

    fun reset() {
        mode = Mode.IDLE
        swipePreviewShown = false
        swipeArmed = false
        swipeDownPreviewShown = false
        swipeDownArmed = false
        previewCancelledInKey = false
        tapCancelled = false
        hasPrevVec = false
        anchorPathLen = 0f
        signedTurnDeg = 0f
        absTurnDeg = 0f
        ratchetAccumDeg = 0f
        pointCount = 0
    }

    private fun handleGlideEligibleMove(
        x: Float,
        y: Float,
        tMs: Long,
        leftStartKey: Boolean,
        dx: Float,
        dyUp: Float,
        netDist: Float,
        straightness: Float,
        events: MutableList<Event>,
    ) {
        val elapsed = (tMs - downT).coerceAtLeast(0L)
        val allowSwipeUp = hasSwipeUp && swipeSymbolsEnabled
        val isNorth = allowSwipeUp &&
            dyUp > 0f &&
            northAngleDeg(dx, dyUp) <= config.northMaxAngleDeg &&
            straightness >= config.northMinStraightness
        val stillNorthWindow = isNorth && (
            isTopRow || (netDist <= config.northMaxDistPx && elapsed < config.northMaxDurationMs)
            )

        if (stillNorthWindow) {
            if (swipeDownPreviewShown) {
                swipeDownPreviewShown = false
                swipeDownArmed = false
                events += Event.SwipeDownCapCancel
            }
            if (dyUp >= config.swipeUpActivatePx) {
                val armed = dyUp >= config.northMinDistPx
                if (!swipePreviewShown || armed != swipeArmed) {
                    swipePreviewShown = true
                    swipeArmed = armed
                    events += Event.SwipeUpPreview(armed)
                }
            }
            return
        }

        val dyDown = -dyUp
        val isSouth = hasSwipeDownCap &&
            dyDown > 0f &&
            southAngleDeg(dx, dyDown) <= config.southMaxAngleDeg &&
            straightness >= config.southMinStraightness
        val stillSouthWindow = isSouth &&
            netDist <= config.southMaxDistPx &&
            elapsed < config.southMaxDurationMs

        if (stillSouthWindow) {
            if (swipePreviewShown) {
                swipePreviewShown = false
                swipeArmed = false
                events += Event.SwipeUpCancel
            }
            if (dyDown >= config.swipeDownActivatePx) {
                val armed = netDist >= config.southMinDistPx
                if (!swipeDownPreviewShown || armed != swipeDownArmed) {
                    swipeDownPreviewShown = true
                    swipeDownArmed = armed
                    events += Event.SwipeDownCapPreview(armed)
                }
            }
            return
        }

        var brokePreview = false
        if (swipePreviewShown) {
            swipePreviewShown = false
            swipeArmed = false
            events += Event.SwipeUpCancel
            brokePreview = true
        }
        if (swipeDownPreviewShown) {
            swipeDownPreviewShown = false
            swipeDownArmed = false
            events += Event.SwipeDownCapCancel
            brokePreview = true
        }
        if (brokePreview && !leftStartKey) {
            previewCancelledInKey = true
            return
        }
        if (previewCancelledInKey && !leftStartKey) {
            return
        }
        val shouldStartGlide = netDist >= config.glideActivatePx ||
            (leftStartKey && netDist >= config.touchSlopPx * 1.25f)
        if (shouldStartGlide) {
            previewCancelledInKey = false
            appendPoint(x, y, tMs, force = true)
            mode = Mode.GLIDE
            events += Event.GlideStart
        }
    }

    private fun handleStandardMove(
        x: Float,
        y: Float,
        leftStartKey: Boolean,
        dx: Float,
        dyUp: Float,
        netDist: Float,
        effPathLen: Float,
        straightness: Float,
        events: MutableList<Event>,
    ) {
        val ratchetDeg = if (mode == Mode.CURSOR) config.ratchetCursorDeg else config.ratchetNormalDeg
        val ratchetPath = if (mode == Mode.CURSOR) config.ratchetCursorPathPx else config.ratchetNormalPathPx
        val ratchetMaxStr = if (mode == Mode.CURSOR) config.ratchetCursorMaxStraightness else config.ratchetNormalMaxStraightness
        if (ratchetEnabled && !suppressRatchet &&
            abs(signedTurnDeg) >= ratchetDeg &&
            effPathLen >= ratchetPath &&
            straightness <= ratchetMaxStr
        ) {
            if (swipePreviewShown) {
                swipePreviewShown = false
                swipeArmed = false
                events += Event.SwipeUpCancel
            }
            if (swipeDownPreviewShown) {
                swipeDownPreviewShown = false
                swipeDownArmed = false
                events += Event.SwipeDownCapCancel
            }
            mode = Mode.RATCHET
            ratchetAccumDeg = 0f
            events += Event.RatchetStart(if (signedTurnDeg > 0f) 1 else -1)
            return
        }

        if (mode == Mode.CURSOR) {
            if (activeCursorStepPx <= 0f) return
            while (cursorAnchorX - x >= activeCursorStepPx) {
                events += Event.CursorStep(-1)
                cursorAnchorX -= activeCursorStepPx
            }
            while (x - cursorAnchorX >= activeCursorStepPx) {
                events += Event.CursorStep(1)
                cursorAnchorX += activeCursorStepPx
            }
            return
        }

        val canCursor = !swipeArmed && !swipeDownArmed &&
            if (isSpaceKey) spaceCursorEnabled else lrGesture == HexLrGesture.CURSOR
        if (canCursor) {
            val actPx = if (isSpaceKey) config.spaceCursorActivatePx else config.cursorActivatePx
            val ratio = if (isSpaceKey) 1.0f else config.cursorHorizontalRatio
            if (abs(dx) >= actPx && abs(dx) > abs(dyUp) * ratio && absTurnDeg < config.cursorMaxTurnDeg) {
                if (swipePreviewShown) {
                    swipePreviewShown = false
                    swipeArmed = false
                    events += Event.SwipeUpCancel
                }
                if (swipeDownPreviewShown) {
                    swipeDownPreviewShown = false
                    swipeDownArmed = false
                    events += Event.SwipeDownCapCancel
                }
                mode = Mode.CURSOR
                cursorAnchorX = x
                events += Event.CursorStep(if (dx > 0f) 1 else -1)
                return
            }
        }

        if (!tapCancelled && swipeSymbolsEnabled && hasSwipeUp) {
            if (!swipePreviewShown && dyUp > config.swipeUpActivatePx && dyUp > abs(dx)) {
                if (swipeDownPreviewShown) {
                    swipeDownPreviewShown = false
                    swipeDownArmed = false
                    events += Event.SwipeDownCapCancel
                }
                swipePreviewShown = true
                swipeArmed = dyUp > config.swipeUpThresholdPx
                events += Event.SwipeUpPreview(swipeArmed)
                return
            }
            if (swipePreviewShown) {
                val armed = dyUp > config.swipeUpThresholdPx
                if (!armed && abs(dx) > tapMarginPx && abs(dx) > abs(dyUp)) {
                    swipePreviewShown = false
                    swipeArmed = false
                    tapCancelled = true
                    events += Event.SwipeUpCancel
                    events += Event.CancelTap
                    return
                }
                if (armed != swipeArmed) {
                    swipeArmed = armed
                    events += Event.SwipeUpPreview(armed)
                }
                return
            }
        }

        val dyDown = -dyUp
        val inSouthWindow = hasSwipeDownCap &&
            dyDown > 0f &&
            southAngleDeg(dx, dyDown) <= config.southMaxAngleDeg &&
            straightness >= config.southMinStraightness &&
            netDist <= config.southMaxDistPx

        if (!tapCancelled && hasSwipeDownCap) {
            if (inSouthWindow && dyDown >= config.swipeDownActivatePx) {
                val armed = netDist >= config.southMinDistPx
                if (!swipeDownPreviewShown || armed != swipeDownArmed) {
                    swipeDownPreviewShown = true
                    swipeDownArmed = armed
                    events += Event.SwipeDownCapPreview(armed)
                }
                return
            }
            if (swipeDownPreviewShown) {
                swipeDownPreviewShown = false
                swipeDownArmed = false
                events += Event.SwipeDownCapCancel
                if (!inSouthWindow && leftStartKey) {
                    tapCancelled = true
                    events += Event.CancelTap
                }
                return
            }
        }

        if (tapCancelled) return
        if (swipeSymbolsEnabled && hasSwipeUp && dyUp > 0f && dyUp >= abs(dx)) return
        if (inSouthWindow) return
        if (leftStartKey && netDist > tapMarginPx && dyUp < config.swipeUpThresholdPx * 0.5f) {
            tapCancelled = true
            events += Event.CancelTap
        }
    }

    private fun updateTurn(x: Float, y: Float): Float {
        val vx = x - turnAnchorX
        val vy = y - turnAnchorY
        val vLen = hypot(vx, vy)
        if (vLen < config.turnAnchorStepPx) return 0f

        anchorPathLen += vLen
        var deltaDeg = 0f
        if (hasPrevVec) {
            // 屏幕坐标 x→右、y→下：cross > 0 为顺时针 CW（+1），cross < 0 为逆时针 CCW（-1）
            val cross = prevVecX * vy - prevVecY * vx
            val dot = prevVecX * vx + prevVecY * vy
            val rawDeg = Math.toDegrees(atan2(cross.toDouble(), dot.toDouble())).toFloat()
            if (abs(rawDeg) <= config.maxTurnSpikeDeg) {
                deltaDeg = rawDeg
                signedTurnDeg += rawDeg
                absTurnDeg += abs(rawDeg)
            }
        }
        prevVecX = vx
        prevVecY = vy
        hasPrevVec = true
        turnAnchorX = x
        turnAnchorY = y
        return deltaDeg
    }

    private fun emitRatchetSteps(deltaDeg: Float): List<Event> {
        if (deltaDeg == 0f || config.ratchetStepDeg <= 0f) return emptyList()
        ratchetAccumDeg += deltaDeg
        val events = ArrayList<Event>(2)
        while (ratchetAccumDeg >= config.ratchetStepDeg) {
            events += Event.RatchetStep(1)
            ratchetAccumDeg -= config.ratchetStepDeg
        }
        while (ratchetAccumDeg <= -config.ratchetStepDeg) {
            events += Event.RatchetStep(-1)
            ratchetAccumDeg += config.ratchetStepDeg
        }
        return events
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

    private fun southAngleDeg(dx: Float, dyDown: Float): Float =
        Math.toDegrees(atan2(abs(dx).toDouble(), dyDown.toDouble())).toFloat()

    private fun horizAngleDeg(dx: Float, dy: Float): Float =
        Math.toDegrees(atan2(abs(dy).toDouble(), abs(dx).toDouble())).toFloat()
}
