package com.windinput.ime.keyboard

import kotlin.math.hypot
import kotlin.math.min

/**
 * 蜂巢握姿分类：三种握姿各自独立维护 26 字母键的落点偏移。
 * 纯 JVM 枚举，零 `android.*` 依赖。
 */
enum class GripPosture(val id: String) {
    FULL("full"),
    ONE_HAND_LEFT("left"),
    ONE_HAND_RIGHT("right");

    companion object {
        fun fromOneHandMode(mode: String?): GripPosture = when (mode) {
            "left" -> ONE_HAND_LEFT
            "right" -> ONE_HAND_RIGHT
            else -> FULL
        }
    }
}

/**
 * 蜂巢（Hex 5·5）大拇指落点亚感知自校准器（纯 JVM，零 `android.*` 依赖）。
 *
 * 采用「延迟确认」防误触污染模型：
 * - [stageTap] 在每次小写字母点按抬手时暂存偏差（若已有同握姿未超龄待确认样本则先提交进慢 EMA）；
 * - 只有下一拍为非退格确认动作（[confirmPending]）时才真正写入 EMA；
 * - 任何退格/删除/取消/离场动作调用 [discardPending]，绝不污染隐形中心。
 */
class TouchCentroidCalibrator {

    companion object {
        const val CONFIG_KEY = "ui.android.hex_touch_calibration"
        const val PREFS_NAME = "hex_touch_calibration"
        const val PREFS_DATA_KEY = "v1_data"
        const val PREFS_RESET_EPOCH_KEY = "reset_epoch"
        const val EMA_ALPHA = 0.04f
        const val MIN_SAMPLES = 8
        const val OUTLIER_RADIUS_RATIO = 0.45f
        const val MAX_OFFSET_DP = 2.5f
        const val MAX_CELL_RADIUS_RATIO = 0.12f
        const val MAX_PENDING_AGE_MS = 10_000L
        const val FLUSH_EVERY_UPDATES = 16
        const val OFFSETS_ARRAY_SIZE = 52

        private const val FORMAT_VERSION = "v1"
        private const val LETTER_COUNT = 26
    }

    private class PostureTable {
        val dxDp = FloatArray(LETTER_COUNT)
        val dyDp = FloatArray(LETTER_COUNT)
        val samples = IntArray(LETTER_COUNT)

        fun clear() {
            dxDp.fill(0f)
            dyDp.fill(0f)
            samples.fill(0)
        }
    }

    private val tables = Array(GripPosture.entries.size) { PostureTable() }

    private var pendingActive = false
    private var pendingPosture = GripPosture.FULL
    private var pendingIndex = 0
    private var pendingDxDp = 0f
    private var pendingDyDp = 0f
    private var pendingTimeMs = 0L

    var enabled: Boolean = true
        set(value) {
            if (field == value) return
            field = value
            if (!value) discardPending()
        }

    var dirty: Boolean = false
        private set

    var updatesSinceFlush: Int = 0
        private set

    val hasPending: Boolean
        get() = pendingActive

    fun markFlushed() {
        dirty = false
        updatesSinceFlush = 0
    }

    /**
     * 暂存一次小写字母 Hex 点按落点偏差。
     * 若存在同握姿且未超龄的上一拍待确认样本，会先将其提交进 EMA。
     */
    fun stageTap(
        posture: GripPosture,
        ch: Char,
        touchX: Float,
        touchY: Float,
        cellCx: Float,
        cellCy: Float,
        cellRx: Float,
        cellRy: Float,
        density: Float,
        nowMs: Long,
    ) {
        if (pendingActive) {
            val age = nowMs - pendingTimeMs
            if (enabled && pendingPosture == posture && age in 0L..MAX_PENDING_AGE_MS) {
                commitPendingEma()
            }
            pendingActive = false
        }
        if (!enabled || ch !in 'a'..'z' || density <= 0f || cellRx <= 0f || cellRy <= 0f) return

        val dxDp = (touchX - cellCx) / density
        val dyDp = (touchY - cellCy) / density
        val minRadiusDp = min(cellRx, cellRy) / density
        if (!dxDp.isFinite() || !dyDp.isFinite() || !minRadiusDp.isFinite() || minRadiusDp <= 0f) return
        if (hypot(dxDp, dyDp) > OUTLIER_RADIUS_RATIO * minRadiusDp) return

        pendingActive = true
        pendingPosture = posture
        pendingIndex = ch - 'a'
        pendingDxDp = dxDp
        pendingDyDp = dyDp
        pendingTimeMs = nowMs
    }

    /** 由下一非退格确认动作调用，将未超龄的待确认样本提交进 EMA。 */
    fun confirmPending(nowMs: Long): Boolean {
        if (!pendingActive) return false
        val age = nowMs - pendingTimeMs
        val committed = enabled && age in 0L..MAX_PENDING_AGE_MS
        if (committed) {
            commitPendingEma()
        }
        pendingActive = false
        return committed
    }

    /** 由退格、删除、取消、切层、切握姿、离场或关闭开关调用，直接丢弃待确认样本。 */
    fun discardPending() {
        pendingActive = false
    }

    /** 将指定握姿已达最小样本门槛的字母偏移（px）填入复用数组 [out]（至少 52 个 float）。 */
    fun fillOffsetsPx(posture: GripPosture, density: Float, out: FloatArray) {
        require(out.size >= OFFSETS_ARRAY_SIZE) { "out must have size >= $OFFSETS_ARRAY_SIZE" }
        if (!enabled || density <= 0f || !density.isFinite()) {
            out.fill(0f, 0, OFFSETS_ARRAY_SIZE)
            return
        }
        val table = tables[posture.ordinal]
        for (i in 0 until LETTER_COUNT) {
            if (table.samples[i] >= MIN_SAMPLES) {
                out[i * 2] = table.dxDp[i] * density
                out[i * 2 + 1] = table.dyDp[i] * density
            } else {
                out[i * 2] = 0f
                out[i * 2 + 1] = 0f
            }
        }
    }

    fun sampleCount(posture: GripPosture, ch: Char): Int =
        if (ch in 'a'..'z') tables[posture.ordinal].samples[ch - 'a'] else 0

    fun offsetDp(posture: GripPosture, ch: Char): Pair<Float, Float> {
        if (ch !in 'a'..'z') return 0f to 0f
        val table = tables[posture.ordinal]
        val i = ch - 'a'
        return table.dxDp[i] to table.dyDp[i]
    }

    fun encode(): String {
        val sb = StringBuilder()
        sb.append(FORMAT_VERSION)
        for (posture in GripPosture.entries) {
            val table = tables[posture.ordinal]
            var sectionStarted = false
            for (i in 0 until LETTER_COUNT) {
                val count = table.samples[i]
                val dx = table.dxDp[i]
                val dy = table.dyDp[i]
                if (count <= 0 || !dx.isFinite() || !dy.isFinite()) continue
                if (!sectionStarted) {
                    sb.append('|').append(posture.id).append(':')
                    sectionStarted = true
                } else {
                    sb.append(';')
                }
                val ch = ('a'.code + i).toChar()
                sb.append(ch).append(',').append(dx).append(',').append(dy).append(',').append(count)
            }
        }
        return sb.toString()
    }

    fun decode(raw: String?) {
        clearAll()
        if (raw.isNullOrBlank()) return
        val sections = raw.split('|')
        if (sections.isEmpty() || sections[0] != FORMAT_VERSION) return
        val postureById = GripPosture.entries.associateBy { it.id }
        for (sIdx in 1 until sections.size) {
            val section = sections[sIdx]
            val colon = section.indexOf(':')
            if (colon <= 0) continue
            val posture = postureById[section.substring(0, colon)] ?: continue
            val table = tables[posture.ordinal]
            val entries = section.substring(colon + 1).split(';')
            for (entry in entries) {
                if (entry.isEmpty()) continue
                val parts = entry.split(',')
                if (parts.size != 4 || parts[0].length != 1) continue
                val ch = parts[0][0]
                if (ch !in 'a'..'z') continue
                val rawDx = parts[1].toFloatOrNull() ?: continue
                val rawDy = parts[2].toFloatOrNull() ?: continue
                val count = parts[3].toIntOrNull() ?: continue
                if (!rawDx.isFinite() || !rawDy.isFinite() || count <= 0) continue
                var dx = rawDx
                var dy = rawDy
                val mag = hypot(dx, dy)
                if (mag > MAX_OFFSET_DP && mag > 0f) {
                    val scale = MAX_OFFSET_DP / mag
                    dx *= scale
                    dy *= scale
                }
                val i = ch - 'a'
                table.dxDp[i] = dx
                table.dyDp[i] = dy
                table.samples[i] = count
            }
        }
        dirty = false
        updatesSinceFlush = 0
    }

    fun clearAll() {
        for (table in tables) table.clear()
        pendingActive = false
        dirty = false
        updatesSinceFlush = 0
    }

    private fun commitPendingEma() {
        val table = tables[pendingPosture.ordinal]
        val i = pendingIndex
        var nx = table.dxDp[i] * (1f - EMA_ALPHA) + pendingDxDp * EMA_ALPHA
        var ny = table.dyDp[i] * (1f - EMA_ALPHA) + pendingDyDp * EMA_ALPHA
        val mag = hypot(nx, ny)
        if (mag > MAX_OFFSET_DP && mag > 0f) {
            val scale = MAX_OFFSET_DP / mag
            nx *= scale
            ny *= scale
        }
        table.dxDp[i] = nx
        table.dyDp[i] = ny
        if (table.samples[i] < Int.MAX_VALUE) {
            table.samples[i] = table.samples[i] + 1
        }
        dirty = true
        updatesSinceFlush++
    }
}
