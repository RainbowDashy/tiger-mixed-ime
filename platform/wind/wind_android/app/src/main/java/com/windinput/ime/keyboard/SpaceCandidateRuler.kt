package com.windinput.ime.keyboard

import kotlin.math.abs

/**
 * 全局统一「空格按真实键帽刻度滑选」纯 JVM 状态机（零 `android.*` 依赖）。
 *
 * 依据当前行真实键帽水平区间（Hex `hexCells` 同行 / QWERTY 底行 `keyBounds`）动态抽取最多 5 个槽位，
 * 天然适配 Hex 左右手镜像与 QWERTY `split`/`sym`/`merge` 3 种底行变体，不硬编码键名或固定 5 格。
 */
class SpaceCandidateRuler {

    enum class Phase { INACTIVE, ARMED, ACTIVE, CANCELLED }

    enum class Direction { LEFT, RIGHT }

    data class KeySpan(
        val keyIndex: Int,
        val left: Float,
        val right: Float,
        val isSpace: Boolean = false,
    ) {
        val center: Float get() = (left + right) * 0.5f
    }

    data class Slot(
        val candidateIndex: Int,
        val keyIndex: Int,
        val left: Float,
        val right: Float,
        val isSpace: Boolean,
    )

    sealed interface Event {
        data class Activated(val slotIndex: Int) : Event
        data class SlotChanged(val slotIndex: Int) : Event
        data object HitBoundary : Event
        data class CancelStateChanged(val cancelled: Boolean) : Event
        data class Committed(val slotIndex: Int) : Event
        data object Cancelled : Event
    }

    var phase: Phase = Phase.INACTIVE
        private set

    var activeSlotIndex: Int = 0
        private set

    var direction: Direction = Direction.RIGHT
        private set

    var slots: List<Slot> = emptyList()
        private set

    val isActiveOrCancelled: Boolean
        get() = phase == Phase.ACTIVE || phase == Phase.CANCELLED

    private var downX = 0f
    private var downY = 0f
    private var rowBottom = 0f
    private var viewHeight = 0f
    private var density = 1f
    private var activatePx = ACTIVATE_DP
    private var hysteresisPx = HYSTERESIS_DP
    private var cancelBelowRowPx = CANCEL_BELOW_ROW_DP
    private var cancelBelowViewPx = CANCEL_BELOW_VIEW_DP

    /** 边界触感防抖：仅在初次撞击末端可用候选或初次进入取消区时发射一次 */
    private var boundaryHitAtEnd = false
    private var boundaryHitAtCancel = false

    fun onDown(
        x: Float,
        y: Float,
        rowKeys: List<KeySpan>,
        direction: Direction,
        candidateCount: Int,
        rowBottom: Float,
        viewHeight: Float,
        density: Float,
    ): Boolean {
        reset()
        if (candidateCount <= 0 || rowKeys.isEmpty()) return false
        val built = extractSlots(rowKeys, direction, candidateCount)
        if (built.size <= 1) return false
        val safeDensity = density.coerceAtLeast(0.5f)
        this.slots = built
        this.direction = direction
        this.downX = x
        this.downY = y
        this.rowBottom = rowBottom
        this.viewHeight = viewHeight
        this.density = safeDensity
        this.activatePx = ACTIVATE_DP * safeDensity
        this.hysteresisPx = HYSTERESIS_DP * safeDensity
        this.cancelBelowRowPx = CANCEL_BELOW_ROW_DP * safeDensity
        this.cancelBelowViewPx = CANCEL_BELOW_VIEW_DP * safeDensity
        this.activeSlotIndex = 0
        this.phase = Phase.ARMED
        return true
    }

    fun onMove(x: Float, y: Float): List<Event> {
        if (phase == Phase.INACTIVE || slots.isEmpty()) return emptyList()
        val dx = x - downX
        val dy = y - downY
        val signedDx = if (direction == Direction.LEFT) -dx else dx
        val out = ArrayList<Event>(3)

        if (phase == Phase.ARMED) {
            val enteredNeighbor = isInsideFirstNeighbor(x) && abs(dx) > abs(dy) && !isInCancelZone(y)
            val crossedThreshold = signedDx >= activatePx && abs(dx) > abs(dy)
            if (!enteredNeighbor && !crossedThreshold) {
                return emptyList()
            }
            phase = Phase.ACTIVE
            val target = resolveSlotIndex(x, currentSlot = 0)
            activeSlotIndex = target
            out += Event.Activated(target)
            if (target == slots.lastIndex && target > 0) {
                boundaryHitAtEnd = true
                out += Event.HitBoundary
            }
            return out
        }

        val shouldCancel = isInCancelZone(y)
        if (shouldCancel) {
            if (phase != Phase.CANCELLED) {
                phase = Phase.CANCELLED
                out += Event.CancelStateChanged(cancelled = true)
                if (!boundaryHitAtCancel) {
                    boundaryHitAtCancel = true
                    out += Event.HitBoundary
                }
            }
            return out
        }

        if (phase == Phase.CANCELLED) {
            phase = Phase.ACTIVE
            boundaryHitAtCancel = false
            out += Event.CancelStateChanged(cancelled = false)
        }

        val prev = activeSlotIndex
        val next = resolveSlotIndex(x, currentSlot = prev)
        if (next != prev) {
            activeSlotIndex = next
            out += Event.SlotChanged(next)
            if (next == slots.lastIndex && next > 0) {
                if (!boundaryHitAtEnd) {
                    boundaryHitAtEnd = true
                    out += Event.HitBoundary
                }
            } else {
                boundaryHitAtEnd = false
            }
        } else if (next == slots.lastIndex && next > 0 && isBeyondLastEdge(x)) {
            if (!boundaryHitAtEnd) {
                boundaryHitAtEnd = true
                out += Event.HitBoundary
            }
        } else if (next < slots.lastIndex) {
            boundaryHitAtEnd = false
        }
        return out
    }

    fun onUp(): List<Event> {
        val currentPhase = phase
        val chosen = activeSlotIndex
        val hadSlots = slots.isNotEmpty()
        reset()
        if (!hadSlots) return emptyList()
        return when (currentPhase) {
            Phase.ACTIVE -> listOf(Event.Committed(chosen))
            Phase.CANCELLED -> listOf(Event.Cancelled)
            Phase.ARMED, Phase.INACTIVE -> emptyList()
        }
    }

    /** `ARMED` 期间候选数量变化（如 Stage-2 缩容/清零）：安全截断槽位或复位退出 */
    fun truncateSlots(candidateCount: Int): Boolean {
        if (phase != Phase.ARMED) return phase != Phase.INACTIVE
        val maxCount = minOf(MAX_SLOTS, candidateCount)
        if (maxCount <= 1) {
            reset()
            return false
        }
        if (slots.size > maxCount) {
            slots = slots.take(maxCount)
        }
        return true
    }

    fun reset() {
        phase = Phase.INACTIVE
        activeSlotIndex = 0
        slots = emptyList()
        boundaryHitAtEnd = false
        boundaryHitAtCancel = false
    }

    private fun isInCancelZone(y: Float): Boolean =
        y > rowBottom + cancelBelowRowPx || (viewHeight > 0f && y > viewHeight + cancelBelowViewPx)

    private fun isInsideFirstNeighbor(x: Float): Boolean {
        val first = slots.getOrNull(1) ?: return false
        return x >= first.left && x <= first.right
    }

    private fun isBeyondLastEdge(x: Float): Boolean {
        val last = slots.lastOrNull() ?: return false
        return if (direction == Direction.LEFT) {
            x <= last.left
        } else {
            x >= last.right
        }
    }

    /**
     * 基于真实键帽边界 + `3dp` 滞回解析目标槽位：
     * - 往远端（槽位序号增大）需跨过当前槽远端边界 + `hysteresisPx`；
     * - 往空格端（槽位序号减小）需回拉跨过当前槽近端边界 - `hysteresisPx`；
     * - 这样在键缝附近微抖绝不会在相邻两个候选间反复跳变。
     */
    private fun resolveSlotIndex(x: Float, currentSlot: Int): Int {
        if (slots.size <= 1) return 0
        var idx = currentSlot.coerceIn(0, slots.lastIndex)
        if (direction == Direction.LEFT) {
            while (idx < slots.lastIndex && x < slots[idx + 1].right - hysteresisPx) {
                idx++
            }
            while (idx > 0 && x > slots[idx].right + hysteresisPx) {
                idx--
            }
        } else {
            while (idx < slots.lastIndex && x > slots[idx + 1].left + hysteresisPx) {
                idx++
            }
            while (idx > 0 && x < slots[idx].left - hysteresisPx) {
                idx--
            }
        }
        return idx
    }

    companion object {
        const val MAX_SLOTS = 5
        const val ACTIVATE_DP = 14f
        const val HYSTERESIS_DP = 3f
        const val CANCEL_BELOW_ROW_DP = 52f
        const val CANCEL_BELOW_VIEW_DP = 4f

        /**
         * 选词滑动方向：
         * - 单手右（Hex/QWERTY）& Hex 双手 → 向左
         * - 单手左（Hex/QWERTY）& QWERTY 双手 → 向右
         */
        fun resolveDirection(isHex: Boolean, oneHandMode: String): Direction = when {
            oneHandMode == OneHandStrip.RIGHT -> Direction.LEFT
            oneHandMode == OneHandStrip.LEFT -> Direction.RIGHT
            isHex -> Direction.LEFT
            else -> Direction.RIGHT
        }

        /** 从当前行真实键帽水平区间抽取空格（slot 0）与向选词方向相邻键帽（上限 [MAX_SLOTS] 与 [candidateCount]） */
        fun extractSlots(
            rowKeys: List<KeySpan>,
            direction: Direction,
            candidateCount: Int,
        ): List<Slot> {
            val maxCount = minOf(MAX_SLOTS, candidateCount)
            if (maxCount <= 0 || rowKeys.isEmpty()) return emptyList()
            val sorted = rowKeys.sortedBy { it.center }
            val spacePos = sorted.indexOfFirst { it.isSpace }
            if (spacePos < 0) return emptyList()

            val out = ArrayList<Slot>(maxCount)
            val spaceKey = sorted[spacePos]
            out += Slot(
                candidateIndex = 0,
                keyIndex = spaceKey.keyIndex,
                left = spaceKey.left,
                right = spaceKey.right,
                isSpace = true,
            )
            val step = if (direction == Direction.LEFT) -1 else 1
            var pos = spacePos + step
            while (pos in sorted.indices && out.size < maxCount) {
                val neighbor = sorted[pos]
                out += Slot(
                    candidateIndex = out.size,
                    keyIndex = neighbor.keyIndex,
                    left = neighbor.left,
                    right = neighbor.right,
                    isSpace = false,
                )
                pos += step
            }
            return out
        }

        /** 圆序号徽标（`①`–`⑤`） */
        fun circledBadge(index: Int): String = when (index) {
            0 -> "①"
            1 -> "②"
            2 -> "③"
            3 -> "④"
            4 -> "⑤"
            else -> (index + 1).toString()
        }
    }
}
