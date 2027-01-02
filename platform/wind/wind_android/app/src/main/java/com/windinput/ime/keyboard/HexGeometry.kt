package com.windinput.ime.keyboard

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.hypot
import kotlin.math.min
import kotlin.math.sqrt

/**
 * 蜂巢布局（Hex 5·5）中单个六边形键位的几何描述。纯 JVM 数据结构，不依赖 Android 类。
 */
data class HexCell(
    val key: KeyDef,
    val row: Int,
    val col: Int,
    val cx: Float,
    val cy: Float,
    val rx: Float,
    val ry: Float,
    val bounds: TapHit.Rect,
)

/**
 * 蜂巢网格整屏排布结果。
 */
data class HexGrid(
    val cells: List<HexCell>,
    val totalHeight: Float,
    val rx: Float,
    val ry: Float,
)

/**
 * Typewise 风格竖屏六边形蜂巢几何（尖顶六边形、奇偶行半格交错、归一化椭圆 Voronoi 命中）。
 * 纯 JVM 实现，零 `android.*` 依赖，供视图排版与单测共用。
 */
object HexGeometry {

    const val COLS: Float = 5.5f

    /** 蜂巢网格有效宽度上限（dp）：防止折叠屏 / 平板 / 横屏下键帽按屏宽等比放大失控 */
    const val MAX_GRID_WIDTH_DP: Float = 420f

    /** 单键纵半轴上限（dp）：7 行蜂巢高度在宽屏下始终受控 */
    const val MAX_RY_DP: Float = 32f

    /** 保守加权 Voronoi 非法字母死键距离平方惩罚（中垂线向死键让边约 14.6%，键心 >70% 仍归死键） */
    const val DEFAULT_ILLEGAL_WEIGHT: Float = 1.8f

    /** 多字组码奇键残码时，Space / SwitchScheme 靠字母一侧让边惩罚（约让出 12% 共享边丝带） */
    const val DEFAULT_ODD_TAIL_BRAKE_WEIGHT: Float = 1.6f

    private val SQRT3: Float = sqrt(3f)
    private val SQRT3_OVER_2: Float = SQRT3 / 2f

    private const val FULL_WIDTH_DP = 360f
    private const val NARROW_WIDTH_DP = 290f
    private const val ASPECT_FULL = 0.76f
    private const val ASPECT_NARROW = 0.86f
    private const val STEP_Y_GAP_FACTOR = 0.85f
    private const val MAX_HEIGHT_SCALE_CLAMP = 1.15f
    private const val TAP_EPS = 1e-4f

    private data class Metrics(
        val originX: Float,
        val hexW: Float,
        val rx: Float,
        val ry: Float,
        val stepX: Float,
        val stepY: Float,
    )

    private fun metrics(
        widthPx: Float,
        density: Float,
        edgePadPx: Float,
        gapPx: Float,
        heightScale: Float,
        refWidthPx: Float = widthPx,
    ): Metrics {
        val usableW = (widthPx - 2f * edgePadPx).coerceAtLeast(0f)
        val scaleDensity = if (density > 0f) density else 1f
        val effectiveW = min(usableW, MAX_GRID_WIDTH_DP * scaleDensity)
        val originX = edgePadPx + (usableW - effectiveW) / 2f
        val hexW = ((effectiveW - gapPx * (COLS - 1f)) / COLS).coerceAtLeast(0f)
        val rx = hexW / SQRT3

        val refW = maxOf(widthPx, refWidthPx)
        val usableRefW = (refW - 2f * edgePadPx).coerceAtLeast(0f)
        val effectiveRefW = min(usableRefW, MAX_GRID_WIDTH_DP * scaleDensity)
        val hexWRef = ((effectiveRefW - gapPx * (COLS - 1f)) / COLS).coerceAtLeast(0f)
        val rxRef = hexWRef / SQRT3
        val widthDp = if (density > 0f) refW / density else refW
        val t = ((widthDp - NARROW_WIDTH_DP) / (FULL_WIDTH_DP - NARROW_WIDTH_DP)).coerceIn(0f, 1f)
        val aspect = ASPECT_NARROW + (ASPECT_FULL - ASPECT_NARROW) * t
        val safeHeightScale = heightScale.coerceAtLeast(0f)
        val ryRaw = rxRef * aspect * safeHeightScale
        val maxRy = MAX_RY_DP * scaleDensity * safeHeightScale.coerceAtMost(MAX_HEIGHT_SCALE_CLAMP)
        val ry = min(ryRaw, maxRy)
        val stepX = hexW + gapPx
        val stepY = ry * 1.5f + gapPx * STEP_Y_GAP_FACTOR
        return Metrics(originX = originX, hexW = hexW, rx = rx, ry = ry, stepX = stepX, stepY = stepY)
    }

    /**
     * 左手单手模式镜像右墙控制列，同时严格保持字母、数字与标点从左到右的顺序：
     * - 非底行：将行尾连续控制键反转并移至行首（如 `[s,f,h,k,空格]` → `[空格,s,f,h,k]`，
     *   `[x,v,n,虎/自,中英]` → `[中英,虎/自,x,v,n]`）；
     * - 底行：将行首/行尾控制键对调反转，中间字符键保序（如 `[123,⇧,,,.,换行]` → `[换行,,,.,⇧,123]`，
     *   数字层 `[返回,¥,?,!,换行]` → `[换行,¥,?,!,返回]`，保持 `返回` 与 `123` 同在 `R6C4`）。
     */
    fun mirrorRowsForLeftHand(rows: List<List<KeyDef>>): List<List<KeyDef>> {
        if (rows.isEmpty()) return rows
        return rows.mapIndexed { rowIndex, row ->
            if (row.isEmpty()) {
                row
            } else if (rowIndex == rows.lastIndex) {
                val leadEnd = row.indexOfFirst { !isControlKey(it) }.let { if (it < 0) row.size else it }
                val trailStart = row.indexOfLast { !isControlKey(it) } + 1
                when {
                    leadEnd == 0 && trailStart == row.size -> row
                    leadEnd >= trailStart -> row.reversed()
                    else -> {
                        val leading = row.subList(0, leadEnd)
                        val middle = row.subList(leadEnd, trailStart)
                        val trailing = row.subList(trailStart, row.size)
                        trailing.reversed() + middle + leading.reversed()
                    }
                }
            } else {
                val trailStart = row.indexOfLast { !isControlKey(it) } + 1
                if (trailStart >= row.size) {
                    row
                } else {
                    row.subList(trailStart, row.size).reversed() + row.subList(0, trailStart)
                }
            }
        }
    }

    private fun isControlKey(key: KeyDef): Boolean = when (key.action) {
        KeyAction.Space,
        KeyAction.Backspace,
        KeyAction.Enter,
        KeyAction.SwitchLang,
        KeyAction.SwitchScheme,
        KeyAction.SymbolPage,
        KeyAction.Shift,
        KeyAction.SwitchSymbols,
        KeyAction.NumberPad,
        -> true
        else -> false
    }

    /** 计算 [rowCount] 行蜂巢键盘所需的总像素高度（含顶部与底部留白）。[refWidthPx] 用于单手模式锁定行高。 */
    fun measureHeightPx(
        widthPx: Float,
        rowCount: Int,
        density: Float,
        edgePadPx: Float,
        padTopPx: Float,
        padBottomPx: Float,
        gapPx: Float,
        heightScale: Float = 1f,
        refWidthPx: Float = widthPx,
    ): Int {
        if (rowCount <= 0) return 0
        val m = metrics(widthPx, density, edgePadPx, gapPx, heightScale, refWidthPx)
        val contentHeight = padTopPx + 2f * m.ry + (rowCount - 1) * m.stepY
        return ceil(contentHeight + padBottomPx).toInt().coerceAtLeast(0)
    }

    /** 按尖顶六边形网格排布所有行，返回展开后的 [HexGrid]。[refWidthPx] 用于单手模式锁定行高。 */
    fun layout(
        rows: List<List<KeyDef>>,
        widthPx: Float,
        density: Float,
        edgePadPx: Float,
        padTopPx: Float,
        gapPx: Float,
        heightScale: Float = 1f,
        refWidthPx: Float = widthPx,
    ): HexGrid {
        val m = metrics(widthPx, density, edgePadPx, gapPx, heightScale, refWidthPx)
        if (rows.isEmpty()) return HexGrid(emptyList(), 0f, m.rx, m.ry)

        val cells = ArrayList<HexCell>(rows.sumOf { it.size })
        val halfW = m.hexW / 2f
        for ((rowIndex, row) in rows.withIndex()) {
            val rowOffset = (rowIndex % 2) * 0.5f * m.stepX
            val cy = padTopPx + m.ry + rowIndex * m.stepY
            for ((colIndex, key) in row.withIndex()) {
                if (key.action == KeyAction.Spacer) continue
                val cx = m.originX + halfW + rowOffset + colIndex * m.stepX
                val bounds = TapHit.Rect(cx - halfW, cy - m.ry, cx + halfW, cy + m.ry)
                cells += HexCell(
                    key = key,
                    row = rowIndex,
                    col = colIndex,
                    cx = cx,
                    cy = cy,
                    rx = m.rx,
                    ry = m.ry,
                    bounds = bounds,
                )
            }
        }
        val totalHeight = padTopPx + 2f * m.ry + (rows.size - 1) * m.stepY
        return HexGrid(cells = cells, totalHeight = totalHeight, rx = m.rx, ry = m.ry)
    }

    /**
     * 尖顶六边形 6 个顶点坐标（12 个 float：`x0, y0 .. x5, y5`），
     * 角度依次为 `-30°, 30°, 90°, 150°, 210°, 270°`。
     */
    fun hexVertices(cx: Float, cy: Float, rx: Float, ry: Float): FloatArray {
        val dx = rx * SQRT3_OVER_2
        val dyHalf = ry * 0.5f
        return floatArrayOf(
            cx + dx, cy - dyHalf,
            cx + dx, cy + dyHalf,
            cx, cy + ry,
            cx - dx, cy + dyHalf,
            cx - dx, cy - dyHalf,
            cx, cy - ry,
        )
    }

    /**
     * 判断当前是否应启用多字组码奇键残码防误触刹车（方案无关，兼顾虎码与魔虎自然码）。
     * 单字一简（如 `a + Space`）、英文态与 `SlotFocus` 补码态一律不触发。
     */
    fun isOddTailBrakeActive(
        composing: Boolean,
        englishMode: Boolean,
        inSlotFocus: Boolean,
        preedit: String,
        preeditSegmentDisplays: List<String>,
        nextKeyLegalMask: Int,
    ): Boolean {
        if (!composing || englishMode || inSlotFocus) return false
        val lastSeg = preeditSegmentDisplays.asReversed().firstOrNull { it.isNotBlank() }?.trim()
        if (preeditSegmentDisplays.count { it.isNotBlank() } >= 2 && lastSeg != null && lastSeg.length == 1 && lastSeg[0] in 'a'..'z') {
            return true
        }
        if (nextKeyLegalMask != 0 && preedit.count { it in 'a'..'z' } >= 3) {
            return true
        }
        return false
    }

    /**
     * 归一化椭圆 Voronoi 最近中心判定：`((x - effCx) / rx)^2 + ((y - effCy) / ry)^2`。
     *
     * - 当 [letterOffsetsPx] 非空（长度 >= 52）时，对小写字母键 `'a'..'z'` 施加亚感知隐形中心偏移
     *   （再钳制到 `<= maxCalibRadiusRatio * min(rx, ry)`），视觉键帽保持 100% 静止；
     * - 当 [legalMask] 非 `0` 时，非法小写字母死键距离平方乘以 [illegalWeight]；
     * - 当 [oddTailBrake] 为 `true` 时，[KeyAction.Space] 与 [KeyAction.SwitchScheme] 距离平方乘以
     *   [oddTailBrakeWeight]。
     */
    fun nearestHex(
        cells: List<HexCell>,
        x: Float,
        y: Float,
        legalMask: Int = 0,
        illegalWeight: Float = DEFAULT_ILLEGAL_WEIGHT,
        oddTailBrake: Boolean = false,
        oddTailBrakeWeight: Float = DEFAULT_ODD_TAIL_BRAKE_WEIGHT,
        letterOffsetsPx: FloatArray? = null,
        maxCalibRadiusRatio: Float = TouchCentroidCalibrator.MAX_CELL_RADIUS_RATIO,
    ): Int {
        var best = -1
        var bestDist = Float.POSITIVE_INFINITY
        val hasOffsets = letterOffsetsPx != null && letterOffsetsPx.size >= TouchCentroidCalibrator.OFFSETS_ARRAY_SIZE
        for ((i, cell) in cells.withIndex()) {
            if (cell.rx <= 0f || cell.ry <= 0f) continue
            var effCx = cell.cx
            var effCy = cell.cy
            val ch = (cell.key.action as? KeyAction.Text)?.char
            val isLowerLetter = ch != null && ch in 'a'..'z'
            if (hasOffsets && isLowerLetter) {
                val idx = (ch - 'a') * 2
                var ox = letterOffsetsPx[idx]
                var oy = letterOffsetsPx[idx + 1]
                if (ox.isFinite() && oy.isFinite() && (ox != 0f || oy != 0f)) {
                    val maxR = min(cell.rx, cell.ry) * maxCalibRadiusRatio
                    val mag = hypot(ox, oy)
                    if (mag > maxR && mag > 0f) {
                        val scale = maxR / mag
                        ox *= scale
                        oy *= scale
                    }
                    effCx += ox
                    effCy += oy
                }
            }
            val nx = (x - effCx) / cell.rx
            val ny = (y - effCy) / cell.ry
            var d = nx * nx + ny * ny
            if (legalMask != 0 && isLowerLetter && (legalMask and (1 shl (ch - 'a'))) == 0) {
                d *= illegalWeight
            }
            if (oddTailBrake && (cell.key.action == KeyAction.Space || cell.key.action == KeyAction.SwitchScheme)) {
                d *= oddTailBrakeWeight
            }
            if (d < bestDist) {
                bestDist = d
                best = i
            }
        }
        return best
    }

    /**
     * 判断触点 `(x, y)` 是否仍在 [cell] 外扩 [marginPx] 的尖顶六边形点按容差区内。
     */
    fun withinTapZone(cell: HexCell, x: Float, y: Float, marginPx: Float): Boolean {
        val hw = cell.rx * SQRT3_OVER_2 + marginPx
        val hh = cell.ry + marginPx
        if (hw <= 0f || hh <= 0f) return false
        val dx = abs(x - cell.cx)
        val dy = abs(y - cell.cy)
        return dx <= hw + TAP_EPS &&
            dy <= hh + TAP_EPS &&
            (dx / hw) * 0.5f + (dy / hh) <= 1f + TAP_EPS
    }
}
