package com.windinput.ime.keyboard

import kotlin.math.abs
import kotlin.math.ceil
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
    ): Metrics {
        val usableW = (widthPx - 2f * edgePadPx).coerceAtLeast(0f)
        val scaleDensity = if (density > 0f) density else 1f
        val effectiveW = min(usableW, MAX_GRID_WIDTH_DP * scaleDensity)
        val originX = edgePadPx + (usableW - effectiveW) / 2f
        val hexW = ((effectiveW - gapPx * (COLS - 1f)) / COLS).coerceAtLeast(0f)
        val rx = hexW / SQRT3
        val widthDp = if (density > 0f) widthPx / density else widthPx
        val t = ((widthDp - NARROW_WIDTH_DP) / (FULL_WIDTH_DP - NARROW_WIDTH_DP)).coerceIn(0f, 1f)
        val aspect = ASPECT_NARROW + (ASPECT_FULL - ASPECT_NARROW) * t
        val safeHeightScale = heightScale.coerceAtLeast(0f)
        val ryRaw = rx * aspect * safeHeightScale
        val maxRy = MAX_RY_DP * scaleDensity * safeHeightScale.coerceAtMost(MAX_HEIGHT_SCALE_CLAMP)
        val ry = min(ryRaw, maxRy)
        val stepX = hexW + gapPx
        val stepY = ry * 1.5f + gapPx * STEP_Y_GAP_FACTOR
        return Metrics(originX = originX, hexW = hexW, rx = rx, ry = ry, stepX = stepX, stepY = stepY)
    }

    /** 计算 [rowCount] 行蜂巢键盘所需的总像素高度（含顶部与底部留白）。 */
    fun measureHeightPx(
        widthPx: Float,
        rowCount: Int,
        density: Float,
        edgePadPx: Float,
        padTopPx: Float,
        padBottomPx: Float,
        gapPx: Float,
        heightScale: Float = 1f,
    ): Int {
        if (rowCount <= 0) return 0
        val m = metrics(widthPx, density, edgePadPx, gapPx, heightScale)
        val contentHeight = padTopPx + 2f * m.ry + (rowCount - 1) * m.stepY
        return ceil(contentHeight + padBottomPx).toInt().coerceAtLeast(0)
    }

    /** 按尖顶六边形网格排布所有行，返回展开后的 [HexGrid]。 */
    fun layout(
        rows: List<List<KeyDef>>,
        widthPx: Float,
        density: Float,
        edgePadPx: Float,
        padTopPx: Float,
        gapPx: Float,
        heightScale: Float = 1f,
    ): HexGrid {
        val m = metrics(widthPx, density, edgePadPx, gapPx, heightScale)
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
     * 精确归一化椭圆 Voronoi 最近中心判定：`((x - cx) / rx)^2 + ((y - cy) / ry)^2`。
     * 等距取靠前项；空列表返回 `-1`。
     */
    fun nearestHex(cells: List<HexCell>, x: Float, y: Float): Int {
        var best = -1
        var bestDist = Float.POSITIVE_INFINITY
        for ((i, cell) in cells.withIndex()) {
            if (cell.rx <= 0f || cell.ry <= 0f) continue
            val nx = (x - cell.cx) / cell.rx
            val ny = (y - cell.cy) / cell.ry
            val d = nx * nx + ny * ny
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

/**
 * 蜂巢布局全局左右滑手势状态机（纯 JVM）：
 * - 左滑锁定 [Direction.LEFT]：触发首次 [Event.Delete]，之后每继续左移 [stepPx] 连续触发一次 [Event.Delete]。
 * - 右滑锁定 [Direction.RIGHT]：单次触发 [Event.Restore]，不重复。
 */
class HexSwipeMachine(
    val activatePx: Float,
    val stepPx: Float,
    val horizontalRatio: Float = 1.35f,
) {
    sealed interface Event {
        data object Delete : Event
        data object Restore : Event
    }

    enum class Direction { NONE, LEFT, RIGHT }

    private var down = false
    private var downX = 0f
    private var downY = 0f
    private var deleteAnchorX = 0f

    var direction: Direction = Direction.NONE
        private set

    val isActive: Boolean
        get() = direction != Direction.NONE

    fun onDown(x: Float, y: Float) {
        down = true
        downX = x
        downY = y
        deleteAnchorX = x
        direction = Direction.NONE
    }

    fun onMove(x: Float, y: Float): List<Event> {
        if (!down) return emptyList()
        return when (direction) {
            Direction.NONE -> {
                val dx = x - downX
                val dy = y - downY
                val adx = abs(dx)
                val ady = abs(dy)
                if (adx >= activatePx && adx > ady * horizontalRatio) {
                    if (dx < 0f) {
                        direction = Direction.LEFT
                        deleteAnchorX = x
                        listOf(Event.Delete)
                    } else {
                        direction = Direction.RIGHT
                        listOf(Event.Restore)
                    }
                } else {
                    emptyList()
                }
            }

            Direction.LEFT -> {
                if (stepPx <= 0f || deleteAnchorX - x < stepPx) return emptyList()
                val events = ArrayList<Event>()
                while (deleteAnchorX - x >= stepPx) {
                    events += Event.Delete
                    deleteAnchorX -= stepPx
                }
                events
            }

            Direction.RIGHT -> emptyList()
        }
    }

    fun reset() {
        down = false
        downX = 0f
        downY = 0f
        deleteAnchorX = 0f
        direction = Direction.NONE
    }
}
