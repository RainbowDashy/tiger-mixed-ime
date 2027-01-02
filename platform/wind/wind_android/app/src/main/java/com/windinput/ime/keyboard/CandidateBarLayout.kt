package com.windinput.ime.keyboard

import kotlin.math.ceil

/**
 * 候选栏排布与动态字号策略（纯函数，JVM 可直接单测）。
 *
 * 覆盖三件事：
 * 1. **模式与恒定条高**：`smart`（默认，短词横排 / 长句自动切 2 行竖排）、`horizontal`（始终横排）、
 *    `vertical`（始终竖排 2~3 行）。同一模式下条区高度恒定，打字过程绝不引起宿主界面跳动。
 * 2. **动态字号（类 FUTO）**：横排与竖排都在用户字号与下限之间平滑缩放，兼顾短词大字与长句可读性。
 * 3. **单手镜像坐标**：右手模式下第一候选锚定最右端、自右向左排布，逻辑坐标与屏幕坐标统一换算。
 */
object CandidateBarLayout {

    const val MODE_SMART = "smart"
    const val MODE_HORIZONTAL = "horizontal"
    const val MODE_VERTICAL = "vertical"

    /** 横排动态缩放下限（sp）：再小手机上看不清 */
    const val MIN_HORIZONTAL_SP = 13f

    /** 竖排单行动态缩放下限（sp）：整行宽下约可容纳 24~26 个汉字 */
    const val MIN_VERTICAL_SP = 12f

    /** 智能模式触发竖排：首条单独占视口宽比例上限 */
    private const val SMART_FIRST_WIDTH_RATIO = 0.50f

    /** 智能模式触发竖排：首条偏长且前两条放不下同一行 */
    private const val SMART_PAIR_FIRST_RATIO = 0.36f

    /** 规范化配置值，未知值回退到 [MODE_SMART] */
    fun normalizeMode(raw: String?): String = when (raw) {
        MODE_HORIZONTAL, MODE_VERTICAL, MODE_SMART -> raw
        else -> MODE_SMART
    }

    /**
     * 不同模式对应的条区两段高度（编码行 dp, 候选/工具栏行 dp）。
     *
     * 同一模式下高度恒定（工具栏、短词横排、长句竖排共用同一总高），切态不引起 IME 窗口高度跳动。
     * - `oneHandVertical && !landscape`：方案 A 单行恒定 `0 + 42dp`（打字态/改字态统一单行大字瓦片）。
     * - `horizontal`：沿用原高度（19 + 38 = 57dp；inline 为 0 + 42dp）。
     * - `smart`：竖屏 17 + 52 = 69dp（2 行竖排每行 26dp）；横屏 16 + 44 = 60dp（每行 22dp）。
     * - `vertical`：竖屏 17 + 81 = 98dp（3 行竖排每行 27dp）；横屏 16 + 52 = 68dp（2 行每行 26dp）。
     */
    fun barDims(
        mode: String,
        inlinePreedit: Boolean,
        landscape: Boolean,
        oneHandVertical: Boolean = false,
    ): Pair<Float, Float> {
        if (oneHandVertical && !landscape) {
            return 0f to VerticalCandidateLayout.COMPACT_BAR_TOTAL_DP
        }
        return when (normalizeMode(mode)) {
            MODE_HORIZONTAL -> if (inlinePreedit) 0f to 42f else 19f to 38f
            MODE_VERTICAL -> when {
                landscape -> if (inlinePreedit) 0f to 54f else 16f to 52f
                inlinePreedit -> 0f to 84f
                else -> 17f to 81f
            }
            else -> when { // MODE_SMART
                landscape -> if (inlinePreedit) 0f to 46f else 16f to 44f
                inlinePreedit -> 0f to 54f
                else -> 17f to 52f
            }
        }
    }

    /** 竖排形态下同屏可见行数（`vertical` 竖屏 3 行，其余 2 行） */
    fun verticalVisibleRows(mode: String, barHeightPx: Int, density: Float): Int {
        if (normalizeMode(mode) == MODE_VERTICAL && barHeightPx >= (72f * density).toInt()) {
            return 3
        }
        return 2
    }

    /**
     * 当前候选帧是否应采用竖排显示。
     *
     * - `vertical`：有候选即竖排；
     * - `horizontal`：始终横排；
     * - `smart`：至少 2 条候选，且首条已占满半行以上，或首条较长且前两条放不下同一行时切为 2 行竖排。
     *   仅 1 条候选时留在横排（居中大字 + 动态缩字号），不浪费半行空白。
     */
    fun shouldUseVertical(
        mode: String,
        candidateCount: Int,
        firstItemWidthPx: Float,
        secondItemWidthPx: Float,
        viewportWidthPx: Float,
    ): Boolean {
        if (candidateCount <= 0 || viewportWidthPx <= 0f) return false
        return when (normalizeMode(mode)) {
            MODE_VERTICAL -> true
            MODE_HORIZONTAL -> false
            else -> {
                if (candidateCount < 2) return false
                firstItemWidthPx > viewportWidthPx * SMART_FIRST_WIDTH_RATIO ||
                    (firstItemWidthPx > viewportWidthPx * SMART_PAIR_FIRST_RATIO &&
                        firstItemWidthPx + secondItemWidthPx > viewportWidthPx)
            }
        }
    }

    /** 横排动态缩放结果（字号 px + 单边内边距 px） */
    data class HorizontalFit(val textSizePx: Float, val itemPadHPx: Float)

    /**
     * 计算横排时的动态字号与内边距：
     * - 短词直接保留用户字号与标准内边距；
     * - 单条超宽时平滑缩放，尽量完整放进视口；
     * - 两条以上且首条较长导致放不下前两条时，在 `[minTextPx, baseTextPx]` 间平滑缩放并适度收窄边距，
     *   争取同时露出第一、第二候选。
     */
    fun computeHorizontalFit(
        baseTextPx: Float,
        minTextPx: Float,
        candidateCount: Int,
        firstTextWidthPx: Float,
        secondTextWidthPx: Float,
        viewportWidthPx: Float,
        normalPadHPx: Float,
        compactPadHPx: Float,
    ): HorizontalFit {
        val floorPx = minTextPx.coerceAtMost(baseTextPx)
        if (candidateCount <= 0 || viewportWidthPx <= 0f || firstTextWidthPx <= 0f) {
            return HorizontalFit(baseTextPx, normalPadHPx)
        }
        if (candidateCount == 1) {
            val needed = firstTextWidthPx + normalPadHPx * 2f
            if (needed <= viewportWidthPx) return HorizontalFit(baseTextPx, normalPadHPx)
            val avail = (viewportWidthPx - compactPadHPx * 2f).coerceAtLeast(1f)
            val scale = (avail / firstTextWidthPx).coerceIn(floorPx / baseTextPx, 1f)
            return HorizontalFit(baseTextPx * scale, compactPadHPx)
        }

        val firstBox = firstTextWidthPx + normalPadHPx * 2f
        val pairBox = firstBox + secondTextWidthPx + normalPadHPx * 2f
        // 短词（前两条加起来不超视口，且首条本身不超视口 65%）保持原字号不动
        if (pairBox <= viewportWidthPx && firstBox <= viewportWidthPx * 0.65f) {
            return HorizontalFit(baseTextPx, normalPadHPx)
        }
        // 首条本身很短（如单字重码列表里前面排 10 个字），绝不因第二条超宽而整体缩字
        if (firstBox <= viewportWidthPx * 0.35f) {
            return HorizontalFit(baseTextPx, normalPadHPx)
        }

        val availPair = (viewportWidthPx - compactPadHPx * 4f).coerceAtLeast(1f)
        val totalText = (firstTextWidthPx + secondTextWidthPx).coerceAtLeast(1f)
        val scaleForPair = availPair / totalText
        val availFirst = (viewportWidthPx - compactPadHPx * 2f).coerceAtLeast(1f)
        val scaleForFirst = availFirst / firstTextWidthPx
        // 优先尝试让前两条同时落进一屏；若那样会缩过下限，至少保证首条在合法字号内尽量完整
        val targetScale = minOf(scaleForFirst, scaleForPair)
        val clampedScale = targetScale.coerceIn(floorPx / baseTextPx, 1f)
        val pad = if (clampedScale < 0.999f || pairBox > viewportWidthPx) compactPadHPx else normalPadHPx
        return HorizontalFit(baseTextPx * clampedScale, pad)
    }

    /**
     * 计算竖排单行的动态字号（px）：
     * - 上限同时受用户字号与行高（`rowHeightPx * 0.66f`）约束，避免上下裁切；
     * - 文本宽度超出整行可用宽时平滑缩放到 `[minTextPx, maxRowPx]`。
     */
    fun computeVerticalRowTextSizePx(
        baseTextPx: Float,
        minTextPx: Float,
        rowHeightPx: Float,
        rawTextWidthAtMaxPx: Float,
        availWidthPx: Float,
    ): Float {
        val maxRowPx = minOf(baseTextPx, (rowHeightPx * 0.66f).coerceAtLeast(1f))
        val floorPx = minTextPx.coerceAtMost(maxRowPx)
        if (rawTextWidthAtMaxPx <= 0f || availWidthPx <= 0f || rawTextWidthAtMaxPx <= availWidthPx) {
            return maxRowPx
        }
        val scale = (availWidthPx / rawTextWidthAtMaxPx).coerceIn(floorPx / maxRowPx, 1f)
        return maxRowPx * scale
    }

    /**
     * 逻辑偏移 `[itemStart, itemEnd]`（从锚点边缘起算）→ 屏幕 X 区间 `[screenLeft, screenRight]`。
     *
     * - 非右对齐（常规 / 左手）：锚点在左边缘，`screenLeft = itemStart - scrollOffset`。
     * - 右对齐（右手单手）：锚点在右边缘，`screenRight = viewportWidth - (itemStart - scrollOffset)`，
     *   第一候选紧贴最右侧，向右拖把左侧更多候选拉入视野；单条超宽且在起点时保护文字开头不被裁出左边界。
     */
    fun horizontalScreenSpan(
        itemStart: Float,
        itemEnd: Float,
        scrollOffset: Float,
        viewportWidth: Float,
        rightAligned: Boolean,
    ): Pair<Float, Float> {
        if (!rightAligned) {
            return (itemStart - scrollOffset) to (itemEnd - scrollOffset)
        }
        val right = viewportWidth - (itemStart - scrollOffset)
        val left = viewportWidth - (itemEnd - scrollOffset)
        return left to right
    }

    /** 视口触摸点 [viewX] → 逻辑内容偏移（与 `itemBounds` 同一坐标系） */
    fun horizontalContentPos(
        viewX: Float,
        scrollOffset: Float,
        viewportWidth: Float,
        rightAligned: Boolean,
    ): Float = if (rightAligned) {
        (viewportWidth - viewX) + scrollOffset
    } else {
        viewX + scrollOffset
    }

    /** 计算竖排下总内容高度（px），向上取整避免末尾行被裁半像素 */
    fun verticalContentHeight(itemCount: Int, rowHeightPx: Float): Float =
        if (itemCount <= 0) 0f else ceil(itemCount * rowHeightPx)
}
