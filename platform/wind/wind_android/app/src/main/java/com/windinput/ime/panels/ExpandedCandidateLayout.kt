package com.windinput.ime.panels

/**
 * 展开候选面板的自适应跨列与整句字号策略（纯函数，JVM 可直接单测）。
 *
 * 采用 12 列细粒度网格（[TOTAL_SPAN] = 12），可被 4 / 3 / 2 / 1 整除：
 * - 短单字、短词自动按 4 列（有读法栏时 3 列）紧凑排布；
 * - 中等词组占 3 列或 2 列；
 * - 长整句自动独占整行（span = 12），满宽显示并在超长时动态微缩字号与多行换行，不再按 6 字截断。
 *
 * 字号与测量画笔统一采用 **dp**（`COMPLEX_UNIT_DIP`），与 `CandidateBarView`、`BarView.preeditText`
 * 和 `OneHandStrip` 同口径，避免系统字体放大时测量与渲染单位错配导致格内截断。
 */
object ExpandedCandidateLayout {

    const val TOTAL_SPAN = 12

    /** 常规字号（dp）与长句/短格自动缩放下限（dp） */
    const val BASE_TEXT_DP = 18f
    const val MIN_FULL_ROW_DP = 14f
    const val MIN_CELL_DP = 13f

    /**
     * 按候选实际测量宽度（含内边距与编码注释）决定所占列数（[TOTAL_SPAN] = 12）。
     *
     * - 无读法栏：4 列（span 3）→ 3 列（span 4）→ 2 列（span 6）→ 独占整行（span 12）。
     * - 有读法栏（面板更窄）：3 列（span 4）→ 2 列（span 6）→ 独占整行（span 12）。
     */
    fun spanForItem(itemTotalWidthPx: Float, availWidthPx: Float, hasReadings: Boolean): Int {
        if (availWidthPx <= 0f) return if (hasReadings) 4 else 3
        val frac = itemTotalWidthPx / availWidthPx
        if (!hasReadings && frac <= 0.25f) return 3
        if (frac <= 1f / 3f) return 4
        if (frac <= 0.50f) return 6
        return TOTAL_SPAN
    }

    /**
     * 独占整行长句的动态字号（dp）：
     * - 一行放得下保持 [baseDp]；
     * - 放不下先平滑缩到 [minDp]（约可单行容纳 22~25 个汉字），再长则交由 TextView 自动换行。
     */
    fun fullRowTextSizeDp(
        singleLineWidthPx: Float,
        availTextWidthPx: Float,
        baseDp: Float = BASE_TEXT_DP,
        minDp: Float = MIN_FULL_ROW_DP,
    ): Float {
        val floorDp = minDp.coerceAtMost(baseDp)
        if (singleLineWidthPx <= 0f || availTextWidthPx <= 0f || singleLineWidthPx <= availTextWidthPx) {
            return baseDp
        }
        val scale = (availTextWidthPx / singleLineWidthPx).coerceIn(floorDp / baseDp, 1f)
        return baseDp * scale
    }

    /**
     * 网格内短词格子的兜底字号（dp）：若单格宽度略紧（如带较长注释的 2~3 字词），轻度缩小避免折行挤裁。
     */
    fun cellTextSizeDp(
        singleLineWidthPx: Float,
        cellAvailWidthPx: Float,
        baseDp: Float = BASE_TEXT_DP,
        minDp: Float = MIN_CELL_DP,
    ): Float = fullRowTextSizeDp(singleLineWidthPx, cellAvailWidthPx, baseDp, minDp)
}
