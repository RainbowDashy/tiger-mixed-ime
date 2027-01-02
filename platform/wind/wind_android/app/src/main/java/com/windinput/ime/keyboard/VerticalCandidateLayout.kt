package com.windinput.ime.keyboard

import com.windinput.ime.core.TextSegment
import kotlin.math.ceil
import kotlin.math.min

/**
 * 侧边竖排候选排版与几何纯引擎（零 `android.*` 依赖，可直接 JVM 单测）。
 *
 * 负责字形分词（CJK 直立 / 2 位数字纵中横 / 英文与 3+ 位数字 90° 横躺 / 竖排标点映射）、
 * 左右手镜像坐标、`#1` 锚定滚动、窄栏滞回折叠与 Android 10+ 底部 `200dp` 排斥区计算。
 */
object VerticalCandidateLayout {

    const val MIN_COL_WIDTH_DP = 26f
    const val MAX_COL_WIDTH_DP = 30f
    const val DEFAULT_COL_WIDTH_DP = 28f

    /** 窄栏滞回折叠阈值：`< 58dp` 折叠为旧版 3 按钮，`>= 62dp` 展开为竖排候选箱 */
    const val COLLAPSE_BELOW_DP = 58f
    const val EXPAND_AT_OR_ABOVE_DP = 62f

    /** 紧贴键盘内侧防误触缓冲区宽度（dp） */
    const val GUARD_WIDE_DP = 6f
    const val GUARD_NARROW_DP = 4f
    const val NARROW_RAIL_THRESHOLD_DP = 72f

    /** 底部 Mini Dock 固定高度（dp） */
    const val MINI_DOCK_HEIGHT_DP = 46f

    /** 单手竖排方案 A 顶栏恒定单行高度（dp） */
    const val COMPACT_BAR_TOTAL_DP = 42f

    /** Android 10+ 单边系统手势排斥区上限（宽 28dp × 高 200dp） */
    const val MAX_EXCLUSION_WIDTH_DP = 28f
    const val MAX_EXCLUSION_HEIGHT_DP = 200f

    enum class RunKind {
        /** 单字直立（汉字、全角常规标点、Emoji、单个 ASCII 数字或标点） */
        UPRIGHT,

        /** 纵中横：恰好 2 位连续 ASCII 数字水平并排居中占 1 字高 */
        TATE_CHU_YOKO,

        /** 90° 顺时针横躺：英文单词、3+ 位数字、混合 ASCII 串或需旋转的 ASCII 括号/连字符 */
        ROTATED_90,
    }

    data class VerticalRun(
        val text: String,
        val role: String?,
        val kind: RunKind,
        val verticalGlyph: String? = null,
    )

    data class IntRect(val left: Int, val top: Int, val right: Int, val bottom: Int)

    private val VERTICAL_PUNCT_MAP: Map<Int, String> = mapOf(
        '（'.code to "︵",
        '）'.code to "︶",
        '【'.code to "︻",
        '】'.code to "︼",
        '《'.code to "︽",
        '》'.code to "︾",
        '〈'.code to "︿",
        '〉'.code to "﹀",
        '「'.code to "﹁",
        '」'.code to "﹂",
        '『'.code to "﹃",
        '』'.code to "﹄",
        '〔'.code to "︹",
        '〕'.code to "︺",
        '｛'.code to "︷",
        '｝'.code to "︸",
        '［'.code to "﹇",
        '］'.code to "﹈",
        '—'.code to "︱",
        '―'.code to "︱",
        '–'.code to "︱",
        '…'.code to "⋮",
        '⋯'.code to "⋮",
        '～'.code to "︴",
    )

    fun mapVerticalPunctuation(codePoint: Int): String? = VERTICAL_PUNCT_MAP[codePoint]

    private fun isAsciiDigit(cp: Int): Boolean = cp in '0'.code..'9'.code

    private fun isAsciiNonSpace(cp: Int): Boolean = cp in 0x21..0x7E

    private fun isUprightSingleAsciiPunct(cp: Int): Boolean =
        cp == '.'.code || cp == ','.code || cp == '!'.code || cp == '?'.code

    /**
     * 按 [TextSegment] 边界与 `Character.codePointAt` 安全切分 UTF-16 代理对，
     * 完整保留 [TextSegment.ROLE_DIFF] 与 [TextSegment.ROLE_PINYIN_HINT]。
     */
    fun tokenizeRuns(item: String, segments: List<TextSegment>?): List<VerticalRun> {
        val source = if (segments.isNullOrEmpty()) {
            if (item.isEmpty()) return emptyList()
            listOf(TextSegment(item, null))
        } else {
            segments
        }
        val out = ArrayList<VerticalRun>(item.length.coerceAtLeast(4))
        for (seg in source) {
            tokenizeSegment(seg.text, seg.role, out)
        }
        return out
    }

    private fun tokenizeSegment(text: String, role: String?, out: MutableList<VerticalRun>) {
        var i = 0
        val len = text.length
        while (i < len) {
            val cp = Character.codePointAt(text, i)
            val charCount = Character.charCount(cp)

            if (isAsciiNonSpace(cp)) {
                val start = i
                var end = i + charCount
                var allDigits = isAsciiDigit(cp)
                while (end < len) {
                    val nextCp = Character.codePointAt(text, end)
                    if (!isAsciiNonSpace(nextCp)) break
                    if (!isAsciiDigit(nextCp)) allDigits = false
                    end += Character.charCount(nextCp)
                }
                val token = text.substring(start, end)
                val kind = when {
                    allDigits && token.length == 2 -> RunKind.TATE_CHU_YOKO
                    allDigits && token.length == 1 -> RunKind.UPRIGHT
                    token.length == 1 && isUprightSingleAsciiPunct(cp) -> RunKind.UPRIGHT
                    else -> RunKind.ROTATED_90
                }
                out += VerticalRun(text = token, role = role, kind = kind)
                i = end
                continue
            }

            val glyph = text.substring(i, i + charCount)
            val vertPunct = mapVerticalPunctuation(cp)
            out += VerticalRun(
                text = glyph,
                role = role,
                kind = RunKind.UPRIGHT,
                verticalGlyph = vertPunct,
            )
            i += charCount
        }
    }

    /** 窄栏滞回折叠状态机：`< 58dp` 折叠、`>= 62dp` 展开、中间维持原状态防抖 */
    fun nextCollapsedState(currentlyCollapsed: Boolean, railWidthDp: Float): Boolean = when {
        railWidthDp < COLLAPSE_BELOW_DP -> true
        railWidthDp >= EXPAND_AT_OR_ABOVE_DP -> false
        else -> currentlyCollapsed
    }

    /** 靠键盘内侧防误触缓冲区宽度（dp）：侧栏 `< 72dp` 缩至 `4dp`，否则 `6dp` */
    fun guardZoneDp(railWidthDp: Float): Float =
        if (railWidthDp < NARROW_RAIL_THRESHOLD_DP) GUARD_NARROW_DP else GUARD_WIDE_DP

    /**
     * 自适应列宽（dp），严格落在 `[26dp, 30dp]`：
     * - 刚展开的窄栏（`52..60dp` 可用宽）尽量整排两列清晰可读；
     * - 更宽时平滑微增，留出下一列探头作为横滑暗示。
     */
    fun computeColumnWidthDp(usableWidthDp: Float): Float {
        if (usableWidthDp <= 0f) return DEFAULT_COL_WIDTH_DP
        if (usableWidthDp in 52f..60f) {
            return (usableWidthDp / 2f).coerceIn(MIN_COL_WIDTH_DP, MAX_COL_WIDTH_DP)
        }
        return (MIN_COL_WIDTH_DP + (usableWidthDp - 54f) * 0.04f)
            .coerceIn(MIN_COL_WIDTH_DP, MAX_COL_WIDTH_DP)
    }

    /** 右手单手模式（侧栏在左）：`#1` 贴最右端，向右向左展开 */
    fun isRightAnchored(mode: String): Boolean = mode == OneHandStrip.RIGHT

    /** 判断触摸点 [viewX] 是否落在紧贴键盘内侧的防误触缓冲区内 */
    fun isInGuardZone(viewX: Float, viewportWidth: Float, guardPx: Float, rightAnchored: Boolean): Boolean {
        if (guardPx <= 0f || viewportWidth <= 0f) return false
        return if (rightAnchored) {
            viewX >= viewportWidth - guardPx
        } else {
            viewX < guardPx
        }
    }

    /** 水平视口最大滚动距离（px） */
    fun maxHorizontalScroll(columnCount: Int, colWidthPx: Float, usableWidthPx: Float): Float {
        if (columnCount <= 0 || colWidthPx <= 0f || usableWidthPx <= 0f) return 0f
        return (columnCount * colWidthPx - usableWidthPx).coerceAtLeast(0f)
    }

    /**
     * 第 [index] 列（0-based）的屏幕水平区间 `[screenLeft, screenRight]`。
     *
     * - `rightAnchored = true`（右手，侧栏在左）：`#0` 贴 `usableWidth = viewportWidth - guardPx` 右缘向左排；
     * - `rightAnchored = false`（左手，侧栏在右）：`#0` 贴 `guardPx` 左缘向右排。
     */
    fun columnScreenSpan(
        index: Int,
        colWidthPx: Float,
        scrollOffset: Float,
        viewportWidth: Float,
        guardPx: Float,
        rightAnchored: Boolean,
    ): Pair<Float, Float> {
        val logicalStart = index * colWidthPx - scrollOffset
        val logicalEnd = logicalStart + colWidthPx
        return if (rightAnchored) {
            val anchorX = viewportWidth - guardPx
            (anchorX - logicalEnd) to (anchorX - logicalStart)
        } else {
            (guardPx + logicalStart) to (guardPx + logicalEnd)
        }
    }

    /** 屏幕触摸 X 坐标转换为候选列下标（缓冲区外或越界返回 `-1`） */
    fun hitColumnIndex(
        viewX: Float,
        columnCount: Int,
        colWidthPx: Float,
        scrollOffset: Float,
        viewportWidth: Float,
        guardPx: Float,
        rightAnchored: Boolean,
    ): Int {
        if (columnCount <= 0 || colWidthPx <= 0f || viewX < 0f || viewX > viewportWidth) return -1
        if (isInGuardZone(viewX, viewportWidth, guardPx, rightAnchored)) return -1
        val logicalX = if (rightAnchored) {
            (viewportWidth - guardPx - viewX) + scrollOffset
        } else {
            (viewX - guardPx) + scrollOffset
        }
        if (logicalX < 0f) return -1
        val idx = (logicalX / colWidthPx).toInt()
        return if (idx in 0 until columnCount) idx else -1
    }

    /**
     * 计算把 [targetIndex] 列滚入可见区的 `scrollOffset`：
     * - 目标为 `#1`（index 0）时严格归零贴近拇指锚点；
     * - 往 `#1` 侧回滚时保留 `[anchorPaddingPx]` 余量，避免反复微调将 `#1` 甩出视口；
     * - 往尾部滚时恰好将目标列完全露出。
     */
    fun scrollOffsetToRevealColumn(
        targetIndex: Int,
        currentScroll: Float,
        columnCount: Int,
        colWidthPx: Float,
        usableWidthPx: Float,
        anchorPaddingPx: Float = colWidthPx * 0.25f,
    ): Float {
        val maxScroll = maxHorizontalScroll(columnCount, colWidthPx, usableWidthPx)
        if (maxScroll <= 0f || targetIndex <= 0) return 0f
        val clampedIdx = targetIndex.coerceIn(0, columnCount - 1)
        val colStart = clampedIdx * colWidthPx
        val colEnd = colStart + colWidthPx
        val cur = currentScroll.coerceIn(0f, maxScroll)
        return when {
            colStart < cur -> (colStart - anchorPaddingPx.coerceAtLeast(0f)).coerceIn(0f, maxScroll)
            colEnd > cur + usableWidthPx -> (colEnd - usableWidthPx).coerceIn(0f, maxScroll)
            else -> cur
        }
    }

    /**
     * 刷新或调宽侧栏后钳制 `scrollOffset` 并保护 `#1` 锚点：
     * 若当前滚动接近 `#1`（`< snapToFirstRatio * colWidth`），吸附回 `0` 避免 `#1` 半截露出或被甩出。
     */
    fun clampScrollPreservingAnchor(
        scrollOffset: Float,
        columnCount: Int,
        colWidthPx: Float,
        usableWidthPx: Float,
        snapToFirstRatio: Float = 0.25f,
    ): Float {
        val maxScroll = maxHorizontalScroll(columnCount, colWidthPx, usableWidthPx)
        if (maxScroll <= 0f) return 0f
        val clamped = scrollOffset.coerceIn(0f, maxScroll)
        return if (clamped < colWidthPx * snapToFirstRatio) 0f else clamped
    }

    /** 计算 Android 10+ 沿贴屏外缘自底向上的单一排斥区（严格不超过 `28dp × 200dp`） */
    fun computeExclusionRect(
        widthPx: Int,
        heightPx: Int,
        mode: String,
        density: Float,
    ): IntRect? {
        if (widthPx <= 0 || heightPx <= 0) return null
        val exclW = min(widthPx, ceil(MAX_EXCLUSION_WIDTH_DP * density).toInt()).coerceAtLeast(1)
        val exclH = min(heightPx, ceil(MAX_EXCLUSION_HEIGHT_DP * density).toInt()).coerceAtLeast(1)
        val top = (heightPx - exclH).coerceAtLeast(0)
        return when (mode) {
            OneHandStrip.RIGHT -> IntRect(0, top, exclW, heightPx)
            OneHandStrip.LEFT -> IntRect(widthPx - exclW, top, widthPx, heightPx)
            else -> null
        }
    }
}
