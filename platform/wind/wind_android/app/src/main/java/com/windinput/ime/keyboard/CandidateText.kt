package com.windinput.ime.keyboard

import com.windinput.ime.core.DiffRange
import com.windinput.ime.core.TextSegment

/**
 * 候选正文的分段排法与相对首选的差异字高亮：候选栏与展开面板共用，纯逻辑（量宽靠传入的函数），
 * 可在 JVM 上单测。
 *
 * - 某条候选的分段为空 = 按原文整段画；
 * - 提示段（[TextSegment.ROLE_PINYIN_HINT]）换色、字号与正文相同；
 * - 差异段（[TextSegment.ROLE_DIFF]）换强调色 + 加粗 + 细下划线，使用 Unicode 标量值（codepoint）
 *   到 UTF-16 码元的线性安全换算，绝不在增补平面（CJK Ext B–G / Emoji）代理对之间截断。
 */
object CandidateText {

    /** 默认高亮相对 `#1` 的差异字范围：`#2..#5`（0-based 下标 `1..=4`），避免翻页深处整条候选花屏 */
    const val MAX_DIFF_HIGHLIGHT_INDEX = 4

    /** 这条候选实际画出来的文字：有分段取分段拼接（「苹(ping)果」），否则原文 */
    fun display(item: String, segments: List<TextSegment>?): String =
        if (segments.isNullOrEmpty()) item else segments.joinToString("") { it.text }

    fun isHint(segment: TextSegment): Boolean = segment.role == TextSegment.ROLE_PINYIN_HINT

    fun isDiff(segment: TextSegment): Boolean = segment.role == TextSegment.ROLE_DIFF

    /**
     * 提示段的颜色：强调色的文字形态。不用 [Palette.hint]——那是注释灰，提示要与正文、注释
     * 在色调上都分得开，一眼看出「这段是读音提示」。
     */
    fun hintColor(palette: Palette): Int = palette.accentText

    /** 差异字的颜色：强调色文字形态（绘制侧叠加加粗与细下划线区分） */
    fun diffColor(palette: Palette): Int = palette.accentText

    /**
     * 正文宽度：逐段按画它的那支笔量（`measure(text, isHint)`），与 [CandidateBarView] 逐段绘制的
     * 落笔位置一致；没有分段按原文整段量。
     */
    fun width(item: String, segments: List<TextSegment>?, measure: (String, Boolean) -> Float): Float =
        if (segments.isNullOrEmpty()) {
            measure(item, false)
        } else {
            segments.fold(0f) { w, s -> w + measure(s.text, isHint(s)) }
        }

    /**
     * 按角色量宽（`measure(text, role)`）：可为 [TextSegment.ROLE_DIFF] 使用加粗画笔、
     * 为 [TextSegment.ROLE_PINYIN_HINT] 使用提示画笔，保证测量与绘制逐像素对齐。
     */
    fun widthByRole(item: String, segments: List<TextSegment>?, measure: (String, String?) -> Float): Float =
        if (segments.isNullOrEmpty()) {
            measure(item, null)
        } else {
            segments.fold(0f) { w, s -> w + measure(s.text, s.role) }
        }

    /**
     * 将 Unicode 标量值（codepoint）半开区间 `[charStart, charEnd)` 线性安全换算为 UTF-16 `IntRange`
     * （半开区间转闭区间 `uStart until uEnd`）。
     *
     * - 严格使用 [Character.codePointAt] + [Character.charCount] 步进，永不劈开 CJK Ext B–G / Emoji 代理对；
     * - 对越界、负起点、空串或倒置区间安全钳制并返回 `null`，零 `IndexOutOfBoundsException`。
     */
    fun codePointRangeToUtf16(text: String, charStart: Int, charEnd: Int): IntRange? {
        if (text.isEmpty() || charEnd <= charStart || charEnd <= 0) return null
        val startCp = charStart.coerceAtLeast(0)
        var utf16 = 0
        var cpIndex = 0
        var uStart = -1
        var uEnd = text.length
        while (utf16 < text.length) {
            if (cpIndex == startCp) uStart = utf16
            if (cpIndex == charEnd) {
                uEnd = utf16
                break
            }
            val cp = Character.codePointAt(text, utf16)
            utf16 += Character.charCount(cp)
            cpIndex++
        }
        if (cpIndex == startCp && uStart < 0) uStart = utf16
        if (uStart < 0 || uStart >= text.length) return null
        val clampedEnd = uEnd.coerceIn(uStart, text.length)
        if (clampedEnd <= uStart) return null
        return uStart until clampedEnd
    }

    /**
     * 将核心透传的 [diffRanges] 转为候选 [TextSegment] 列表：
     * - 若 [existingSegments] 非空（如已有拼音提示分段），优先原样保留；
     * - 仅对 `candidateIndex in 1..maxHighlightIndex`（默认 `#2..#5`）生效，跳过 `#1`；
     * - 自动排序并合并重叠/相邻区间，保证切片不重不漏、绝不拆断代理对。
     */
    fun applyDiffRanges(
        item: String,
        existingSegments: List<TextSegment>?,
        diffRanges: List<DiffRange>?,
        candidateIndex: Int,
        maxHighlightIndex: Int = MAX_DIFF_HIGHLIGHT_INDEX,
    ): List<TextSegment> {
        if (!existingSegments.isNullOrEmpty()) return existingSegments
        if (item.isEmpty() || candidateIndex <= 0 || candidateIndex > maxHighlightIndex || diffRanges.isNullOrEmpty()) {
            return emptyList()
        }
        val utf16Spans = ArrayList<IntRange>(diffRanges.size)
        for (r in diffRanges) {
            val span = codePointRangeToUtf16(item, r.charStart, r.charEnd) ?: continue
            utf16Spans += span
        }
        if (utf16Spans.isEmpty()) return emptyList()
        utf16Spans.sortBy { it.first }

        // Merge overlapping or adjacent half-open ranges [first, last + 1)
        val merged = ArrayList<IntRange>(utf16Spans.size)
        var curStart = utf16Spans[0].first
        var curEnd = utf16Spans[0].last + 1
        for (i in 1 until utf16Spans.size) {
            val next = utf16Spans[i]
            val nextStart = next.first
            val nextEnd = next.last + 1
            if (nextStart <= curEnd) {
                if (nextEnd > curEnd) curEnd = nextEnd
            } else {
                merged += curStart until curEnd
                curStart = nextStart
                curEnd = nextEnd
            }
        }
        merged += curStart until curEnd

        val out = ArrayList<TextSegment>(merged.size * 2 + 1)
        var cursor = 0
        for (span in merged) {
            val s = span.first
            val e = span.last + 1
            if (s > cursor) {
                out += TextSegment(item.substring(cursor, s), null)
            }
            if (e > s) {
                out += TextSegment(item.substring(s, e), TextSegment.ROLE_DIFF)
            }
            cursor = e
        }
        if (cursor < item.length) {
            out += TextSegment(item.substring(cursor), null)
        }
        return out
    }

    /** 将整页窗口的 `existingSegments` 与 `diffRanges` 按绝对下标 [offset] 合并为最终绘制分段 */
    fun mergeWindowSegments(
        items: List<String>,
        existingSegments: List<List<TextSegment>>,
        diffRanges: List<List<DiffRange>>,
        offset: Int,
        maxHighlightIndex: Int = MAX_DIFF_HIGHLIGHT_INDEX,
    ): List<List<TextSegment>> {
        if (items.isEmpty()) return emptyList()
        val hasAnyExisting = existingSegments.any { it.isNotEmpty() }
        val hasAnyDiff = diffRanges.any { it.isNotEmpty() }
        if (!hasAnyExisting && !hasAnyDiff) return emptyList()
        return List(items.size) { i ->
            applyDiffRanges(
                item = items[i],
                existingSegments = existingSegments.getOrNull(i),
                diffRanges = diffRanges.getOrNull(i),
                candidateIndex = offset + i,
                maxHighlightIndex = maxHighlightIndex,
            )
        }
    }

    /**
     * 把按下标对应的附加数据对齐到 [size] 条：短了补 [filler]（前一段没带，中途开了开关），
     * 长了截掉（核心两次返回的条数对不上时不该崩）。
     */
    fun <T> align(list: List<T>, size: Int, filler: T): List<T> =
        if (list.size >= size) list.take(size) else list + List(size - list.size) { filler }
}
