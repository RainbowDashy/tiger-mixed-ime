package com.windinput.ime.keyboard

import com.windinput.ime.core.DiffRange
import com.windinput.ime.core.TextSegment
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class CandidateTextTest {

    private val pingguo = listOf(
        TextSegment("苹", null),
        TextSegment("(ping)", TextSegment.ROLE_PINYIN_HINT),
        TextSegment("果", null),
    )

    /** 假笔：正文每字 10、提示每字 1——两支笔要分得开，才验得出逐段换笔 */
    private val measure = { text: String, hint: Boolean -> text.length * (if (hint) 1f else 10f) }

    @Test
    fun displayJoinsSegmentsOrFallsBackToItem() {
        assertEquals("苹(ping)果", CandidateText.display("苹果", pingguo))
        assertEquals("苹果", CandidateText.display("苹果", emptyList()))
        assertEquals("苹果", CandidateText.display("苹果", null))
    }

    @Test
    fun widthMeasuresEachSegmentWithItsOwnPaint() {
        assertEquals(10f + 6f + 10f, CandidateText.width("苹果", pingguo, measure), 0f)
        assertEquals(20f, CandidateText.width("苹果", null, measure), 0f)
    }

    @Test
    fun widthByRoleMeasuresDiffWithBoldPaint() {
        val segs = listOf(
            TextSegment("写", null),
            TextSegment("仅", TextSegment.ROLE_DIFF),
        )
        val byRole = { text: String, role: String? ->
            text.length * when (role) {
                TextSegment.ROLE_DIFF -> 12f
                TextSegment.ROLE_PINYIN_HINT -> 2f
                else -> 10f
            }
        }
        assertEquals(22f, CandidateText.widthByRole("写仅", segs, byRole), 0f)
        assertEquals(20f, CandidateText.widthByRole("写人", null, byRole), 0f)
    }

    @Test
    fun onlyFuzzyHintRoleIsHintAndOnlyDiffRoleIsDiff() {
        assertTrue(CandidateText.isHint(pingguo[1]))
        assertFalse(CandidateText.isHint(pingguo[0]))
        assertFalse(CandidateText.isHint(TextSegment("x", "comment")))
        assertTrue(CandidateText.isDiff(TextSegment("仅", TextSegment.ROLE_DIFF)))
        assertFalse(CandidateText.isDiff(pingguo[1]))
        assertFalse(CandidateText.isDiff(TextSegment("写", null)))
    }

    /** 提示色与差异色取强调色的文字形态，深浅两套都与正文色、注释灰（hint）分得开 */
    @Test
    fun hintAndDiffColorsAreAccentTextDistinctFromBodyAndComment() {
        for (p in listOf(Palette.light, Palette.dark)) {
            assertEquals(p.accentText, CandidateText.hintColor(p))
            assertEquals(p.accentText, CandidateText.diffColor(p))
            assertNotEquals(p.text, CandidateText.hintColor(p))
            assertNotEquals(p.hint, CandidateText.hintColor(p))
        }
    }

    @Test
    fun alignPadsOrTruncates() {
        assertEquals(listOf(pingguo, emptyList(), emptyList()), CandidateText.align(listOf(pingguo), 3, emptyList()))
        assertEquals(listOf(pingguo), CandidateText.align(listOf(pingguo, pingguo), 1, emptyList()))
    }

    @Test
    fun codePointRangeToUtf16PreservesCjkExtBAndEmojiSurrogatePairs() {
        // '写' (BMP, 1 UTF-16) + '𠀀' (U+20000 CJK Ext B, 2 UTF-16) + '𠮷' (U+20BB7, 2 UTF-16) + '好' (BMP, 1 UTF-16)
        val extB = "\uD840\uDC00" // U+20000
        val ji = "\uD842\uDFB7" // U+20BB7
        val text = "写${extB}${ji}好"
        assertEquals(6, text.length) // UTF-16 code units
        assertEquals(4, text.codePointCount(0, text.length))

        val rExtB = CandidateText.codePointRangeToUtf16(text, 1, 2)
        assertEquals(1 until 3, rExtB)
        assertEquals(extB, text.substring(rExtB!!.first, rExtB.last + 1))

        val rBoth = CandidateText.codePointRangeToUtf16(text, 1, 3)
        assertEquals(1 until 5, rBoth)
        assertEquals(extB + ji, text.substring(rBoth!!.first, rBoth.last + 1))

        val rTail = CandidateText.codePointRangeToUtf16(text, 3, 4)
        assertEquals(5 until 6, rTail)
        assertEquals("好", text.substring(rTail!!.first, rTail.last + 1))

        // Out-of-bounds, negative start, inverted, and empty inputs never throw.
        assertEquals(0 until 3, CandidateText.codePointRangeToUtf16(text, -5, 2))
        assertEquals(5 until 6, CandidateText.codePointRangeToUtf16(text, 3, 99))
        assertNull(CandidateText.codePointRangeToUtf16(text, 4, 5))
        assertNull(CandidateText.codePointRangeToUtf16(text, 2, 2))
        assertNull(CandidateText.codePointRangeToUtf16(text, 3, 1))
        assertNull(CandidateText.codePointRangeToUtf16("", 0, 1))
    }

    @Test
    fun applyDiffRangesHandlesSurrogatesMergesOverlapsAndRespectsCandidateIndexCap() {
        val extB = "\uD840\uDC00"
        val item = "我${extB}代码"

        // #1 (index 0) is never diff-highlighted.
        assertEquals(
            emptyList<TextSegment>(),
            CandidateText.applyDiffRanges(item, null, listOf(DiffRange(1, 2)), candidateIndex = 0),
        )

        // #2 (index 1) highlights the 4-byte CJK Ext B character cleanly without splitting surrogates.
        assertEquals(
            listOf(
                TextSegment("我", null),
                TextSegment(extB, TextSegment.ROLE_DIFF),
                TextSegment("代码", null),
            ),
            CandidateText.applyDiffRanges(item, null, listOf(DiffRange(1, 2)), candidateIndex = 1),
        )

        // Unsorted, overlapping, and adjacent ranges are sorted and merged cleanly.
        assertEquals(
            listOf(
                TextSegment("我", null),
                TextSegment("${extB}代", TextSegment.ROLE_DIFF),
                TextSegment("码", null),
            ),
            CandidateText.applyDiffRanges(
                item,
                null,
                listOf(DiffRange(2, 3), DiffRange(1, 2), DiffRange(1, 3)),
                candidateIndex = 2,
            ),
        )

        // Beyond #5 (index > MAX_DIFF_HIGHLIGHT_INDEX) is suppressed by default.
        assertEquals(
            emptyList<TextSegment>(),
            CandidateText.applyDiffRanges(
                item,
                null,
                listOf(DiffRange(1, 2)),
                candidateIndex = CandidateText.MAX_DIFF_HIGHLIGHT_INDEX + 1,
            ),
        )

        // Existing pinyin hint segments always take priority over diff ranges.
        assertEquals(
            pingguo,
            CandidateText.applyDiffRanges("苹果", pingguo, listOf(DiffRange(0, 1)), candidateIndex = 1),
        )
    }

    @Test
    fun mergeWindowSegmentsTracksAbsoluteOffsetAcrossPages() {
        val page0 = CandidateText.mergeWindowSegments(
            items = listOf("写个代码", "写例代码"),
            existingSegments = emptyList(),
            diffRanges = listOf(emptyList(), listOf(DiffRange(1, 2))),
            offset = 0,
        )
        assertEquals(emptyList<TextSegment>(), page0[0])
        assertEquals(
            listOf(TextSegment("写", null), TextSegment("例", TextSegment.ROLE_DIFF), TextSegment("代码", null)),
            page0[1],
        )

        // Appended page starting at offset 10 is past #5, so diff ranges are suppressed cleanly.
        val pageLater = CandidateText.mergeWindowSegments(
            items = listOf("写例代码"),
            existingSegments = emptyList(),
            diffRanges = listOf(listOf(DiffRange(1, 2))),
            offset = 10,
        )
        assertEquals(listOf(emptyList<TextSegment>()), pageLater)
    }
}
