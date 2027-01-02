package com.windinput.ime.keyboard

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class CandidateBarLayoutTest {

    @Test
    fun normalizeModeFallsBackToSmart() {
        assertEquals(CandidateBarLayout.MODE_SMART, CandidateBarLayout.normalizeMode(null))
        assertEquals(CandidateBarLayout.MODE_SMART, CandidateBarLayout.normalizeMode(""))
        assertEquals(CandidateBarLayout.MODE_SMART, CandidateBarLayout.normalizeMode("unknown"))
        assertEquals(CandidateBarLayout.MODE_HORIZONTAL, CandidateBarLayout.normalizeMode("horizontal"))
        assertEquals(CandidateBarLayout.MODE_VERTICAL, CandidateBarLayout.normalizeMode("vertical"))
    }

    @Test
    fun barDimsStayConstantPerModeAndRespectInlineAndOrientation() {
        // horizontal preserves legacy 19 + 38 / 0 + 42
        assertEquals(19f to 38f, CandidateBarLayout.barDims("horizontal", inlinePreedit = false, landscape = false))
        assertEquals(0f to 42f, CandidateBarLayout.barDims("horizontal", inlinePreedit = true, landscape = false))

        // smart gives compact 2-row room in portrait and tighter room in landscape
        val (smartPre, smartMain) = CandidateBarLayout.barDims("smart", inlinePreedit = false, landscape = false)
        assertTrue(smartMain >= 50f)
        assertTrue(smartPre > 0f)
        val (_, smartLandMain) = CandidateBarLayout.barDims("smart", inlinePreedit = false, landscape = true)
        assertTrue(smartLandMain < smartMain)

        // vertical gives 3-row room in portrait, 2-row in landscape
        val (_, vertMain) = CandidateBarLayout.barDims("vertical", inlinePreedit = false, landscape = false)
        assertEquals(3, CandidateBarLayout.verticalVisibleRows("vertical", (vertMain * 3f).toInt(), density = 3f))
        val (_, vertLandMain) = CandidateBarLayout.barDims("vertical", inlinePreedit = false, landscape = true)
        assertEquals(2, CandidateBarLayout.verticalVisibleRows("vertical", (vertLandMain * 3f).toInt(), density = 3f))
        assertEquals(2, CandidateBarLayout.verticalVisibleRows("smart", (smartMain * 3f).toInt(), density = 3f))

        // oneHandVertical in portrait locks constant single-line 0 + 42dp across all modes
        for (m in listOf("smart", "horizontal", "vertical")) {
            assertEquals(0f to 42f, CandidateBarLayout.barDims(m, inlinePreedit = false, landscape = false, oneHandVertical = true))
            assertEquals(0f to 42f, CandidateBarLayout.barDims(m, inlinePreedit = true, landscape = false, oneHandVertical = true))
        }
        // Landscape ignores oneHandVertical override
        assertEquals(16f to 44f, CandidateBarLayout.barDims("smart", inlinePreedit = false, landscape = true, oneHandVertical = true))
    }

    @Test
    fun smartModeStaysHorizontalForShortWordsAndSwitchesVerticalForLongSentences() {
        val viewport = 948f // ~316dp @ 3x

        // 1~4 字短词：保持横排
        assertFalse(
            CandidateBarLayout.shouldUseVertical(
                mode = CandidateBarLayout.MODE_SMART,
                candidateCount = 5,
                firstItemWidthPx = 220f,
                secondItemWidthPx = 220f,
                viewportWidthPx = viewport,
            ),
        )

        // 只有 1 条长句：留横排居中显示+动态缩字，不浪费半行空白
        assertFalse(
            CandidateBarLayout.shouldUseVertical(
                mode = CandidateBarLayout.MODE_SMART,
                candidateCount = 1,
                firstItemWidthPx = 700f,
                secondItemWidthPx = 0f,
                viewportWidthPx = viewport,
            ),
        )

        // 2 条以上且首条超过半屏宽：切 2 行竖排
        assertTrue(
            CandidateBarLayout.shouldUseVertical(
                mode = CandidateBarLayout.MODE_SMART,
                candidateCount = 3,
                firstItemWidthPx = 520f,
                secondItemWidthPx = 500f,
                viewportWidthPx = viewport,
            ),
        )

        // 2 条以上且首条较长（>36%）并使前两条放不下同一行：切 2 行竖排
        assertTrue(
            CandidateBarLayout.shouldUseVertical(
                mode = CandidateBarLayout.MODE_SMART,
                candidateCount = 2,
                firstItemWidthPx = 420f,
                secondItemWidthPx = 560f,
                viewportWidthPx = viewport,
            ),
        )

        // 强制横排 / 强制竖排不受长度影响
        assertFalse(
            CandidateBarLayout.shouldUseVertical(
                mode = CandidateBarLayout.MODE_HORIZONTAL,
                candidateCount = 5,
                firstItemWidthPx = 900f,
                secondItemWidthPx = 900f,
                viewportWidthPx = viewport,
            ),
        )
        assertTrue(
            CandidateBarLayout.shouldUseVertical(
                mode = CandidateBarLayout.MODE_VERTICAL,
                candidateCount = 1,
                firstItemWidthPx = 80f,
                secondItemWidthPx = 0f,
                viewportWidthPx = viewport,
            ),
        )
    }

    @Test
    fun horizontalFitKeepsBaseSizeForShortWordsAndShrinksSmoothlyForLongCandidates() {
        val density = 3f
        val basePx = 21f * density
        val minPx = CandidateBarLayout.MIN_HORIZONTAL_SP * density
        val viewport = 316f * density
        val normalPad = 14f * density
        val compactPad = 9f * density

        // 短词保持用户基准字号与常规内边距
        val shortFit = CandidateBarLayout.computeHorizontalFit(
            baseTextPx = basePx,
            minTextPx = minPx,
            candidateCount = 5,
            firstTextWidthPx = 42f * density,
            secondTextWidthPx = 42f * density,
            viewportWidthPx = viewport,
            normalPadHPx = normalPad,
            compactPadHPx = compactPad,
        )
        assertEquals(basePx, shortFit.textSizePx, 0.01f)
        assertEquals(normalPad, shortFit.itemPadHPx, 0.01f)

        // 单条超宽长句：平滑缩字以完整放进视口
        val singleLong = CandidateBarLayout.computeHorizontalFit(
            baseTextPx = basePx,
            minTextPx = minPx,
            candidateCount = 1,
            firstTextWidthPx = 360f * density,
            secondTextWidthPx = 0f,
            viewportWidthPx = viewport,
            normalPadHPx = normalPad,
            compactPadHPx = compactPad,
        )
        assertTrue(singleLong.textSizePx in minPx..basePx)
        assertTrue(singleLong.textSizePx < basePx)
        assertEquals(compactPad, singleLong.itemPadHPx, 0.01f)

        // 两条中等长句：平滑缩字争取两条同屏，且不跌破下限
        val pairLong = CandidateBarLayout.computeHorizontalFit(
            baseTextPx = basePx,
            minTextPx = minPx,
            candidateCount = 3,
            firstTextWidthPx = 210f * density,
            secondTextWidthPx = 210f * density,
            viewportWidthPx = viewport,
            normalPadHPx = normalPad,
            compactPadHPx = compactPad,
        )
        assertTrue(pairLong.textSizePx >= minPx && pairLong.textSizePx < basePx)
        assertEquals(compactPad, pairLong.itemPadHPx, 0.01f)

        // 短首条 + 超宽次条：保护首条与整行字号不被次条拖小
        val shortFirstHugeSecond = CandidateBarLayout.computeHorizontalFit(
            baseTextPx = basePx,
            minTextPx = minPx,
            candidateCount = 5,
            firstTextWidthPx = 21f * density,
            secondTextWidthPx = 400f * density,
            viewportWidthPx = viewport,
            normalPadHPx = normalPad,
            compactPadHPx = compactPad,
        )
        assertEquals(basePx, shortFirstHugeSecond.textSizePx, 0.01f)
        assertEquals(normalPad, shortFirstHugeSecond.itemPadHPx, 0.01f)

        // 两条超长句：钳在 minPx 下限
        val pairHuge = CandidateBarLayout.computeHorizontalFit(
            baseTextPx = basePx,
            minTextPx = minPx,
            candidateCount = 3,
            firstTextWidthPx = 500f * density,
            secondTextWidthPx = 500f * density,
            viewportWidthPx = viewport,
            normalPadHPx = normalPad,
            compactPadHPx = compactPad,
        )
        assertEquals(minPx, pairHuge.textSizePx, 0.01f)
    }

    @Test
    fun verticalRowTextSizeRespectsRowHeightAndShrinksOverflowingSentences() {
        val density = 3f
        val basePx = 21f * density
        val minPx = CandidateBarLayout.MIN_VERTICAL_SP * density
        val rowH = 26f * density // 2-row smart vertical row height
        val availW = 292f * density

        // 短行受行高 0.66x 约束（约 17.16sp），不会上下裁切
        val shortRow = CandidateBarLayout.computeVerticalRowTextSizePx(
            baseTextPx = basePx,
            minTextPx = minPx,
            rowHeightPx = rowH,
            rawTextWidthAtMaxPx = 120f * density,
            availWidthPx = availW,
        )
        assertEquals(rowH * 0.66f, shortRow, 0.01f)

        // 超宽长句按比例缩到刚好塞满一整行
        val longRow = CandidateBarLayout.computeVerticalRowTextSizePx(
            baseTextPx = basePx,
            minTextPx = minPx,
            rowHeightPx = rowH,
            rawTextWidthAtMaxPx = 360f * density,
            availWidthPx = availW,
        )
        assertTrue(longRow >= minPx && longRow < shortRow)
        assertEquals(shortRow * (availW / (360f * density)), longRow, 0.05f)

        // 极长句钳在 minPx
        val hugeRow = CandidateBarLayout.computeVerticalRowTextSizePx(
            baseTextPx = basePx,
            minTextPx = minPx,
            rowHeightPx = rowH,
            rawTextWidthAtMaxPx = 800f * density,
            availWidthPx = availW,
        )
        assertEquals(minPx, hugeRow, 0.01f)
    }

    @Test
    fun rightAlignedHorizontalAnchorsFirstCandidateOnRightEdgeAndMapsTouchesSymmetrically() {
        val vw = 900f

        // scroll=0 时，第一候选 [0, 120] 紧贴最右端 [780, 900]，第二候选 [120, 260] 在其左侧 [640, 780]
        assertEquals(780f to 900f, CandidateBarLayout.horizontalScreenSpan(0f, 120f, 0f, vw, rightAligned = true))
        assertEquals(640f to 780f, CandidateBarLayout.horizontalScreenSpan(120f, 260f, 0f, vw, rightAligned = true))

        // 右滑（scroll=100）后，左侧更多候选进入视口
        assertEquals(880f to 1000f, CandidateBarLayout.horizontalScreenSpan(0f, 120f, 100f, vw, rightAligned = true))
        assertEquals(740f to 880f, CandidateBarLayout.horizontalScreenSpan(120f, 260f, 100f, vw, rightAligned = true))

        // 命中换算与屏幕区间互逆
        val hitFirst = CandidateBarLayout.horizontalContentPos(viewX = 850f, scrollOffset = 0f, viewportWidth = vw, rightAligned = true)
        assertTrue(hitFirst in 0f..120f)
        val hitSecond = CandidateBarLayout.horizontalContentPos(viewX = 700f, scrollOffset = 0f, viewportWidth = vw, rightAligned = true)
        assertTrue(hitSecond in 120f..260f)

        // 左对齐/常规模式保持经典 LTR
        assertEquals(0f to 120f, CandidateBarLayout.horizontalScreenSpan(0f, 120f, 0f, vw, rightAligned = false))
        assertEquals(50f, CandidateBarLayout.horizontalContentPos(viewX = 50f, scrollOffset = 0f, viewportWidth = vw, rightAligned = false), 0.01f)
    }
}
