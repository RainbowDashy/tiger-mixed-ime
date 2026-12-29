package com.windinput.ime.panels

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class ExpandedCandidateLayoutTest {

    @Test
    fun spanAdaptsFromFourColumnsToFullRow() {
        val availW = 1080f

        // 短单字/2字词 → 4 列（span = 3）
        assertEquals(3, ExpandedCandidateLayout.spanForItem(itemTotalWidthPx = 180f, availWidthPx = availW))
        // 4 字词 → 3 列（span = 4）
        assertEquals(4, ExpandedCandidateLayout.spanForItem(itemTotalWidthPx = 320f, availWidthPx = availW))
        // 6~7 字短句 → 2 列（span = 6）
        assertEquals(6, ExpandedCandidateLayout.spanForItem(itemTotalWidthPx = 480f, availWidthPx = availW))
        // 长整句 → 独占整行（span = 12）
        assertEquals(
            ExpandedCandidateLayout.TOTAL_SPAN,
            ExpandedCandidateLayout.spanForItem(itemTotalWidthPx = 720f, availWidthPx = availW),
        )
    }

    @Test
    fun fullRowTextSizeShrinksDownToFloorBeforeWrapping() {
        val availW = 960f

        // 一行放得下保持 18dp
        assertEquals(
            ExpandedCandidateLayout.BASE_TEXT_DP,
            ExpandedCandidateLayout.fullRowTextSizeDp(singleLineWidthPx = 700f, availTextWidthPx = availW),
            0.01f,
        )

        // 略超一行：平滑缩字
        val midDp = ExpandedCandidateLayout.fullRowTextSizeDp(singleLineWidthPx = 1100f, availTextWidthPx = availW)
        assertTrue(midDp >= ExpandedCandidateLayout.MIN_FULL_ROW_DP && midDp < ExpandedCandidateLayout.BASE_TEXT_DP)

        // 极长句：钳在 14dp（其余交给 TextView 自动换行）
        assertEquals(
            ExpandedCandidateLayout.MIN_FULL_ROW_DP,
            ExpandedCandidateLayout.fullRowTextSizeDp(singleLineWidthPx = 2400f, availTextWidthPx = availW),
            0.01f,
        )
    }
}
