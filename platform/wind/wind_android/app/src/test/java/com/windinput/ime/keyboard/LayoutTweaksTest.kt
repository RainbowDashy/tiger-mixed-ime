package com.windinput.ime.keyboard

import com.windinput.ime.service.EditorFieldScene
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test

class LayoutTweaksTest {

    private val letters = KeyboardLayouts.qwerty

    private fun bottom(mode: String) =
        LayoutTweaks.apply(letters, KeyboardLayer.LETTERS, mode, LayoutTweaks.NUMBER_FULL).last()

    private fun total(row: List<KeyDef>) = row.sumOf { it.widthWeight.toDouble() }

    private fun actions(row: List<KeyDef>) = row.map { it.action }

    @Test
    fun splitIsUntouched() {
        val out = LayoutTweaks.apply(letters, KeyboardLayer.LETTERS, LayoutTweaks.BOTTOM_SPLIT, LayoutTweaks.NUMBER_FULL)
        assertEquals(letters, out)
    }

    @Test
    fun symMergesCommaPeriodIntoOneKey() {
        val row = bottom(LayoutTweaks.BOTTOM_SYM)
        assertEquals(
            listOf(
                KeyAction.SymbolPage, KeyAction.SwitchSymbols, KeyAction.Text(','),
                KeyAction.Space, KeyAction.SwitchLang, KeyAction.Enter,
            ),
            actions(row),
        )
        val merged = row[2]
        assertEquals('.', merged.swipeUp)
        assertEquals('.', merged.textFor(english = true))
        assertEquals(total(letters.last()), total(row), 1e-4)
    }

    @Test
    fun mergeAlsoFoldsSymbolKeyIntoNumberKey() {
        val row = bottom(LayoutTweaks.BOTTOM_MERGE)
        assertEquals(
            listOf(
                KeyAction.SwitchSymbols, KeyAction.Text(','),
                KeyAction.Space, KeyAction.SwitchLang, KeyAction.Enter,
            ),
            actions(row),
        )
        assertEquals(total(letters.last()), total(row), 1e-4)
        // 123 键吃掉符号键的宽度，空格仍是最宽的
        assertTrue(row.maxBy { it.widthWeight }.action == KeyAction.Space)
    }

    @Test
    fun customBottomRowIsLeftAlone() {
        val custom = listOf(
            KeyDef("空格", KeyAction.Space),
            KeyDef("换行", KeyAction.Enter),
        )
        assertSame(custom, LayoutTweaks.bottomRow(custom, LayoutTweaks.BOTTOM_MERGE))
    }

    @Test
    fun otherRowsAndLayersKeepTheirShape() {
        val out = LayoutTweaks.apply(letters, KeyboardLayer.LETTERS, LayoutTweaks.BOTTOM_MERGE, LayoutTweaks.NUMBER_FULL)
        assertEquals(letters.dropLast(1), out.dropLast(1))
        assertEquals(
            KeyboardLayouts.symbols,
            LayoutTweaks.apply(KeyboardLayouts.symbols, KeyboardLayer.SYMBOLS, LayoutTweaks.BOTTOM_MERGE, LayoutTweaks.NUMBER_PAD9),
        )
    }

    @Test
    fun pad9SwapsSymbolKeyForNumberToggleOnNumberPage() {
        val pad = LayoutTweaks.apply(KeyboardLayouts.number, KeyboardLayer.NUMBER, LayoutTweaks.BOTTOM_SPLIT, LayoutTweaks.NUMBER_PAD9)
        val keys = pad.flatten()
        assertFalse(keys.any { it.action == KeyAction.SymbolPage })
        assertTrue(keys.any { it.action == KeyAction.NumberPad && it.label == "123" })
        // 默认（全键盘数字）数字页原样
        assertEquals(
            KeyboardLayouts.number,
            LayoutTweaks.apply(KeyboardLayouts.number, KeyboardLayer.NUMBER, LayoutTweaks.BOTTOM_SPLIT, LayoutTweaks.NUMBER_FULL),
        )
    }

    @Test
    fun fieldSceneLeavesNormalAndNonLetterLayersUntouched() {
        assertSame(letters, LayoutTweaks.applyFieldScene(letters, KeyboardLayer.LETTERS, EditorFieldScene.NORMAL, isHex = false))
        assertSame(
            KeyboardLayouts.symbols,
            LayoutTweaks.applyFieldScene(KeyboardLayouts.symbols, KeyboardLayer.SYMBOLS, EditorFieldScene.URI, isHex = false),
        )
        assertSame(
            KeyboardLayouts.number,
            LayoutTweaks.applyFieldScene(KeyboardLayouts.number, KeyboardLayer.NUMBER, EditorFieldScene.EMAIL, isHex = true),
        )
    }

    @Test
    fun uriOverridesQwertySplitAndMergedPreservingWeights() {
        val splitOut = LayoutTweaks.applyFieldScene(letters, KeyboardLayer.LETTERS, EditorFieldScene.URI, isHex = false)
        assertEquals(letters.dropLast(1), splitOut.dropLast(1))
        val splitRow = splitOut.last()
        assertEquals(total(letters.last()), total(splitRow), 1e-4)
        val comma = splitRow.first { it.id == "comma" }
        val period = splitRow.first { it.id == "period" }
        assertEquals(KeyAction.Commit("/"), comma.action)
        assertNull(comma.swipeUp)
        assertNull(comma.enText)
        assertEquals(listOf("/", ":", "?", "&", "=", "-", "_"), comma.longPressItems)
        assertEquals(KeyAction.Commit("."), period.action)
        assertNull(period.swipeUp)
        assertEquals(listOf(".", ".com", ".cn", ".org", ".net", ".io", "/"), period.longPressItems)

        for (mode in listOf(LayoutTweaks.BOTTOM_SYM, LayoutTweaks.BOTTOM_MERGE)) {
            val base = LayoutTweaks.apply(letters, KeyboardLayer.LETTERS, mode, LayoutTweaks.NUMBER_FULL)
            val mergedOut = LayoutTweaks.applyFieldScene(base, KeyboardLayer.LETTERS, EditorFieldScene.URI, isHex = false)
            assertEquals(total(base.last()), total(mergedOut.last()), 1e-4)
            val mp = mergedOut.last().first { it.id == "merged_punct" }
            assertEquals(KeyAction.Commit("."), mp.action)
            assertEquals('/', mp.swipeUp)
            assertEquals("", mp.longPress)
            assertNull(mp.enText)
            assertNull(mp.enSwipeUp)
            assertEquals(listOf(".", "/", ".com", ".cn", ".org", ".net", ":", "?"), mp.longPressItems)
            assertEquals(base.last().first { it.id == "merged_punct" }.widthWeight, mp.widthWeight, 1e-4f)
        }
    }

    @Test
    fun emailOverridesQwertySplitAndMergedPreservingWeights() {
        val splitOut = LayoutTweaks.applyFieldScene(letters, KeyboardLayer.LETTERS, EditorFieldScene.EMAIL, isHex = false)
        val splitRow = splitOut.last()
        assertEquals(total(letters.last()), total(splitRow), 1e-4)
        val comma = splitRow.first { it.id == "comma" }
        val period = splitRow.first { it.id == "period" }
        assertEquals(KeyAction.Commit("@"), comma.action)
        assertEquals(listOf("@", "_", "-", ".", "+"), comma.longPressItems)
        assertEquals(KeyAction.Commit("."), period.action)
        assertEquals(listOf(".", ".com", ".cn", ".net", ".org", "@qq.com", "@gmail.com", "@163.com"), period.longPressItems)

        val base = LayoutTweaks.apply(letters, KeyboardLayer.LETTERS, LayoutTweaks.BOTTOM_SYM, LayoutTweaks.NUMBER_FULL)
        val mergedOut = LayoutTweaks.applyFieldScene(base, KeyboardLayer.LETTERS, EditorFieldScene.EMAIL, isHex = false)
        assertEquals(total(base.last()), total(mergedOut.last()), 1e-4)
        val mp = mergedOut.last().first { it.id == "merged_punct" }
        assertEquals(KeyAction.Commit("@"), mp.action)
        assertEquals('.', mp.swipeUp)
        assertEquals(listOf("@", ".", ".com", ".cn", "_", "-"), mp.longPressItems)
        assertEquals(base.last().first { it.id == "merged_punct" }.widthWeight, mp.widthWeight, 1e-4f)
    }

    @Test
    fun uriAndEmailOverrideHexBeforeAndAfterLeftHandMirroring() {
        val hexRowsList = listOf(
            "normal" to KeyboardLayouts.hex,
            "left_mirrored" to HexGeometry.mirrorRowsForLeftHand(KeyboardLayouts.hex),
        )
        for ((tag, rows) in hexRowsList) {
            val uriRow = LayoutTweaks.applyFieldScene(rows, KeyboardLayer.LETTERS, EditorFieldScene.URI, isHex = true).last()
            val uComma = uriRow.first { it.id == "comma" }
            val uPeriod = uriRow.first { it.id == "period" }
            assertEquals("$tag uri comma", KeyAction.Commit("/"), uComma.action)
            assertEquals("$tag uri comma swipe", ':', uComma.swipeUp)
            assertEquals("$tag uri comma items", listOf("/", ":", "?", "&", "=", "-", "_"), uComma.longPressItems)
            assertEquals("$tag uri period", KeyAction.Commit("."), uPeriod.action)
            assertEquals("$tag uri period swipe", '?', uPeriod.swipeUp)
            assertEquals("$tag uri period items", listOf(".", ".com", ".cn", ".org", ".net", ".io"), uPeriod.longPressItems)

            val emailRow = LayoutTweaks.applyFieldScene(rows, KeyboardLayer.LETTERS, EditorFieldScene.EMAIL, isHex = true).last()
            val eComma = emailRow.first { it.id == "comma" }
            val ePeriod = emailRow.first { it.id == "period" }
            assertEquals("$tag email comma", KeyAction.Commit("@"), eComma.action)
            assertEquals("$tag email comma swipe", '_', eComma.swipeUp)
            assertEquals("$tag email comma items", listOf("@", "_", "-", "+", ","), eComma.longPressItems)
            assertEquals("$tag email period", KeyAction.Commit("."), ePeriod.action)
            assertEquals("$tag email period swipe", '-', ePeriod.swipeUp)
            assertEquals("$tag email period items", listOf(".", ".com", ".cn", ".net", ".org", "@gmail.com", "@qq.com"), ePeriod.longPressItems)
        }
    }
}
