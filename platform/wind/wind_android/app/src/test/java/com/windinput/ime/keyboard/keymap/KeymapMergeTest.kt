package com.windinput.ime.keyboard.keymap

import com.windinput.ime.keyboard.KeyAction
import com.windinput.ime.keyboard.KeyDef
import com.windinput.ime.keyboard.KeyboardLayer
import com.windinput.ime.keyboard.KeyboardLayouts
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test

class KeymapMergeTest {
    private val rows = KeyboardLayouts.qwerty

    private fun key(rows: List<List<KeyDef>>, id: String) = rows.flatten().first { it.id == id }

    private fun merge(toml: String, warns: MutableList<String> = mutableListOf()): List<List<KeyDef>> =
        KeymapMerge.apply(rows, KeyboardLayer.LETTERS, KeymapParser.parse(toml)) { warns += it }

    @Test
    fun noOverridesReturnsSameInstance() {
        assertSame(rows, KeymapMerge.apply(rows, KeyboardLayer.LETTERS, KeymapParseResult.EMPTY))
        // 只有别的层的覆盖：本层也原样
        val other = KeymapParser.parse("[layer.symbols.key.x1]\nswipe_up = \"a\"")
        assertSame(rows, KeymapMerge.apply(rows, KeyboardLayer.LETTERS, other))
    }

    @Test
    fun singleCharSwipeUpGoesThroughLegacyPath() {
        val m = merge("[layer.letters.key.z]\nswipe_up = { text = \"《\" }")
        val z = key(m, "z")
        assertEquals('《', z.swipeUp)
        assertNull(z.upOut)
        assertEquals('《', z.swipeFor(english = true))
        // 别的键不受影响
        assertEquals(key(rows, "x"), key(m, "x"))
    }

    @Test
    fun multiCharTextAndFuncUseUpOut() {
        val m = merge(
            """
            [layer.letters.key.z]
            swipe_up = { text = "……" }
            [layer.letters.key.x]
            swipe_up = { func = "paste" }
            """.trimIndent(),
        )
        assertEquals(KeyOutput.Text("……"), key(m, "z").upOut)
        assertNull(key(m, "z").swipeUp)
        assertEquals(KeyOutput.Func("paste"), key(m, "x").upOut)
    }

    @Test
    fun swipeDownBindsFuncOrChar() {
        val m = merge(
            """
            [layer.letters.key.x]
            swipe_down = { func = "cut" }
            [layer.letters.key.c]
            swipe_down = { char = "-" }
            """.trimIndent(),
        )
        assertEquals(KeyOutput.Func("cut"), key(m, "x").downOut)
        assertEquals(KeyOutput.Char('-'), key(m, "c").downOut)
        // 出厂布局没有下滑
        assertTrue(rows.flatten().all { it.downOut == null })
    }

    @Test
    fun longPressReplacesBubbleChars() {
        val m = merge("[layer.letters.key.comma]\nlong_press = [\"，\", \"；\", \"·\"]")
        assertEquals("，；·", key(m, "comma").longPress)
        val cleared = merge("[layer.letters.key.comma]\nlong_press = []")
        assertEquals("", key(cleared, "comma").longPress)
    }

    @Test
    fun multiCharBubbleItemIsSkippedWithWarning() {
        val warns = mutableListOf<String>()
        val m = merge("[layer.letters.key.comma]\nlong_press = [\"，\", \"……\"]", warns)
        assertEquals("，", key(m, "comma").longPress)
        assertTrue(warns.any { "单个字符" in it })
    }

    @Test
    fun historyFuncIsStillSkippedWithWarning() {
        val warns = mutableListOf<String>()
        val m = merge(
            """
            [layer.letters.key.z]
            swipe_up = { func = "history" }
            """.trimIndent(),
            warns,
        )
        assertEquals(key(rows, "z"), key(m, "z"))
        assertEquals(1, warns.size)
    }

    @Test
    fun templatePhraseAndNewFuncsAreAccepted() {
        val m = merge(
            """
            [layer.letters.key.z]
            swipe_up = { template = "{date}" }
            swipe_down = { phrase = "rq" }
            [layer.letters.key.x]
            swipe_up = { func = "punct_toggle" }
            swipe_down = { func = "one_hand" }
            """.trimIndent(),
        )
        assertEquals(KeyOutput.Template("{date}"), key(m, "z").upOut)
        assertEquals(KeyOutput.Phrase("rq"), key(m, "z").downOut)
        assertEquals(KeyOutput.Func("punct_toggle"), key(m, "x").upOut)
        assertEquals(KeyOutput.Func("one_hand"), key(m, "x").downOut)
    }

    @Test
    fun outputLabels() {
        assertEquals("日期", KeymapMerge.outputLabel(KeyOutput.Template("{date}")))
        assertEquals("rq", KeymapMerge.outputLabel(KeyOutput.Phrase("rq")))
        assertEquals("标点", KeymapMerge.outputLabel(KeyOutput.Func("punct_toggle")))
        assertEquals("次选", KeymapMerge.outputLabel(KeyOutput.Func("candidate_2")))
        assertEquals("重输", KeymapMerge.outputLabel(KeyOutput.Func("clear_input")))
        assertEquals("九数", KeymapMerge.outputLabel(KeyOutput.Func("number_pad")))
        assertEquals("全数", KeymapMerge.outputLabel(KeyOutput.Func("symbol_layer")))
        assertEquals("《", KeymapMerge.outputLabel(KeyOutput.Text("《")))
        assertEquals("全键盘数字", KeymapMerge.outputA11yLabel(KeyOutput.Func("symbol_layer"), chinesePunct = true))
        assertEquals("九宫数字键盘", KeymapMerge.outputA11yLabel(KeyOutput.Func("number_pad"), chinesePunct = true))
        assertEquals("短语 rq", KeymapMerge.outputA11yLabel(KeyOutput.Phrase("rq"), chinesePunct = true))
        assertEquals("use…", KeymapMerge.keycapLabel(KeyOutput.Text("user@example.com")))
    }

    @Test
    fun thirdCandidateIsAnImplementedFunc() {
        assertTrue("candidate_3" in KeymapMerge.IMPLEMENTED_FUNCS)
        assertEquals("三选", KeymapMerge.outputLabel(KeyOutput.Func("candidate_3")))
    }

    @Test
    fun backspaceAndUnknownIdsAreSkipped() {
        val warns = mutableListOf<String>()
        val bs = rows.flatten().first { it.action == KeyAction.Backspace }.id
        val m = merge(
            """
            [layer.letters.key.$bs]
            swipe_down = { func = "undo" }
            [layer.letters.key.nosuchkey]
            swipe_up = "a"
            """.trimIndent(),
            warns,
        )
        assertEquals(rows, m)
        assertEquals(2, warns.size)
    }

    @Test
    fun nonLetterBubbleFollowsOverriddenSwipeUp() {
        // 非字母键的上滑字符兼作长按气泡（布局解析器的约定）；覆盖上滑后气泡一并换掉
        val k = KeyDef("1", KeyAction.Text('1'), swipeUp = '!', longPress = "!", id = "k1")
        val r = KeymapParser.parse("[layer.symbols.key.k1]\nswipe_up = \"~\"")
        val nk = KeymapMerge.apply(listOf(listOf(k)), KeyboardLayer.SYMBOLS, r).flatten().first()
        assertEquals('~', nk.swipeUp)
        assertEquals("~", nk.longPress)
    }

    @Test
    fun hexLayoutAcceptsClearInputAndNumberPadFuncsEndToEnd() {
        val parsed = KeymapParser.parse(
            """
            [layer.letters.key.space]
            swipe_down = { func = "clear_input" }
            swipe_up = { func = "number_pad" }
            """.trimIndent(),
        )
        assertTrue(parsed.warnings.toString(), parsed.warnings.isEmpty())
        val warns = mutableListOf<String>()
        val merged = KeymapMerge.apply(KeyboardLayouts.hex, KeyboardLayer.LETTERS, parsed) { warns += it }
        assertTrue(warns.toString(), warns.isEmpty())
        val space = key(merged, "space")
        assertEquals(KeyOutput.Func("clear_input"), space.downOut)
        assertEquals(KeyOutput.Func("number_pad"), space.upOut)
        assertNull(space.swipeUp)
    }

    @Test
    fun safeTapOverridesAuxiliaryAndPunctuationKeys() {
        val warns = mutableListOf<String>()
        val parsed = KeymapParser.parse(
            """
            [layer.letters.key.symbol_page]
            tap = { func = "clipboard" }
            [layer.letters.key.switch_symbols]
            tap = { func = "symbol_layer" }
            [layer.letters.key.comma]
            tap = "、"
            """.trimIndent(),
        )
        val merged = KeymapMerge.apply(rows, KeyboardLayer.LETTERS, parsed) { warns += it }
        assertTrue(warns.toString(), warns.isEmpty())
        val sym = key(merged, "symbol_page")
        assertEquals(KeyOutput.Func("clipboard"), sym.tapOut)
        assertEquals("剪贴板", sym.label)
        val num = key(merged, "switch_symbols")
        assertEquals(KeyOutput.Func("symbol_layer"), num.tapOut)
        assertEquals("123", num.label)
        assertEquals(false, KeymapMerge.prefersNumberPad9(parsed))
        val comma = key(merged, "comma")
        assertEquals(KeyOutput.Text("、"), comma.tapOut)
        assertEquals("、", comma.label)
    }

    @Test
    fun protectedKeysRejectTapOverrideWithWarning() {
        val warns = mutableListOf<String>()
        val merged = merge(
            """
            [layer.letters.key.a]
            tap = "b"
            [layer.letters.key.space]
            tap = { func = "paste" }
            [layer.letters.key.enter]
            tap = { func = "copy" }
            """.trimIndent(),
            warns,
        )
        assertEquals(rows, merged)
        assertEquals(3, warns.size)
        assertTrue(warns.all { "不支持改点按" in it })
    }

    @Test
    fun punctTapCandidateSelectRoutesToTouchBindingsAndPreservesPunctuation() {
        val warns = mutableListOf<String>()
        val parsed = KeymapParser.parse(
            """
            [layer.letters.key.comma]
            tap = { func = "candidate_2" }
            [layer.letters.key.period]
            tap = { func = "candidate_3" }
            """.trimIndent(),
        )
        val merged = KeymapMerge.apply(rows, KeyboardLayer.LETTERS, parsed) { warns += it }
        assertTrue(warns.toString(), warns.isEmpty())
        assertNull(key(merged, "comma").tapOut)
        assertEquals(",", key(merged, "comma").label)
        assertNull(key(merged, "period").tapOut)
        assertEquals(".", key(merged, "period").label)
        assertEquals(",=select:2 .=select:3", KeymapMerge.touchSelectBindings(rows, parsed))
        assertTrue(KeymapMerge.prefersNumberPad9(parsed))
    }

    @Test
    fun symbolsAndNumberLayersProtectReturnAndDigitsFromTapOverrides() {
        val warns = mutableListOf<String>()
        val symParsed = KeymapParser.parse(
            """
            [layer.symbols.key.switch_symbols]
            tap = { func = "clipboard" }
            [layer.symbols.key.1]
            tap = "!"
            """.trimIndent(),
        )
        val symMerged = KeymapMerge.apply(KeyboardLayouts.symbols, KeyboardLayer.SYMBOLS, symParsed) { warns += it }
        assertEquals(KeyboardLayouts.symbols, symMerged)
        assertEquals(2, warns.size)
        assertTrue(warns.all { "不支持改点按" in it })
    }

    @Test
    fun mergedPunctHandlesCandidateSelectAndDirectTapOverride() {
        val symRows = com.windinput.ime.keyboard.LayoutTweaks.apply(
            rows, KeyboardLayer.LETTERS,
            bottomRow = com.windinput.ime.keyboard.LayoutTweaks.BOTTOM_SYM,
            numberPage = com.windinput.ime.keyboard.LayoutTweaks.NUMBER_PAD9,
        )
        val candParsed = KeymapParser.parse("[layer.letters.key.merged_punct]\ntap = { func = \"candidate_2\" }")
        val candMerged = KeymapMerge.apply(symRows, KeyboardLayer.LETTERS, candParsed)
        val mpCand = key(candMerged, "merged_punct")
        assertNull(mpCand.tapOut)
        assertEquals('.', mpCand.enText)
        assertEquals(",=select:2", KeymapMerge.touchSelectBindings(symRows, candParsed))

        val charParsed = KeymapParser.parse("[layer.letters.key.merged_punct]\ntap = \"、\"")
        val charMerged = KeymapMerge.apply(symRows, KeyboardLayer.LETTERS, charParsed)
        val mpChar = key(charMerged, "merged_punct")
        assertEquals(KeyOutput.Text("、"), mpChar.tapOut)
        assertEquals("、", mpChar.label)
        assertNull(mpChar.enText)
        assertEquals("", KeymapMerge.touchSelectBindings(symRows, charParsed))
    }

    @Test
    fun hexPunctuationTapAndNumberPadDefaultsWorkIndependently() {
        val parsed = KeymapParser.parse(
            """
            [layer.letters.key.comma]
            tap = { func = "candidate_2" }
            [layer.letters.key.x3b]
            tap = { func = "candidate_3" }
            """.trimIndent(),
        )
        assertEquals(";=select:3 ,=select:2", KeymapMerge.touchSelectBindings(KeyboardLayouts.hex, parsed))
        assertEquals("⇪", KeymapMerge.outputLabel(KeyOutput.Func("caps_lock")))
        assertEquals(false, KeymapMerge.prefersNumberPad9(KeymapParseResult.EMPTY, defaultPad9 = false))
        assertEquals(false, KeymapMerge.needsNumberLayerToggle(KeymapParseResult.EMPTY, defaultPad9 = false))
        val hexPad9 = KeymapParser.parse("[layer.letters.key.switch_symbols]\ntap = { func = \"number_pad\" }")
        assertEquals(true, KeymapMerge.prefersNumberPad9(hexPad9, defaultPad9 = false))
        assertEquals(true, KeymapMerge.needsNumberLayerToggle(hexPad9, defaultPad9 = false))
        val nonLayer = KeymapParser.parse("[layer.letters.key.switch_symbols]\ntap = { func = \"clipboard\" }")
        assertEquals(false, KeymapMerge.prefersNumberPad9(nonLayer, defaultPad9 = true))
        assertEquals(true, KeymapMerge.needsNumberLayerToggle(nonLayer, defaultPad9 = true))
    }

    @Test
    fun handWrittenKeymapOverridesEditorTapBinding() {
        val editor = KeymapParser.parse("[layer.letters.key.comma]\ntap = { func = \"candidate_2\" }")
        val hand = KeymapParser.parse("[layer.letters.key.comma]\ntap = \"、\"")
        val combined = editor.overlaid(hand)
        val merged = KeymapMerge.apply(rows, KeyboardLayer.LETTERS, combined)
        assertEquals(KeyOutput.Text("、"), key(merged, "comma").tapOut)
        assertEquals("", KeymapMerge.touchSelectBindings(rows, combined))
    }
}
