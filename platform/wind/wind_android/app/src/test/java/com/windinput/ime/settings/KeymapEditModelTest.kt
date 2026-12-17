package com.windinput.ime.settings

import com.windinput.ime.keyboard.KeyAction
import com.windinput.ime.keyboard.KeyDef
import com.windinput.ime.keyboard.keymap.Gesture
import com.windinput.ime.keyboard.keymap.GestureOverride
import com.windinput.ime.keyboard.keymap.KeyOutput
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class KeymapEditModelTest {
    @Test
    fun outputRoundTripPerKind() {
        for ((kind, input) in listOf(
            EditKind.TEXT to "《",
            EditKind.TEXT to "……",
            EditKind.TEMPLATE to "今天{date_cn}",
            EditKind.PHRASE to "rq",
            EditKind.FUNC to "paste",
        )) {
            val o = KeymapEdit.output(kind, input)
            assertEquals(kind, KeymapEdit.kindOf(o))
            assertEquals(input, KeymapEdit.inputOf(o))
        }
    }

    @Test
    fun emptyInputNoneAndUnknownFuncGiveNoOverride() {
        assertNull(KeymapEdit.output(EditKind.NONE, "x"))
        assertNull(KeymapEdit.output(EditKind.TEXT, ""))
        assertNull(KeymapEdit.output(EditKind.FUNC, "format_disk"))
        assertNull(KeymapEdit.output(EditKind.FUNC, "history")) // 白名单里有但未实现
    }

    @Test
    fun funcChoicesAreAllImplementedAndLabelled() {
        for (f in KeymapEdit.FUNC_CHOICES) {
            assertTrue(f, f in com.windinput.ime.keyboard.keymap.KeymapMerge.IMPLEMENTED_FUNCS)
            assertTrue(f, com.windinput.ime.keyboard.keymap.KeymapMerge.funcLabel(f) != f)
        }
    }

    @Test
    fun bubbleStringIsPerCharDedupedAndTrimmed() {
        val items = KeymapEdit.bubbleFromString(" 《 》，《 ")
        assertEquals(listOf("《", "》", "，"), items.map { KeymapEdit.inputOf(it) })
        assertEquals("《》，", KeymapEdit.bubbleToString(items))
        assertTrue(KeymapEdit.bubbleFromString("  ").isEmpty())
    }

    @Test
    fun withGestureAddsRemovesAndPrunesEmptyKeys() {
        var e = emptyMap<String, Map<Gesture, GestureOverride>>()
        e = KeymapEdit.withGesture(e, "z", Gesture.SWIPE_UP, GestureOverride(output = KeyOutput.Text("《")))
        e = KeymapEdit.withGesture(e, "z", Gesture.SWIPE_DOWN, GestureOverride(output = KeyOutput.Func("cut")))
        assertEquals(setOf(Gesture.SWIPE_UP, Gesture.SWIPE_DOWN), e.getValue("z").keys)
        e = KeymapEdit.withGesture(e, "z", Gesture.SWIPE_UP, null)
        assertEquals(setOf(Gesture.SWIPE_DOWN), e.getValue("z").keys)
        e = KeymapEdit.withGesture(e, "z", Gesture.SWIPE_DOWN, null)
        assertTrue(e.isEmpty())
    }

    @Test
    fun editableKeys() {
        assertTrue(KeymapEdit.editable(KeyDef("z", KeyAction.Text('z'), id = "z")))
        assertTrue(KeymapEdit.editable(KeyDef("空格", KeyAction.Space, id = "space")))
        assertFalse(KeymapEdit.editable(KeyDef("⌫", KeyAction.Backspace, id = "backspace")))
        assertFalse(KeymapEdit.editable(KeyDef("", KeyAction.Spacer, id = "spacer")))
        assertFalse(KeymapEdit.editable(KeyDef("z", KeyAction.Text('z'))))
    }

    @Test
    fun tapEditableRestrictsToSafeBottomAndPunctuationKeys() {
        assertTrue(KeymapEdit.tapEditable(KeyDef(",", KeyAction.Text(','), id = "comma")))
        assertTrue(KeymapEdit.tapEditable(KeyDef("符号", KeyAction.SymbolPage, id = "symbol_page")))
        assertTrue(KeymapEdit.tapEditable(KeyDef("123", KeyAction.SwitchSymbols, id = "switch_symbols")))
        assertFalse(KeymapEdit.tapEditable(KeyDef("a", KeyAction.Text('a'), id = "a")))
        assertFalse(KeymapEdit.tapEditable(KeyDef("空格", KeyAction.Space, id = "space")))
        assertFalse(KeymapEdit.tapEditable(KeyDef("中英", KeyAction.SwitchLang, id = "switch_lang")))
        assertFalse(KeymapEdit.tapEditable(KeyDef("换行", KeyAction.Enter, id = "enter")))
    }

    @Test
    fun funcChoicesFrontLoadContextuallyRelevantActions() {
        val comma = KeyDef(",", KeyAction.Text(','), id = "comma")
        assertEquals(listOf("candidate_2", "candidate_3"), KeymapEdit.funcChoicesFor(comma, Gesture.TAP).take(2))
        val num = KeyDef("123", KeyAction.SwitchSymbols, id = "switch_symbols")
        assertEquals(listOf("symbol_layer", "number_pad", "symbol_page"), KeymapEdit.funcChoicesFor(num, Gesture.TAP, hexLayout = false).take(3))
        assertEquals(listOf("number_pad", "symbol_layer", "symbol_page"), KeymapEdit.funcChoicesFor(num, Gesture.TAP, hexLayout = true).take(3))
        val space = KeyDef("空格", KeyAction.Space, id = "space")
        assertEquals(listOf("candidate_2", "candidate_3"), KeymapEdit.funcChoicesFor(space, Gesture.SWIPE_UP).take(2))
        assertEquals(KeymapEdit.FUNC_CHOICES.toSet(), KeymapEdit.funcChoicesFor(comma, Gesture.TAP).toSet())
    }

    @Test
    fun tapHintExplainsConditionalCandidateSelectAndNumberPage() {
        val comma = KeyDef(",", KeyAction.Text(','), id = "comma")
        assertTrue(KeymapEdit.tapHint(comma, KeyOutput.Func("candidate_2"))!!.contains("第二候选"))
        assertTrue(KeymapEdit.tapHint(comma, null)!!.contains("平时仍输入"))
        val merged = KeyDef(",", KeyAction.Text(','), enText = '.', id = "merged_punct")
        assertTrue(KeymapEdit.tapHint(merged, KeyOutput.Func("candidate_2"))!!.contains("，/ ."))
        val num = KeyDef("123", KeyAction.SwitchSymbols, id = "switch_symbols")
        assertTrue(KeymapEdit.tapHint(num, null, hexLayout = false)!!.contains("全数"))
        assertTrue(KeymapEdit.tapHint(num, null, hexLayout = true)!!.contains("九数"))
        assertTrue(KeymapEdit.tapHint(num, KeyOutput.Func("symbol_layer"))!!.contains("全键盘数字"))
        assertTrue(KeymapEdit.tapHint(num, KeyOutput.Func("number_pad"))!!.contains("九宫数字"))
    }

    @Test
    fun sectionTitleAndA11yNamesAreDescriptive() {
        val baseSym = KeyDef("符号", KeyAction.SymbolPage, id = "symbol_page")
        val editedSym = baseSym.copy(label = "剪贴板", tapOut = KeyOutput.Func("clipboard"))
        assertEquals("「符号」键（当前：剪贴板）", KeymapEdit.keySectionTitle(baseSym, editedSym))
        val merged = KeyDef(",", KeyAction.Text(','), enText = '.', id = "merged_punct")
        assertEquals("「，。」合一键", KeymapEdit.keySectionTitle(merged, merged))
        assertEquals("逗号句号合一键", KeymapEdit.keyA11yName(merged, editable = true))
        assertEquals("删除，不可编辑", KeymapEdit.keyA11yName(KeyDef("⌫", KeyAction.Backspace, id = "backspace"), editable = false))
        assertEquals("上档", KeymapEdit.keyA11yName(KeyDef("⇧", KeyAction.Shift, id = "shift"), editable = true))
    }

    @Test
    fun entrySummaryCoversAllStates() {
        assertEquals("底行排法、点按与滑动长按手势", KeymapEdit.entrySummary(0, 0))
        assertEquals("已自定义 2 个键", KeymapEdit.entrySummary(2, 0))
        assertEquals("已调整底行排法", KeymapEdit.entrySummary(0, 1))
        assertEquals("已调整底行排法 · 4 个键", KeymapEdit.entrySummary(4, 1))
    }

    @Test
    fun resetDialogTextListsSettingsAndKeys() {
        assertEquals(
            "以下内容将回到默认值：改过的 1 项设置（字母页底行）。",
            KeymapEdit.resetDialogText(listOf("字母页底行"), 0),
        )
        assertEquals(
            "以下内容将回到默认值：自定义的 3 个键。手写的 keymap.toml 不受影响。",
            KeymapEdit.resetDialogText(emptyList(), 3),
        )
        assertEquals(
            "以下内容将回到默认值：改过的 1 项设置（字母页底行），自定义的 2 个键。手写的 keymap.toml 不受影响。",
            KeymapEdit.resetDialogText(listOf("字母页底行"), 2),
        )
        assertEquals(
            "以下内容将回到默认值：改过的 6 项设置（A、B、C、D、E 等）。",
            KeymapEdit.resetDialogText(listOf("A", "B", "C", "D", "E", "F"), 0),
        )
    }
}
