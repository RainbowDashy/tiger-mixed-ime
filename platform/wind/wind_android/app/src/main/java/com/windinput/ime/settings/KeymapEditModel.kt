package com.windinput.ime.settings

import com.windinput.ime.keyboard.KeyAction
import com.windinput.ime.keyboard.KeyDef
import com.windinput.ime.keyboard.keymap.Gesture
import com.windinput.ime.keyboard.keymap.GestureOverride
import com.windinput.ime.keyboard.keymap.KeyOutput
import com.windinput.ime.keyboard.keymap.KeymapMerge

/** 单键编辑页里一行的「类型」 */
internal enum class EditKind(val label: String) {
    NONE("不改"),
    TEXT("字符 / 文本"),
    TEMPLATE("日期时间"),
    PHRASE("短语"),
    FUNC("功能"),
}

/**
 * 「自定义键位」页的编辑模型：界面状态与 [GestureOverride] 之间的换算。纯函数，JVM 单测直接跑；
 * 页面本身（Compose）只管摆控件。
 */
internal object KeymapEdit {

    /** 功能下拉的可选项（= 已实现的白名单，按常用次序） */
    val FUNC_CHOICES = listOf(
        "select_all", "cut", "copy", "paste", "undo", "redo", "para_start", "para_end",
        "clipboard", "symbol_page", "punct_toggle", "one_hand", "candidate_2", "candidate_3",
        "clear_input", "number_pad", "symbol_layer", "caps_lock",
    ).also { check(KeymapMerge.IMPLEMENTED_FUNCS.containsAll(it)) }

    /** 模板的常用写法（输入框里也可以自己拼，如 `今天是{date_cn}`） */
    val TEMPLATE_CHOICES = listOf("{date}", "{date_cn}", "{time}", "{datetime}", "{weekday}")

    /** 常用符号快捷条：手机上不用手敲中文标点 */
    const val QUICK_SYMBOLS = "《》〔〕「」『』·—…（）、"

    /** 能编辑的键：字符键与空格 / 中英等功能键；退格有自己的手势机，占位空白不是键 */
    fun editable(key: KeyDef): Boolean =
        key.id.isNotEmpty() && key.action != KeyAction.Spacer && key.action != KeyAction.Backspace

    /** 能改点按的安全键：底行标点键与符号 / 123 等辅助功能键 */
    fun tapEditable(key: KeyDef): Boolean = KeymapMerge.tapEditable(key)

    /** 按当前键位、手势与布局前置最常用的功能选项，免去左右翻找 */
    fun funcChoicesFor(key: KeyDef, gesture: Gesture, hexLayout: Boolean = false): List<String> {
        val priority = when {
            gesture == Gesture.TAP && key.action is KeyAction.Text && !key.action.char.isLetterOrDigit() ->
                listOf("candidate_2", "candidate_3")
            gesture == Gesture.TAP && (key.action == KeyAction.SwitchSymbols || key.action == KeyAction.NumberPad) ->
                if (hexLayout) listOf("number_pad", "symbol_layer", "symbol_page")
                else listOf("symbol_layer", "number_pad", "symbol_page")
            gesture == Gesture.SWIPE_UP && key.action == KeyAction.Shift ->
                listOf("caps_lock")
            gesture == Gesture.SWIPE_UP && (key.action == KeyAction.Space || key.action == KeyAction.SwitchLang) ->
                listOf("candidate_2", "candidate_3")
            else -> return FUNC_CHOICES
        }
        return priority + FUNC_CHOICES.filterNot { it in priority }
    }

    /** 标点键的人类可读名称（合一键显示「，/ .」，避免露出原始 ASCII 逗号） */
    private fun punctDisplayName(key: KeyDef): String =
        if (key.id == "merged_punct") "，/ ." else key.label.ifBlank { key.id }

    /** 点按行的上下文提示：说明标点选候选的条件回退或 123 键默认/已选数字页 */
    fun tapHint(key: KeyDef, current: KeyOutput?, hexLayout: Boolean = false): String? = when {
        current != null && KeymapMerge.isPunctTapCandidateSelect(key, current) -> {
            val rank = if ((current as KeyOutput.Func).name == "candidate_2") "第二" else "第三"
            "有候选时点按选${rank}候选，无候选时照常输入「${punctDisplayName(key)}」。"
        }
        key.action == KeyAction.SwitchSymbols && current == KeyOutput.Func("symbol_layer") ->
            "点按将直接打开全键盘数字页。"
        key.action == KeyAction.SwitchSymbols && current == KeyOutput.Func("number_pad") ->
            "点按将直接打开九宫数字页。"
        key.action == KeyAction.SwitchSymbols && current == null ->
            if (hexLayout) "默认打开全键盘数字页；选「功能 → 九数」可改为先开九宫数字页。"
            else "默认打开九宫数字页；选「功能 → 全数」可改为先开全键盘数字页。"
        key.action is KeyAction.Text && !key.action.char.isLetterOrDigit() && current == null ->
            "选「功能 → 次选 / 三选」时，仅在有候选时选词，平时仍输入「${punctDisplayName(key)}」。"
        else -> null
    }

    /** 单键编辑卡片的小节标题：保留物理槽位名，点按改了键帽时注明当前显示 */
    fun keySectionTitle(baseKey: KeyDef, previewKey: KeyDef): String {
        val baseTitle = if (baseKey.id == "merged_punct") {
            "「，。」合一键"
        } else {
            "「${baseKey.label.ifBlank { baseKey.id }}」键"
        }
        val previewLabel = previewKey.label.ifBlank { previewKey.id }
        val baseLabel = baseKey.label.ifBlank { baseKey.id }
        return if (previewLabel != baseLabel) "$baseTitle（当前：$previewLabel）" else baseTitle
    }

    /** 缩略图键帽的读屏名称 */
    fun keyA11yName(key: KeyDef, editable: Boolean): String = when {
        key.action == KeyAction.Backspace -> "删除，不可编辑"
        key.action == KeyAction.Shift -> "上档"
        key.id == "merged_punct" && key.tapOut == null -> "逗号句号合一键"
        !editable -> "${key.label.ifBlank { key.id }}，不可编辑"
        else -> key.label.ifBlank { key.id }
    }

    fun kindOf(o: KeyOutput?): EditKind = when (o) {
        null -> EditKind.NONE
        is KeyOutput.Char, is KeyOutput.Text -> EditKind.TEXT
        is KeyOutput.Template -> EditKind.TEMPLATE
        is KeyOutput.Phrase -> EditKind.PHRASE
        is KeyOutput.Func -> EditKind.FUNC
    }

    fun inputOf(o: KeyOutput?): String = when (o) {
        null -> ""
        is KeyOutput.Char -> o.c.toString()
        is KeyOutput.Text -> o.text
        is KeyOutput.Template -> o.template
        is KeyOutput.Phrase -> o.id
        is KeyOutput.Func -> o.name
    }

    /** 类型 + 输入 → 输出；空输入、不在白名单的功能名都得 null（= 这一行不覆盖） */
    fun output(kind: EditKind, input: String): KeyOutput? {
        if (kind == EditKind.NONE || input.isEmpty()) return null
        return when (kind) {
            EditKind.NONE -> null
            EditKind.TEXT -> KeyOutput.Text(input)
            EditKind.TEMPLATE -> KeyOutput.Template(input)
            EditKind.PHRASE -> KeyOutput.Phrase(input)
            EditKind.FUNC -> if (input in FUNC_CHOICES) KeyOutput.Func(input) else null
        }
    }

    /** 长按气泡：输入框里每个字符一项（气泡就是按字符排的）；空白去掉、重复只留一个 */
    fun bubbleFromString(s: String): List<KeyOutput> =
        s.filter { !it.isWhitespace() && !it.isSurrogate() }.toList().distinct().map { KeyOutput.Text(it.toString()) }

    fun bubbleToString(items: List<KeyOutput>): String = items.joinToString("") { inputOf(it) }

    /** 改一键一个手势；[ov] 为 null 即恢复默认（去掉这条覆盖），键下没有手势了整键去掉 */
    fun withGesture(
        edits: Map<String, Map<Gesture, GestureOverride>>,
        keyId: String,
        gesture: Gesture,
        ov: GestureOverride?,
    ): Map<String, Map<Gesture, GestureOverride>> {
        val g = (edits[keyId].orEmpty()).toMutableMap()
        if (ov == null) g.remove(gesture) else g[gesture] = ov
        val out = edits.toMutableMap()
        if (g.isEmpty()) out.remove(keyId) else out[keyId] = g
        return out
    }

    /** 键盘布局页「自定义键位」入口的摘要 */
    fun entrySummary(editedKeys: Int, changedSettings: Int): String = when {
        editedKeys > 0 && changedSettings > 0 -> "已调整底行排法 · $editedKeys 个键"
        editedKeys > 0 -> "已自定义 $editedKeys 个键"
        changedSettings > 0 -> "已调整底行排法"
        else -> "底行排法、点按与滑动长按手势"
    }

    /** 本页标题栏「恢复默认」确认框文案 */
    fun resetDialogText(changedTitles: List<String>, editedKeys: Int, listMax: Int = 5): String {
        val parts = mutableListOf<String>()
        if (changedTitles.isNotEmpty()) {
            val names = changedTitles.take(listMax).joinToString("、") +
                if (changedTitles.size > listMax) " 等" else ""
            parts += "改过的 ${changedTitles.size} 项设置（$names）"
        }
        if (editedKeys > 0) parts += "自定义的 $editedKeys 个键"
        val body = "以下内容将回到默认值：${parts.joinToString("，")}。"
        return if (editedKeys > 0) "${body}手写的 keymap.toml 不受影响。" else body
    }
}
