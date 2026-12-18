package com.windinput.ime.keyboard.keymap

import com.windinput.ime.keyboard.KeyAction
import com.windinput.ime.keyboard.KeyDef
import com.windinput.ime.keyboard.KeyboardLayer

/**
 * 把用户键位覆盖（[KeymapParseResult]）合并进布局。纯函数、不依赖 Context。
 *
 * 合并后仍是 `List<List<KeyDef>>`，视图与 [com.windinput.ime.keyboard.LayoutTweaks] 不用改接口；
 * **没有覆盖时原样返回同一个对象**——不写 keymap.toml 的用户看到的键盘与此前逐项一致。
 * 认不出的键位 id 跳过并告警（沿用「认不出就放过」）。
 *
 * 规则：
 * - 点按（`tap`）仅对字母层的非字母标点键与底行辅助键（`符号 / 123 / 九数`）开放，落在 [KeyDef.tapOut]；
 *   标点键绑 `candidate_2` / `candidate_3` 时经核心 `touch_bindings` 生效（有候选选词、无候选照常打标点）。
 * - 单字符的上滑（`char` / 一个字的 `text`）直接写回 [KeyDef.swipeUp]，走原有的气泡、角标与引擎路径；
 *   多字符文本、模板、短语与功能动作落在 [KeyDef.upOut]；下滑落在 [KeyDef.downOut]。
 * - 长按气泡是「每字符一项」的字符串，所以气泡项只收单字符；多字符项跳过并告警。
 * - 未实现的 `func`（目前只有 history）跳过并告警；退格键有自己的手势机，覆盖一律不收。
 */
object KeymapMerge {

    /** 已实现的功能动作；白名单里未实现的动作（history）跳过并告警 */
    val IMPLEMENTED_FUNCS = setOf(
        "select_all", "cut", "copy", "paste", "undo", "redo", "para_start", "para_end", "clipboard", "symbol_page",
        "punct_toggle", "one_hand", "candidate_2", "candidate_3", "clear_input", "number_pad", "symbol_layer",
        "caps_lock",
    )

    /** 键帽文本最大字符数：防止自定义长文本/短语名溢出窄键帽 */
    private const val MAX_KEYCAP_CHARS = 4

    /** 功能动作在键帽角标上显示的短名 */
    fun funcLabel(name: String): String = when (name) {
        "select_all" -> "全选"
        "cut" -> "剪切"
        "copy" -> "复制"
        "paste" -> "粘贴"
        "undo" -> "撤销"
        "redo" -> "重做"
        "para_start" -> "行首"
        "para_end" -> "行末"
        "clipboard" -> "剪贴板"
        "symbol_page" -> "符号"
        "punct_toggle" -> "标点"
        "one_hand" -> "单手"
        "candidate_2" -> "次选"
        "candidate_3" -> "三选"
        "clear_input" -> "重输"
        "number_pad" -> "九数"
        "symbol_layer" -> "全数"
        "caps_lock" -> "⇪"
        "history" -> "历史"
        else -> name
    }

    /** 功能动作给读屏（TalkBack）念的完整语义名 */
    fun funcA11yLabel(name: String): String = when (name) {
        "select_all" -> "全选"
        "cut" -> "剪切"
        "copy" -> "复制"
        "paste" -> "粘贴"
        "undo" -> "撤销"
        "redo" -> "重做"
        "para_start" -> "移至行首"
        "para_end" -> "移至行末"
        "clipboard" -> "剪贴板"
        "symbol_page" -> "符号"
        "punct_toggle" -> "中英标点切换"
        "one_hand" -> "单手模式"
        "candidate_2" -> "选第二候选"
        "candidate_3" -> "选第三候选"
        "clear_input" -> "清空编码"
        "number_pad" -> "九宫数字键盘"
        "symbol_layer" -> "全键盘数字"
        "caps_lock" -> "大写锁定"
        "history" -> "输入历史"
        else -> name
    }

    /** 点按覆盖在读屏（TalkBack）里的朗读文案 */
    fun outputA11yLabel(o: KeyOutput, chinesePunct: Boolean): String = when (o) {
        is KeyOutput.Char -> com.windinput.ime.keyboard.Punct.display(o.c, chinesePunct)
        is KeyOutput.Text -> if (o.text.length == 1) com.windinput.ime.keyboard.Punct.display(o.text[0], chinesePunct) else o.text
        is KeyOutput.Func -> funcA11yLabel(o.name)
        is KeyOutput.Template -> KeyTemplate.label(o.template)
        is KeyOutput.Phrase -> "短语 ${o.id}"
    }

    /** 键帽上显示的紧凑文案（多字符文本 / 短语超长时截断加省略号，避免绘出窄键帽边界） */
    fun keycapLabel(o: KeyOutput): String? = outputLabel(o)?.let { s ->
        if (s.length <= MAX_KEYCAP_CHARS) s else s.take(MAX_KEYCAP_CHARS - 1) + "…"
    }

    fun layerId(layer: KeyboardLayer): String = when (layer) {
        KeyboardLayer.LETTERS -> "letters"
        KeyboardLayer.SYMBOLS -> "symbols"
        KeyboardLayer.NUMBER -> "number"
    }

    fun apply(
        rows: List<List<KeyDef>>,
        layer: KeyboardLayer,
        result: KeymapParseResult,
        warn: (String) -> Unit = {},
    ): List<List<KeyDef>> {
        val id = layerId(layer)
        val overrides = result.layers[id] ?: return rows
        val used = HashSet<String>()
        val merged = rows.map { row ->
            row.map { key ->
                val g = overrides[key.id]
                if (g == null || key.id.isEmpty() || key.action == KeyAction.Spacer) {
                    key
                } else {
                    used += key.id
                    mergeKey(id, key, g, warn)
                }
            }
        }
        for (k in overrides.keys - used) warn("layer.$id 里的键位 $k 在当前布局找不到，已跳过")
        return merged
    }

    private fun mergeKey(layer: String, key: KeyDef, g: Map<Gesture, GestureOverride>, warn: (String) -> Unit): KeyDef {
        if (key.action == KeyAction.Backspace) {
            warn("layer.$layer.${key.id}：退格键有自己的手势，覆盖已跳过")
            return key
        }
        var out = key
        val where = "layer.$layer.${key.id}"
        g[Gesture.SWIPE_UP]?.output?.let { o ->
            val c = singleChar(o)
            out = when {
                c != null -> out.copy(
                    swipeUp = c, enSwipeUp = null, upOut = null,
                    // 非字母键的上滑字符兼作长按气泡（charKey 的约定）；覆盖后一并换掉，免得角标与气泡不一致
                    longPress = if (g[Gesture.LONG_PRESS] == null && key.longPress == key.swipeUp?.toString()) c.toString() else out.longPress,
                )
                supported(where, "swipe_up", o, warn) -> out.copy(swipeUp = null, enSwipeUp = null, upOut = o)
                else -> out
            }
        }
        g[Gesture.SWIPE_DOWN]?.output?.let { o ->
            if (singleChar(o) != null || supported(where, "swipe_down", o, warn)) out = out.copy(downOut = o)
        }
        g[Gesture.LONG_PRESS]?.let { ov ->
            val chars = StringBuilder()
            for (item in ov.bubble) {
                val c = singleChar(item)
                if (c != null) chars.append(c) else warn("$where.long_press：气泡项只支持单个字符，已跳过 $item")
            }
            if (chars.isNotEmpty() || ov.bubble.isEmpty()) out = out.copy(longPress = chars.toString(), longPressInitial = 0)
        }
        g[Gesture.TAP]?.output?.let { o ->
            if (!tapEditable(key, layer)) {
                warn("$where.tap：该键不支持改点按，已跳过")
            } else if (isPunctTapCandidateSelect(key, o)) {
                // 标点键选候选经核心 touch_bindings 生效：有候选选词、无候选照常打标点，键面与 action 保持原样
            } else if (singleChar(o) != null || supported(where, "tap", o, warn)) {
                val keepNumberLabel = key.action == KeyAction.SwitchSymbols &&
                    o is KeyOutput.Func && (o.name == "symbol_layer" || o.name == "number_pad")
                val newLabel = if (keepNumberLabel) key.label else (keycapLabel(o) ?: key.label)
                out = out.copy(tapOut = o, label = newLabel, enText = null)
            }
        }
        return out
    }

    /**
     * 允许改「点按」的安全键：仅限字母层的非字母数字标点键（逗号、句号、合一键等）与底行辅助功能键（符号 / 123 / 九宫数字）。
     * 字母、数字、符号/数字层的返回键及空格 / 回车 / 退格 / Shift / 中英均禁止改点按，防止误操作导致无法输入或无法返回。
     */
    fun tapEditable(key: KeyDef, layer: String = "letters"): Boolean {
        if (layer != "letters" || key.id.isEmpty()) return false
        return when (val a = key.action) {
            is KeyAction.Text -> !a.char.isLetterOrDigit()
            KeyAction.SymbolPage, KeyAction.SwitchSymbols, KeyAction.NumberPad -> true
            else -> false
        }
    }

    /** 标点键点按绑定 candidate_2 / candidate_3 时：有候选选词、无候选照常打标点（经核心 touch_bindings 生效） */
    fun isPunctTapCandidateSelect(key: KeyDef, o: KeyOutput): Boolean =
        key.action is KeyAction.Text && !key.action.char.isLetterOrDigit() &&
            o is KeyOutput.Func && (o.name == "candidate_2" || o.name == "candidate_3")

    /**
     * 从字母层键位覆盖里提取标点键的点按选候选绑定，输出 `wind-mobile` 的 `touch_bindings` 文本（如 `",=select:2 .=select:3"`）。
     * 只认当前布局里真实存在的标点键，未绑定的返回空串。
     */
    fun touchSelectBindings(rows: List<List<KeyDef>>, result: KeymapParseResult): String {
        val overrides = result.layers["letters"] ?: return ""
        val seen = LinkedHashSet<Char>()
        val parts = ArrayList<String>()
        for (row in rows) {
            for (key in row) {
                val a = key.action as? KeyAction.Text ?: continue
                if (a.char.isLetterOrDigit()) continue
                val o = overrides[key.id]?.get(Gesture.TAP)?.output ?: continue
                val rank = when ((o as? KeyOutput.Func)?.name) {
                    "candidate_2" -> 2
                    "candidate_3" -> 3
                    else -> continue
                }
                if (seen.add(a.char)) parts += "${a.char}=select:$rank"
            }
        }
        return parts.joinToString(" ")
    }

    /**
     * 字母层「123」键是否优先打开九宫数字页：[defaultPad9] 在 26 键为 true、Hex 5·5 为 false。
     */
    fun prefersNumberPad9(result: KeymapParseResult, defaultPad9: Boolean = true): Boolean {
        val o = result.overrideFor("letters", "switch_symbols", Gesture.TAP)?.output ?: return defaultPad9
        return o == KeyOutput.Func("number_pad")
    }

    /**
     * 九宫数字页左下角是否把「符号」换成「123」互切键：只要字母层的 `123` 键不是直达全键盘数字页（即会先去九宫或已被改成其它动作），
     * 就保留互切键，确保全键盘数字页（`SYMBOLS`）永远可达。
     */
    fun needsNumberLayerToggle(result: KeymapParseResult, defaultPad9: Boolean = true): Boolean {
        val o = result.overrideFor("letters", "switch_symbols", Gesture.TAP)?.output
        return when {
            o == null -> defaultPad9
            o == KeyOutput.Func("symbol_layer") -> false
            else -> true
        }
    }

    /** Char / 单个字符的 Text → 字符，其余 null */
    private fun singleChar(o: KeyOutput): kotlin.Char? = when (o) {
        is KeyOutput.Char -> o.c
        is KeyOutput.Text -> if (o.text.length == 1) o.text[0] else null
        else -> null
    }

    /** 角标上显示的短名：文本原样、功能 / 模板 / 短语取各自的名字 */
    fun outputLabel(o: KeyOutput): String? = when (o) {
        is KeyOutput.Char -> o.c.toString()
        is KeyOutput.Text -> o.text
        is KeyOutput.Func -> funcLabel(o.name)
        is KeyOutput.Template -> KeyTemplate.label(o.template)
        is KeyOutput.Phrase -> o.id
    }

    /** 多字符 Text、Template、Phrase 与已实现的 Func 可用；未实现的 Func 告警跳过 */
    private fun supported(where: String, gesture: String, o: KeyOutput, warn: (String) -> Unit): Boolean = when (o) {
        is KeyOutput.Text, is KeyOutput.Template, is KeyOutput.Phrase -> true
        is KeyOutput.Func ->
            if (o.name in IMPLEMENTED_FUNCS) true else false.also { warn("$where.$gesture：功能 ${o.name} 暂未实现，已跳过") }
        else -> false.also { warn("$where.$gesture：该输出类型不支持，已跳过") }
    }
}
