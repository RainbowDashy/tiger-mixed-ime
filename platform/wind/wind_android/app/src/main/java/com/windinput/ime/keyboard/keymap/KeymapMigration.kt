package com.windinput.ime.keyboard.keymap

import com.windinput.ime.core.UserConfig
import com.windinput.ime.keyboard.LayoutTweaks
import java.io.File

/**
 * 一次性幂等升级迁移：把已退役的 5 项键位开关（预设方案、123 默认页、逗号句号选候选、空格/中英上滑选候选）
 * 从 `mobile/keyboard.toml` 翻译进 `mobile/keymap_editor.toml`（不覆盖用户已自定义的手势），再清理旧键。
 */
object KeymapMigration {

    val RETIRED_KEYS = setOf(
        KeymapPresets.SETTING_KEY,
        "ui.android.number_page",
        "ui.android.touch_select_keys",
        "ui.android.second_candidate_swipe",
        "ui.android.third_candidate_swipe",
    )

    fun migrate(
        userConfig: UserConfig,
        editorFile: File,
        resolvePreset: (String) -> File? = { null },
    ): Boolean {
        val raw = userConfig.readAll()
        if (raw.keys.none { it in RETIRED_KEYS }) return false

        val presetId = raw[KeymapPresets.SETTING_KEY] as? String ?: KeymapPresets.DEFAULT
        val presetResult = KeymapPresets.fileFor(presetId)?.let(resolvePreset)?.let(KeymapParser::load)
            ?: KeymapParseResult.EMPTY

        val letters = LinkedHashMap<String, MutableMap<Gesture, GestureOverride>>()
        fun put(keyId: String, gesture: Gesture, output: KeyOutput) {
            letters.getOrPut(keyId) { LinkedHashMap() }[gesture] = GestureOverride(output = output)
        }

        if (raw["ui.android.number_page"] as? String == LayoutTweaks.NUMBER_FULL) {
            put("switch_symbols", Gesture.TAP, KeyOutput.Func("symbol_layer"))
        }

        val bottomRow = raw["ui.android.bottom_row"] as? String ?: LayoutTweaks.BOTTOM_SPLIT
        val mergedBottom = bottomRow == LayoutTweaks.BOTTOM_SYM || bottomRow == LayoutTweaks.BOTTOM_MERGE
        when (raw["ui.android.touch_select_keys"] as? String) {
            "comma" -> put(if (mergedBottom) "merged_punct" else "comma", Gesture.TAP, KeyOutput.Func("candidate_2"))
            "period" -> put(if (mergedBottom) "merged_punct" else "period", Gesture.TAP, KeyOutput.Func("candidate_2"))
            "comma_period" -> {
                if (mergedBottom) {
                    put("merged_punct", Gesture.TAP, KeyOutput.Func("candidate_2"))
                } else {
                    put("comma", Gesture.TAP, KeyOutput.Func("candidate_2"))
                    put("period", Gesture.TAP, KeyOutput.Func("candidate_3"))
                }
            }
        }

        if (raw["ui.android.second_candidate_swipe"] == true) {
            put("space", Gesture.SWIPE_UP, KeyOutput.Func("candidate_2"))
        }
        if (raw["ui.android.third_candidate_swipe"] == true) {
            put("switch_lang", Gesture.SWIPE_UP, KeyOutput.Func("candidate_3"))
        }

        val legacy = KeymapParseResult(
            version = 1,
            tooNew = false,
            layers = if (letters.isEmpty()) emptyMap() else mapOf("letters" to letters),
            warnings = emptyList(),
        )
        val combined = presetResult.overlaid(legacy)
        if (combined.layers.isNotEmpty()) {
            val existing = KeymapParser.load(editorFile)
            val merged = combined.overlaid(existing)
            KeymapWriter.writeFile(editorFile, merged.layers)
        }
        userConfig.removeIf { it in RETIRED_KEYS }
        return true
    }
}
