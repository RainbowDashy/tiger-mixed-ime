package com.windinput.ime.keyboard.keymap

import com.windinput.ime.core.UserConfig
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class KeymapMigrationTest {
    @get:Rule
    val tmp = TemporaryFolder()

    private fun presetFile(rel: String): File? = File("src/main/assets/data/$rel").takeIf { it.isFile }

    @Test
    fun migratesAllRetiredSettingsWithoutClobberingExistingEditorOverrides() {
        val cfgFile = File(tmp.root, "keyboard.toml")
        val editorFile = File(tmp.root, "keymap_editor.toml")
        val cfg = UserConfig(cfgFile)
        cfg.put("ui.android.keymap_preset", "cn_marks")
        cfg.put("ui.android.number_page", "full")
        cfg.put("ui.android.touch_select_keys", "comma_period")
        cfg.put("ui.android.second_candidate_swipe", true)
        cfg.put("ui.android.third_candidate_swipe", true)
        cfg.put("ui.android.bottom_row", "split")
        editorFile.writeText(
            """
            version = 1
            [layer.letters.key.z]
            swipe_up = "（"
            """.trimIndent(),
        )

        assertTrue(KeymapMigration.migrate(cfg, editorFile, ::presetFile))
        // 幂等：第二次跑不做事
        assertFalse(KeymapMigration.migrate(cfg, editorFile, ::presetFile))

        // 旧键已清理，仍在用的 bottom_row 保留
        val remaining = UserConfig(cfgFile).readAll()
        assertEquals(mapOf<String, Any>("ui.android.bottom_row" to "split"), remaining)

        val parsed = KeymapParser.load(editorFile)
        assertTrue(parsed.warnings.toString(), parsed.warnings.isEmpty())
        // 既有单键编辑优先于迁移出的预设
        assertEquals(KeyOutput.Text("（"), parsed.overrideFor("letters", "z", Gesture.SWIPE_UP)?.output)
        assertEquals(KeyOutput.Text("》"), parsed.overrideFor("letters", "x", Gesture.SWIPE_UP)?.output)
        assertEquals(KeyOutput.Func("symbol_layer"), parsed.overrideFor("letters", "switch_symbols", Gesture.TAP)?.output)
        assertEquals(KeyOutput.Func("candidate_2"), parsed.overrideFor("letters", "comma", Gesture.TAP)?.output)
        assertEquals(KeyOutput.Func("candidate_3"), parsed.overrideFor("letters", "period", Gesture.TAP)?.output)
        assertEquals(KeyOutput.Func("candidate_2"), parsed.overrideFor("letters", "space", Gesture.SWIPE_UP)?.output)
        assertEquals(KeyOutput.Func("candidate_3"), parsed.overrideFor("letters", "switch_lang", Gesture.SWIPE_UP)?.output)
    }

    @Test
    fun mergedBottomRowMapsTouchSelectToMergedPunct() {
        val cfgFile = File(tmp.root, "keyboard.toml")
        val editorFile = File(tmp.root, "keymap_editor.toml")
        val cfg = UserConfig(cfgFile)
        cfg.put("ui.android.bottom_row", "sym")
        cfg.put("ui.android.touch_select_keys", "comma_period")

        assertTrue(KeymapMigration.migrate(cfg, editorFile, ::presetFile))
        val parsed = KeymapParser.load(editorFile)
        assertEquals(KeyOutput.Func("candidate_2"), parsed.overrideFor("letters", "merged_punct", Gesture.TAP)?.output)
    }
}
