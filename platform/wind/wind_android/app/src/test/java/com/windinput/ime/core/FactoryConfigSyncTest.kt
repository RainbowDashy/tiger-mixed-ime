package com.windinput.ime.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.tomlj.Toml
import org.tomlj.TomlParseResult
import java.io.File

/**
 * 虎码整句输入法安卓出厂 `assets/data/config.toml` 结构与默认值校验。
 */
class FactoryConfigSyncTest {

    private companion object {
        val ANDROID = File("src/main/assets/data/config.toml")

        val REQUIRED_KEYS = setOf(
            "schema.active",
            "schema.available",
            "input.s2t",
            "input.chinese_punctuation",
            "tiger.smart_punctuation",
            "tiger.pangu_spacing",
            "tiger.traditional_output",
            "tiger.enable_user_learning",
            "tiger.quick_symbol_auto_commit",
            "tiger.beam_width",
            "tiger.freeze_horizon_keys",
            "tiger.page_size",
            "debug.log_level",
        )
    }

    private fun parse(f: File): TomlParseResult = Toml.parse(f.readText()).also {
        assertEquals("${f.path} 解析出错", emptyList<Any>(), it.errors())
    }

    @Test
    fun tigerFactoryConfigHasRequiredKeys() {
        val keys = parse(ANDROID).dottedKeySet()
        assertEquals(emptySet<String>(), REQUIRED_KEYS - keys)
    }

    @Test
    fun tigerFactoryDefaultsMatchCoreInvariants() {
        val cfg = parse(ANDROID)
        assertEquals("tiger", cfg.getString("schema.active"))
        assertEquals("warn", cfg.getString("debug.log_level"))
        assertEquals(false, cfg.getBoolean("input.s2t"))
        assertEquals(true, cfg.getBoolean("input.chinese_punctuation"))
        assertEquals(true, cfg.getBoolean("tiger.smart_punctuation"))
        assertEquals(true, cfg.getBoolean("tiger.pangu_spacing"))
        assertEquals(false, cfg.getBoolean("tiger.traditional_output"))
        assertEquals(true, cfg.getBoolean("tiger.enable_user_learning"))
        assertEquals(true, cfg.getBoolean("tiger.quick_symbol_auto_commit"))
        assertTrue((cfg.getLong("tiger.beam_width") ?: 0L) in 16L..128L)
        assertTrue((cfg.getLong("tiger.freeze_horizon_keys") ?: 0L) in 4L..32L)
        assertTrue((cfg.getLong("tiger.page_size") ?: 0L) in 4L..64L)
    }
}
