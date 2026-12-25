package com.windinput.ime.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.tomlj.Toml
import java.io.File

/**
 * 随包虎码与界面资产完整性检查：
 * - `assets/data/config.toml` 声明内置 `tiger` 与 `english` 方案
 * - 键盘布局、符号页、内置皮肤、Emoji 词表与 SVG 图标均随包存在
 * - 当构建脚本已暂存 `assets/engine/` 时，核对 `manifest.json` 与核心词典文件
 */
class BundledSchemasTest {

    private val dataDir = File("src/main/assets/data")
    private val engineDir = File("src/main/assets/engine")

    @Test
    fun factoryConfigDeclaresTigerAndEnglishSchemas() {
        val cfgFile = File(dataDir, "config.toml")
        assertTrue("缺少出厂配置 ${cfgFile.path}", cfgFile.isFile)
        val parsed = Toml.parse(cfgFile.readText())
        assertTrue("config.toml 解析出错：${parsed.errors()}", !parsed.hasErrors())
        assertEquals("tiger", parsed.getString("schema.active"))
        val available = parsed.getArray("schema.available")?.toList()?.map { it.toString() }.orEmpty()
        assertEquals(listOf("tiger", "mohu_zrm", "english"), available)
    }

    @Test
    fun bundledKeyboardUiAssetsExist() {
        val requiredFiles = listOf(
            "layouts/qwerty.toml",
            "layouts/symbols.toml",
            "layouts/number.toml",
            "symbol_pages.toml",
            "settings_manifest.toml",
            "emoji/emoji_category.txt",
            "emoji/emoji_word.txt",
        )
        for (rel in requiredFiles) {
            assertTrue("缺少内置资源：$rel", File(dataDir, rel).isFile)
        }
        val skins = File(dataDir, "skins").listFiles { f -> f.name.endsWith(".toml") }.orEmpty()
        assertTrue("缺少内置皮肤", skins.isNotEmpty())
        val icons = File(dataDir, "icons").listFiles { f -> f.name.endsWith(".svg") }.orEmpty()
        assertTrue("缺少内置 SVG 图标", icons.isNotEmpty())
    }

    @Test
    fun stagedEngineAssetsMatchManifestWhenPresent() {
        val manifest = File(engineDir, "manifest.json")
        if (!manifest.isFile) return
        assertTrue("已暂存 engine 目录但缺少 core.tigerdict", File(engineDir, "core.tigerdict").isFile)
        val json = org.json.JSONObject(manifest.readText())
        assertTrue("manifest.json 缺少 bundle_stamp", json.optString("bundle_stamp").isNotEmpty())
        val files = json.optJSONArray("files")
        assertTrue("manifest.json 文件清单为空", files != null && files.length() > 0)
    }
}
