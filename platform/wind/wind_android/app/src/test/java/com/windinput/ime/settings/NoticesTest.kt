package com.windinput.ime.settings

import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class NoticesTest {

    private val dir = File("src/main/assets/${Notices.DIR}")
    private val notices by lazy { Notices.parse(File(dir, "notices.toml").readText()) }

    /** 点开许可证要能看到全文：声明里写的 id 若有全文，文件必须在 */
    @Test
    fun everyFullTextLicenseFileExists() {
        for (id in Notices.FULL_TEXTS) {
            assertTrue("缺少许可证全文 $id.txt", File(dir, "$id.txt").isFile)
        }
        val unknown = notices.map { it.license }.filter { it !in Notices.FULL_TEXTS && it !in Notices.NO_TEXT }
        assertTrue("没有全文的许可证：$unknown", unknown.isEmpty())
    }

    /**
     * 核心组件与随包数据都要有开源声明：tiger-mixed-ime (GPL-3.0)、WindInputAndroid (MPL-2.0)、
     * 虎码码表/字根表、Qwen3 (Apache-2.0)、Emoji 与图标资产。
     */
    @Test
    fun bundledDataHasNotices() {
        val names = notices.joinToString(" ") { it.name + " " + it.usage }
        val requiredAssets = listOf(
            "emoji" to "rime-emoji",
            "icons" to "Lucide",
        )
        val data = File("src/main/assets/data")
        for ((path, notice) in requiredAssets) {
            assertTrue("测试清单过期：$path 已不在 assets/data", File(data, path).exists())
            assertTrue("$path 缺少「$notice」的声明", notice in names)
        }
        val requiredCore = listOf(
            "tiger-mixed-ime",
            "WindInputAndroid",
            "tiger_roots.tsv",
            "Qwen3",
            "FUTO Swipe",
            "swipe-library",
        )
        for (item in requiredCore) {
            assertTrue("notices.toml 缺少「$item」声明", item in names)
        }
        // MPL-2.0 §3.1-3.3 attribution check for WindInputAndroid
        val windNotice = notices.firstOrNull { "WindInputAndroid" in it.name }
        assertTrue("WindInputAndroid 声明必须标注 MPL-2.0", windNotice?.license == "MPL-2.0")
        val futoNotice = notices.firstOrNull { "FUTO Swipe" in it.name }
        assertTrue("FUTO Swipe 模型必须标注 FUTO-Model-Weights-1.0", futoNotice?.license == "FUTO-Model-Weights-1.0")
    }

    /**
     * 以 AND 连接的许可证是「都得遵守」，不能挑一个：这类许可证必须有全文随包
     * （例：unicode-ident 是 (MIT OR Apache-2.0) AND Unicode-3.0）。
     */
    @Test
    fun rustAndLicensesHaveFullTexts() {
        val required = File(dir, "rust-crates.txt").readLines()
            .filterNot { it.startsWith("#") }
            .mapNotNull { it.substringAfter('\t', "").substringAfter(" AND ", "").trim().takeIf(String::isNotEmpty) }
            .toSet()
        val missing = required.filter { it !in Notices.FULL_TEXTS || !File(dir, "$it.txt").isFile }
        assertTrue("AND 许可证缺全文：$missing", missing.isEmpty())
    }

    @Test
    fun rustCrateListIsGenerated() {
        val lines = File(dir, "rust-crates.txt").readLines().filterNot { it.startsWith("#") || it.isBlank() }
        assertTrue("Rust 依赖清单为空", lines.size > 20)
        assertTrue("清单里不该有 wind-* 自家 crate", lines.none { it.startsWith("wind-") })
        assertTrue("清单里不该有 tiger-* 自家 crate", lines.none { it.startsWith("tiger-") })
    }
}
