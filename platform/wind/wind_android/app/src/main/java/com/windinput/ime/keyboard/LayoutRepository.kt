package com.windinput.ime.keyboard

import android.util.Log
import com.windinput.ime.core.DataDirs
import org.tomlj.Toml
import org.tomlj.TomlArray
import org.tomlj.TomlTable
import java.io.File

/**
 * 布局仓库：TOML 布局文件解析 + 三级覆盖解析。
 *
 * 解析顺序（与桌面 resolve_data_file 同语义，失败静默回退）：
 *   <用户根>/mobile/layouts/{id}.toml → filesDir/data/layouts/{id}.toml → 代码内置。
 */
class LayoutRepository(private val resolve: (String) -> File?) {

    constructor(dirs: DataDirs) : this(dirs::resolveDataFile)

    private companion object {
        const val TAG = "LayoutRepository"
    }

    private val layerToId = mapOf(
        KeyboardLayer.LETTERS to "qwerty",
        KeyboardLayer.SYMBOLS to "symbols",
        KeyboardLayer.NUMBER to "number",
    )

    /**
     * 解析结果：文件 + 修改时间 + 长度对得上才用（用户放了覆盖文件、升级重放出厂数据都会让它失效）。
     * 带上长度：mtime 可能只精确到秒，升级后预热线程恰好读到拷贝中途的文件时，单靠 mtime 认不出来
     */
    private class Parsed(val path: String?, val modified: Long, val length: Long, val rows: List<List<KeyDef>>)

    private val cache = HashMap<String, Parsed>()

    /** Hex 5·5 蜂巢布局的文件 id（选了蜂巢布局时代替字母层，见 [hexRows]） */
    private val hexId = "hex"

    /** Hex 5·5 等高数字键盘的文件 id（见 [hexNumberRows]） */
    private val hexNumberId = "hex_number"

    /** Hex 5·5 等高符号层的文件 id（见 [hexSymbolsRows]） */
    private val hexSymbolsId = "hex_symbols"

    fun rows(layer: KeyboardLayer): List<List<KeyDef>> =
        rowsOf(layerToId.getValue(layer)) { KeyboardLayouts.rows(layer) }

    /** Hex 5·5 蜂巢布局的键位（`layouts/hex.toml`，缺失或解析失败回落到内置） */
    fun hexRows(): List<List<KeyDef>> = rowsOf(hexId) { KeyboardLayouts.hex }

    /** Hex 5·5 等高数字键盘的键位（`layouts/hex_number.toml`，缺失或解析失败回落到内置） */
    fun hexNumberRows(): List<List<KeyDef>> = rowsOf(hexNumberId) { KeyboardLayouts.hexNumber }

    /** Hex 5·5 等高符号层的键位（`layouts/hex_symbols.toml`，缺失或解析失败回落到内置） */
    fun hexSymbolsRows(): List<List<KeyDef>> = rowsOf(hexSymbolsId) { KeyboardLayouts.hexSymbols }

    @Synchronized
    private fun rowsOf(id: String, builtin: () -> List<List<KeyDef>>): List<List<KeyDef>> {
        val file = resolve("layouts/$id.toml")
        val modified = file?.lastModified() ?: 0L
        val length = file?.length() ?: 0L
        cache[id]?.takeIf { it.path == file?.path && it.modified == modified && it.length == length }
            ?.let { return it.rows }
        return load(id, file, builtin).also { cache[id] = Parsed(file?.path, modified, length, it) }
    }

    /** 把各层与蜂巢主布局、蜂巢数字层、蜂巢符号层都解析进缓存（服务启动时在后台线程调，首次弹键盘就不用在主线程解析） */
    fun prewarm() {
        for (layer in KeyboardLayer.entries) rows(layer)
        hexRows()
        hexNumberRows()
        hexSymbolsRows()
    }

    private fun load(id: String, file: File?, builtin: () -> List<List<KeyDef>>): List<List<KeyDef>> {
        if (file != null) {
            try {
                val parsed = LayoutParser.parse(file.readText()) { Log.w(TAG, "layout $id: $it") }
                if (parsed.isNotEmpty()) return parsed
                Log.w(TAG, "layout $id empty, fallback to builtin")
            } catch (e: Exception) {
                Log.w(TAG, "layout $id parse failed, fallback to builtin", e)
            }
        }
        return builtin()
    }
}

/**
 * 布局 TOML 解析，格式见 assets/data/layouts/qwerty.toml 头部注释。
 * 独立成纯函数对象：不依赖 Context，可在 JVM 单测里直接跑。
 */
object LayoutParser {

    /** @param warn 非致命问题（如 id 重复）的日志出口；纯 JVM 单测里默认丢弃 */
    fun parse(toml: String, warn: (String) -> Unit = {}): List<List<KeyDef>> {
        val result = Toml.parse(toml)
        if (result.hasErrors()) {
            throw IllegalArgumentException(
                "TOML errors: " + result.errors().joinToString { it.toString() },
            )
        }
        val rowsArray = result.getArray("rows") ?: return emptyList()
        return LayoutIds.assign(
            (0 until rowsArray.size()).map { i -> parseRow(rowsArray.getTable(i)) },
            warn,
        )
    }

    /**
     * 字符键。字母键不挂长按：视图按「小写 / 大写」自动生成气泡（主流做法），
     * 上滑字符仍保留；非字母键的上滑字符兼作长按气泡。
     */
    private fun charKey(c: Char, swipe: Char?, width: Float = 1f): KeyDef = KeyDef(
        c.toString(),
        KeyAction.Text(c),
        width,
        swipeUp = swipe,
        longPress = if (c.isLetter()) "" else swipe?.toString() ?: "",
    )

    /** 宽度类数值：TOML 里 `1` 是整数、`0.5` 是浮点，两种都收 */
    private fun number(t: TomlTable, key: String): Float? =
        (t.get(key) as? Number)?.toFloat()

    private fun parseRow(row: TomlTable): List<KeyDef> {
        row.getString("keys")?.let { keys ->
            // 位置对齐的简写副字符串：swipe 第 i 位 = 第 i 键的上滑字符
            val swipes = row.getString("swipe") ?: ""
            return keys.mapIndexed { i, c -> charKey(c, swipes.getOrNull(i)) }
        }
        val keyArray = row.getArray("key")
            ?: throw IllegalArgumentException("row 缺少 keys/key 字段")
        return parseKeys(keyArray)
    }

    private fun parseKeys(keys: TomlArray): List<KeyDef> = buildList {
        for (i in 0 until keys.size()) {
            val entry = keys.getTable(i)

            number(entry, "spacer")?.let { w ->
                add(KeyDef("", KeyAction.Spacer, w, id = entry.getString("id") ?: ""))
                continue
            }

            val width = number(entry, "width") ?: 1f
            val rowSpan = number(entry, "row_span")?.toInt() ?: 1
            val accent = entry.getBoolean("accent") ?: false
            val longPress = entry.getString("long_press") ?: ""
            val longPressItemsArray = entry.getArray("long_press_items")
            val longPressItems = if (longPressItemsArray != null) {
                (0 until longPressItemsArray.size()).map { li -> longPressItemsArray.getString(li) }
            } else {
                emptyList()
            }
            val longPressInitial = number(entry, "long_press_initial")?.toInt() ?: 0
            val swipeUp = entry.getString("swipe_up")?.firstOrNull()
            val upFunc = if (swipeUp == null) {
                entry.getString("up_func")?.takeIf { it.isNotEmpty() }
            } else {
                null
            }

            val chars = entry.getString("chars")
            if (chars != null) {
                val swipes = entry.getString("swipe") ?: ""
                chars.forEachIndexed { ci, c -> add(charKey(c, swipes.getOrNull(ci), width)) }
                continue
            }

            val commit = entry.getString("commit")
            if (commit != null) {
                add(
                    KeyDef(
                        entry.getString("label") ?: commit,
                        KeyAction.Commit(commit),
                        width,
                        isSpecial = entry.getBoolean("special") ?: false,
                        longPress = longPress,
                        longPressInitial = longPressInitial,
                        enText = entry.getString("en_text")?.firstOrNull(),
                        rowSpan = rowSpan,
                        id = entry.getString("id") ?: "",
                        longPressItems = longPressItems,
                    ),
                )
                continue
            }

            val text = entry.getString("text")
            if (text != null) {
                val ch = text.first()
                add(
                    KeyDef(
                        entry.getString("label") ?: text,
                        KeyAction.Text(ch),
                        width,
                        swipeUp = swipeUp,
                        longPress = longPress,
                        longPressInitial = longPressInitial,
                        enText = entry.getString("en_text")?.firstOrNull(),
                        enSwipeUp = entry.getString("en_swipe_up")?.firstOrNull(),
                        id = entry.getString("id") ?: "",
                        longPressItems = longPressItems,
                    ),
                )
                continue
            }

            val action = when (val name = entry.getString("action")) {
                "shift" -> KeyAction.Shift
                "backspace" -> KeyAction.Backspace
                "enter" -> KeyAction.Enter
                "space" -> KeyAction.Space
                "switch_symbols" -> KeyAction.SwitchSymbols
                "switch_lang" -> KeyAction.SwitchLang
                "switch_scheme" -> KeyAction.SwitchScheme
                "symbol_page" -> KeyAction.SymbolPage
                "number_pad" -> KeyAction.NumberPad
                else -> throw IllegalArgumentException("未知 action: $name")
            }
            val label = entry.getString("label")
                ?: throw IllegalArgumentException("功能键缺少 label")
            val special = entry.getBoolean("special") ?: (action != KeyAction.Space)
            add(
                KeyDef(
                    label, action, width, isSpecial = special, rowSpan = rowSpan, isAccent = accent,
                    id = entry.getString("id") ?: "",
                    upFunc = upFunc,
                ),
            )
        }
    }
}
