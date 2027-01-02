package com.windinput.ime.keyboard

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files
import kotlin.math.PI
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

class HexGeometryTest {

    // ── hex.toml 与 KeyboardLayouts.hex 布局一致性与完整性 ──

    @Test
    fun bundledHexMatchesBuiltin() {
        val bundled = LayoutParser.parse(File("src/main/assets/data/layouts/hex.toml").readText())
        val builtin = KeyboardLayouts.hex
        assertEquals(7, builtin.size)
        assertEquals(builtin.size, bundled.size)
        for (r in builtin.indices) {
            assertEquals("row $r size", 5, builtin[r].size)
            assertEquals("row $r actions", builtin[r].map { it.action }, bundled[r].map { it.action })
            assertEquals("row $r labels", builtin[r].map { it.label }, bundled[r].map { it.label })
            assertEquals("row $r weights", builtin[r].map { it.widthWeight }, bundled[r].map { it.widthWeight })
            assertEquals("row $r swipeUp", builtin[r].map { it.swipeUp }, bundled[r].map { it.swipeUp })
            assertEquals("row $r enSwipeUp", builtin[r].map { it.enSwipeUp }, bundled[r].map { it.enSwipeUp })
            assertEquals("row $r longPress", builtin[r].map { it.longPress }, bundled[r].map { it.longPress })
            assertEquals("row $r longPressItems", builtin[r].map { it.longPressItems }, bundled[r].map { it.longPressItems })
            assertEquals("row $r longPressInitial", builtin[r].map { it.longPressInitial }, bundled[r].map { it.longPressInitial })
            assertEquals("row $r enText", builtin[r].map { it.enText }, bundled[r].map { it.enText })
            assertEquals("row $r rowSpan", builtin[r].map { it.rowSpan }, bundled[r].map { it.rowSpan })
            assertEquals("row $r accent", builtin[r].map { it.isAccent }, bundled[r].map { it.isAccent })
            assertEquals("row $r special", builtin[r].map { it.isSpecial }, bundled[r].map { it.isSpecial })
            assertEquals("row $r id", builtin[r].map { it.id }, bundled[r].map { it.id })
            assertEquals("row $r upFunc", builtin[r].map { it.upFunc }, bundled[r].map { it.upFunc })
        }
    }

    @Test
    fun hexLayoutHasAllLettersZeroRedundantSymbolsAndSpecialSwipes() {
        val keys = KeyboardLayouts.hex.flatten()
        assertEquals(35, keys.size)

        // IDs 唯一且非空
        val ids = keys.map { it.id }
        assertTrue(ids.none { it.isBlank() })
        assertEquals(ids.size, ids.toSet().size)

        // 独立退格键 + 单空格
        assertEquals(1, keys.count { it.action == KeyAction.Backspace })
        assertEquals(1, keys.count { it.action == KeyAction.Space })

        // 26 个字母全且不重
        val letters = keys.mapNotNull { (it.action as? KeyAction.Text)?.char?.takeIf { c -> c in 'a'..'z' } }
        assertEquals(26, letters.size)
        assertEquals(('a'..'z').toSet(), letters.toSet())

        // 2 个标点一键 + 28 个中文模式上滑（R5C3 已改为虎码⇄魔虎自然码一键切方案）
        val punctMain = keys.mapNotNull { (it.action as? KeyAction.Text)?.char?.takeIf { c -> c !in 'a'..'z' } }
        assertEquals(listOf(',', '.'), punctMain)
        val zhSwipes = keys.mapNotNull { it.swipeUp }
        assertEquals(28, zhSwipes.size)
        assertEquals(1, keys.count { it.action == KeyAction.SwitchScheme })
        assertEquals(KeyAction.SwitchScheme, KeyboardLayouts.hex[5][3].action)

        // 英文模式 j→& 覆写，h 保留 ASCII 双引号，l/s/k/m/,/. 按定制映射
        val byChar = keys.filter { it.action is KeyAction.Text }.associateBy { (it.action as KeyAction.Text).char }
        assertEquals('&', byChar.getValue('j').swipeFor(english = true))
        assertEquals('=', byChar.getValue('j').swipeFor(english = false))
        assertEquals('\'', byChar.getValue('l').swipeFor(english = false))
        assertEquals('`', byChar.getValue('s').swipeFor(english = false))
        assertEquals('"', byChar.getValue('h').swipeFor(english = true))
        assertEquals('"', byChar.getValue('h').swipeFor(english = false))
        assertNull(byChar.getValue('h').enSwipeUp)
        assertEquals(';', byChar.getValue('k').swipeFor(english = false))
        assertEquals('\\', byChar.getValue('m').swipeFor(english = true))
        assertEquals('\\', byChar.getValue('m').swipeFor(english = false))
        assertNull(byChar.getValue('m').enSwipeUp)
        assertEquals('?', byChar.getValue(',').swipeFor(english = false))
        assertEquals('!', byChar.getValue('.').swipeFor(english = false))

        // 功能键滑动输出
        val space = keys.first { it.action == KeyAction.Space }
        val shift = keys.first { it.action == KeyAction.Shift }
        val lang = keys.first { it.action == KeyAction.SwitchLang }
        val numPad = keys.first { it.action == KeyAction.NumberPad }
        assertEquals("amend_jump", space.upFunc)
        assertEquals("caps_lock", shift.upFunc)
        assertEquals("symbol_page", lang.upFunc)
        assertEquals("symbol_layer", numPad.upFunc)
    }

    @Test
    fun hexLongPressFallbacksAndHSwipeUpMatchInBothBundledAndBuiltin() {
        val sources = listOf(
            "hex.toml" to LayoutParser.parse(File("src/main/assets/data/layouts/hex.toml").readText()),
            "KeyboardLayouts.hex" to KeyboardLayouts.hex,
        )
        for ((name, rows) in sources) {
            val byId = rows.flatten().associateBy { it.id }
            assertEquals("$name comma long_press", ",<;:\"'\\", byId.getValue("comma").longPress)
            assertEquals("$name period long_press", ".>?!^", byId.getValue("period").longPress)
            assertEquals("$name h zh swipe_up", '"', byId.getValue("h").swipeFor(english = false))
            assertEquals("$name h en swipe_up", '"', byId.getValue("h").swipeFor(english = true))
            assertNull("$name h enSwipeUp", byId.getValue("h").enSwipeUp)
            assertEquals("$name switch_scheme action", KeyAction.SwitchScheme, byId.getValue("switch_scheme").action)
        }
    }

    /** 钉死 hex.toml 全部 35 个稳定 id：避免日后改动导致用户的 keymap.toml 覆盖静默失效 */
    @Test
    fun hexIdsAreStable() {
        val ids = LayoutParser.parse(File("src/main/assets/data/layouts/hex.toml").readText())
            .flatten().map { it.id }
        val expected = listOf(
            "q", "e", "t", "u", "o",
            "w", "r", "y", "i", "p",
            "a", "d", "g", "j", "l",
            "s", "f", "h", "k", "space",
            "z", "c", "b", "m", "backspace",
            "x", "v", "n", "switch_scheme", "switch_lang",
            "number_pad", "shift", "comma", "period", "enter",
        )
        assertEquals(35, ids.size)
        assertEquals(expected, ids)
        assertEquals(expected.toSet(), ids.toSet())
    }

    @Test
    fun repositoryHexRowsFallbackAndCacheAndPrewarm() {
        val dir = Files.createTempDirectory("hex-repo").toFile()
        val repo = LayoutRepository { rel -> File(dir, rel).takeIf { it.isFile } }
        // 缺失文件回退内置
        assertEquals(KeyboardLayouts.hex, repo.hexRows())
        assertEquals(KeyboardLayouts.hexNumber, repo.hexNumberRows())
        assertEquals(KeyboardLayouts.hexSymbols, repo.hexSymbolsRows())
        repo.prewarm()

        // 写入覆盖文件后读取并缓存
        val file = File(dir, "layouts/hex.toml").apply { parentFile!!.mkdirs() }
        file.writeText(File("src/main/assets/data/layouts/hex.toml").readText())
        val first = repo.hexRows()
        val second = repo.hexRows()
        assertSame(first, second)
        assertEquals(KeyboardLayouts.hex, first)

        val numFile = File(dir, "layouts/hex_number.toml").apply { parentFile!!.mkdirs() }
        numFile.writeText(File("src/main/assets/data/layouts/hex_number.toml").readText())
        val numFirst = repo.hexNumberRows()
        val numSecond = repo.hexNumberRows()
        assertSame(numFirst, numSecond)
        assertEquals(KeyboardLayouts.hexNumber, numFirst)

        val symFile = File(dir, "layouts/hex_symbols.toml").apply { parentFile!!.mkdirs() }
        symFile.writeText(File("src/main/assets/data/layouts/hex_symbols.toml").readText())
        val symFirst = repo.hexSymbolsRows()
        val symSecond = repo.hexSymbolsRows()
        assertSame(symFirst, symSecond)
        assertEquals(KeyboardLayouts.hexSymbols, symFirst)
    }

    // ── 等高 7×5 数字层 + 左手镜像 + 锁定高度 + 保守 Voronoi ──

    @Test
    fun hexNumberMatchesHexHeightAndCommitsAllDigitsAndCoreSymbols() {
        val bundled = LayoutParser.parse(File("src/main/assets/data/layouts/hex_number.toml").readText())
        assertEquals(7, bundled.size)
        assertEquals(KeyboardLayouts.hexNumber.size, bundled.size)
        for (r in bundled.indices) {
            assertEquals("row $r size", 5, bundled[r].size)
            assertEquals("row $r actions", KeyboardLayouts.hexNumber[r].map { it.action }, bundled[r].map { it.action })
            assertEquals("row $r labels", KeyboardLayouts.hexNumber[r].map { it.label }, bundled[r].map { it.label })
            assertEquals("row $r special", KeyboardLayouts.hexNumber[r].map { it.isSpecial }, bundled[r].map { it.isSpecial })
            assertEquals("row $r accent", KeyboardLayouts.hexNumber[r].map { it.isAccent }, bundled[r].map { it.isAccent })
            assertEquals("row $r id", KeyboardLayouts.hexNumber[r].map { it.id }, bundled[r].map { it.id })
            assertEquals("row $r upFunc", KeyboardLayouts.hexNumber[r].map { it.upFunc }, bundled[r].map { it.upFunc })
        }

        // 所有数字与常用符号均为 KeyAction.Commit（原样上屏）
        val commits = bundled.flatten().mapNotNull { (it.action as? KeyAction.Commit)?.text }.toSet()
        for (sym in listOf("0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ".", "+", "-", "*", "/", "=", "#", "(", ")", ":", "@", "%")) {
            assertTrue("hex_number 缺少 commit '$sym'", sym in commits)
        }

        // 控制键与 hex.toml 严格同位（R5C4 点按切 hex_symbols，上滑开全量 SymbolWindow）
        assertEquals(KeyAction.Space, bundled[3][4].action)
        assertEquals(KeyAction.Backspace, bundled[4][4].action)
        assertEquals(KeyAction.NumberPad, bundled[5][4].action)
        assertEquals("symbol_page", bundled[5][4].upFunc)
        assertEquals(KeyAction.SwitchSymbols, bundled[6][0].action)
        assertTrue(bundled[6][0].isAccent)
        assertEquals(KeyAction.Enter, bundled[6][4].action)

        // 等高 0px 差
        val hLetters = HexGeometry.measureHeightPx(1080f, KeyboardLayouts.hex.size, 3f, 12f, 9f, 12f, 9f)
        val hNumber = HexGeometry.measureHeightPx(1080f, bundled.size, 3f, 12f, 9f, 12f, 9f)
        assertEquals(hLetters, hNumber)
    }

    @Test
    fun hexSymbolsMatchesHeightCoversAll32AsciiPunctAndMirrorsCorrectly() {
        val bundled = LayoutParser.parse(File("src/main/assets/data/layouts/hex_symbols.toml").readText())
        val builtin = KeyboardLayouts.hexSymbols
        assertEquals(7, bundled.size)
        assertEquals(builtin.size, bundled.size)
        for (r in bundled.indices) {
            assertEquals("row $r size", 5, bundled[r].size)
            assertEquals("row $r actions", builtin[r].map { it.action }, bundled[r].map { it.action })
            assertEquals("row $r labels", builtin[r].map { it.label }, bundled[r].map { it.label })
            assertEquals("row $r swipeUp", builtin[r].map { it.swipeUp }, bundled[r].map { it.swipeUp })
            assertEquals("row $r longPress", builtin[r].map { it.longPress }, bundled[r].map { it.longPress })
            assertEquals("row $r longPressItems", builtin[r].map { it.longPressItems }, bundled[r].map { it.longPressItems })
            assertEquals("row $r special", builtin[r].map { it.isSpecial }, bundled[r].map { it.isSpecial })
            assertEquals("row $r accent", builtin[r].map { it.isAccent }, bundled[r].map { it.isAccent })
            assertEquals("row $r id", builtin[r].map { it.id }, bundled[r].map { it.id })
            assertEquals("row $r upFunc", builtin[r].map { it.upFunc }, bundled[r].map { it.upFunc })
        }

        // 等高 0px 差
        val hLetters = HexGeometry.measureHeightPx(1080f, KeyboardLayouts.hex.size, 3f, 12f, 9f, 12f, 9f)
        val hSymbols = HexGeometry.measureHeightPx(1080f, bundled.size, 3f, 12f, 9f, 12f, 9f)
        assertEquals(hLetters, hSymbols)

        // 覆盖全部 32 个 ASCII 标点（点按或上滑）
        val reachable = mutableSetOf<Char>()
        for (k in bundled.flatten()) {
            (k.action as? KeyAction.Text)?.char?.let { reachable += it }
            k.swipeUp?.let { reachable += it }
        }
        val allAsciiPunct = ('!'..'~').filter { !it.isLetterOrDigit() }.toSet()
        assertEquals(32, allAsciiPunct.size)
        assertTrue("hex_symbols 缺少 ASCII 标点: ${allAsciiPunct - reachable}", reachable.containsAll(allAsciiPunct))

        // R1 中文显示与长按变体
        assertEquals(listOf("“", "‘", "…", "—", "～"), bundled[1].map { Punct.display((it.action as KeyAction.Text).char, chinese = true) })
        assertEquals(listOf("^", "……", "…"), bundled[1][2].longPressItems)
        assertEquals("", bundled[1][2].longPress)
        assertEquals(listOf("_", "——", "—", "–"), bundled[1][3].longPressItems)
        assertEquals("", bundled[1][3].longPress)
        assertEquals("【〔〖[", bundled[2][2].longPress)
        assertEquals("】〕〗]", bundled[2][3].longPress)

        // 控制键对齐
        assertEquals(KeyAction.Space, bundled[3][4].action)
        assertEquals(KeyAction.Backspace, bundled[4][4].action)
        assertEquals(KeyAction.SwitchLang, bundled[5][3].action)
        assertEquals(KeyAction.SymbolPage, bundled[5][4].action)
        assertEquals(KeyAction.SwitchSymbols, bundled[6][0].action)
        assertTrue(bundled[6][0].isAccent)
        assertEquals(KeyAction.NumberPad, bundled[6][1].action)
        assertEquals(KeyAction.Enter, bundled[6][4].action)

        // 左手镜像：R0–R2 保序，R3–R5 控制键移至左墙，R6 翻转为 [换行, ,, ., 123, 返回]
        val mirroredHex = HexGeometry.mirrorRowsForLeftHand(KeyboardLayouts.hex)
        val mirroredSym = HexGeometry.mirrorRowsForLeftHand(bundled)
        assertEquals(listOf("?", "!", ":", ";", "\\"), mirroredSym[0].map { it.label })
        assertEquals(listOf("\"", "'", "^", "_", "~"), mirroredSym[1].map { it.label })
        assertEquals(listOf("(", ")", "[", "]", "-"), mirroredSym[2].map { it.label })
        assertEquals(listOf("space", "x3c", "x3e", "x7b", "x7d"), mirroredSym[3].map { it.id })
        assertEquals(listOf("backspace", "x40", "x23", "x2f", "x3d"), mirroredSym[4].map { it.id })
        assertEquals(listOf("symbol_page", "switch_lang", "x24", "x25", "x26"), mirroredSym[5].map { it.id })
        assertEquals(listOf("enter", "comma", "period", "number_pad", "switch_symbols"), mirroredSym[6].map { it.id })
        assertEquals(KeyAction.NumberPad, mirroredHex[6][4].action)
        assertEquals(KeyAction.SwitchSymbols, mirroredSym[6][4].action)
    }

    @Test
    fun oneHandLockedHeightStaysIdenticalFrom60To100Percent() {
        val fullW = 1080f
        val density = 3f
        val edgePad = 12f
        val padTop = 9f
        val padBottom = 12f
        val gap = 9f
        val baseH = HexGeometry.measureHeightPx(fullW, 7, density, edgePad, padTop, padBottom, gap, refWidthPx = fullW)
        val baseGrid = HexGeometry.layout(KeyboardLayouts.hex, fullW, density, edgePad, padTop, gap, refWidthPx = fullW)
        for (pct in listOf(60, 67, 75, 90, 100)) {
            val w = fullW * pct / 100f
            val h = HexGeometry.measureHeightPx(w, 7, density, edgePad, padTop, padBottom, gap, refWidthPx = fullW)
            val g = HexGeometry.layout(KeyboardLayouts.hex, w, density, edgePad, padTop, gap, refWidthPx = fullW)
            assertEquals("height locked at $pct%", baseH, h)
            assertEquals("ry locked at $pct%", baseGrid.ry, g.ry, 1e-4f)
            assertEquals("totalHeight locked at $pct%", baseGrid.totalHeight, g.totalHeight, 1e-4f)
        }
    }

    @Test
    fun mirrorRowsForLeftHandMirrorsControlsAndPreservesLetterAndDigitOrder() {
        val mirroredHex = HexGeometry.mirrorRowsForLeftHand(KeyboardLayouts.hex)
        assertEquals(listOf("q", "e", "t", "u", "o"), mirroredHex[0].map { it.id })
        assertEquals(listOf("w", "r", "y", "i", "p"), mirroredHex[1].map { it.id })
        assertEquals(listOf("a", "d", "g", "j", "l"), mirroredHex[2].map { it.id })
        assertEquals(listOf("space", "s", "f", "h", "k"), mirroredHex[3].map { it.id })
        assertEquals(listOf("backspace", "z", "c", "b", "m"), mirroredHex[4].map { it.id })
        assertEquals(listOf("switch_lang", "switch_scheme", "x", "v", "n"), mirroredHex[5].map { it.id })
        assertEquals(listOf("enter", "comma", "period", "shift", "number_pad"), mirroredHex[6].map { it.id })

        val mirroredNum = HexGeometry.mirrorRowsForLeftHand(KeyboardLayouts.hexNumber)
        assertEquals(KeyAction.Space, mirroredNum[3][0].action)
        assertEquals(KeyAction.Backspace, mirroredNum[4][0].action)
        assertEquals(KeyAction.NumberPad, mirroredNum[5][0].action)
        assertEquals("symbol_page", mirroredNum[5][0].upFunc)
        assertEquals(KeyAction.Enter, mirroredNum[6][0].action)
        assertEquals(KeyAction.SwitchSymbols, mirroredNum[6][4].action)
        assertEquals(mirroredHex[6][4].action, KeyAction.NumberPad)
        // 数字 1-2-3 / 4-5-6 / 7-8-9 / 0-. 保持左到右顺序
        assertEquals(listOf("1", "2", "3"), mirroredNum[1].mapNotNull { (it.action as? KeyAction.Commit)?.text }.filter { it[0] in '0'..'9' })
        assertEquals(listOf("4", "5", "6"), mirroredNum[2].mapNotNull { (it.action as? KeyAction.Commit)?.text }.filter { it[0] in '0'..'9' })
        assertEquals(listOf("7", "8", "9"), mirroredNum[3].mapNotNull { (it.action as? KeyAction.Commit)?.text }.filter { it[0] in '0'..'9' })
        assertEquals(listOf("0", "."), mirroredNum[4].mapNotNull { (it.action as? KeyAction.Commit)?.text }.take(3).filter { it == "0" || it == "." })

        // 奇偶行错位几何保持不变
        val g = HexGeometry.layout(mirroredHex, 1080f, 3f, 12f, 6f, 9f)
        val r0c0 = g.cells.first { it.row == 0 && it.col == 0 }
        val r0c1 = g.cells.first { it.row == 0 && it.col == 1 }
        val r1c0 = g.cells.first { it.row == 1 && it.col == 0 }
        assertEquals(0.5f * (r0c1.cx - r0c0.cx), r1c0.cx - r0c0.cx, 1e-3f)
    }

    @Test
    fun conservativeVoronoiLegalMaskShiftsBoundarySafelyAndProtectsNonLetters() {
        val grid = HexGeometry.layout(KeyboardLayouts.hex, 1080f, 3f, 12f, 6f, 9f)
        val qIdx = grid.cells.indexOfFirst { it.key.id == "q" }
        val eIdx = grid.cells.indexOfFirst { it.key.id == "e" }
        val q = grid.cells[qIdx]
        val e = grid.cells[eIdx]
        val qOnlyMask = 1 shl ('q' - 'a')

        // legalMask == 0 与原最近邻完全一致
        val midX = (q.cx + e.cx) / 2f
        val midY = q.cy
        assertEquals(qIdx, HexGeometry.nearestHex(grid.cells, midX - 2f, midY, legalMask = 0))
        assertEquals(eIdx, HexGeometry.nearestHex(grid.cells, midX + 2f, midY, legalMask = 0))

        // 仅 q 合法：边界向死键 e 偏移约 14.6%（x = q + 0.573 * dist）
        val span = e.cx - q.cx
        val expectedShift = sqrt(HexGeometry.DEFAULT_ILLEGAL_WEIGHT) / (1f + sqrt(HexGeometry.DEFAULT_ILLEGAL_WEIGHT))
        assertEquals(0.573f, expectedShift, 0.002f)
        assertEquals(qIdx, HexGeometry.nearestHex(grid.cells, q.cx + span * 0.56f, midY, legalMask = qOnlyMask))
        assertEquals(eIdx, HexGeometry.nearestHex(grid.cells, q.cx + span * 0.59f, midY, legalMask = qOnlyMask))

        // 死键键心 >70% 区域仍稳稳归死键本身（半径保留 ~85.4% => 面积 ~72.9%）
        val deadKeepRadius = (1f - expectedShift) * 2f
        assertTrue(deadKeepRadius * deadKeepRadius > 0.70f)
        assertEquals(eIdx, HexGeometry.nearestHex(grid.cells, e.cx, e.cy, legalMask = qOnlyMask))
        assertEquals(eIdx, HexGeometry.nearestHex(grid.cells, e.cx - span * 0.35f, e.cy, legalMask = qOnlyMask))

        // 非字母功能键权重严格为 1.0f，绝不被合法字母侵占
        val kIdx = grid.cells.indexOfFirst { it.key.id == "k" }
        val spaceIdx = grid.cells.indexOfFirst { it.key.action == KeyAction.Space }
        val k = grid.cells[kIdx]
        val space = grid.cells[spaceIdx]
        val kOnlyMask = 1 shl ('k' - 'a')
        val ksMid = (k.cx + space.cx) / 2f
        assertEquals(spaceIdx, HexGeometry.nearestHex(grid.cells, ksMid + 2f, space.cy, legalMask = kOnlyMask))
        assertEquals(kIdx, HexGeometry.nearestHex(grid.cells, ksMid - 2f, space.cy, legalMask = kOnlyMask))
    }

    // ── HexGeometry 排布与高度测量 ──

    @Test
    fun layoutFitsWidthExactlyWithAlternatingHalfStepOffset() {
        val widthPx = 1080f
        val density = 3f // 360dp
        val edgePad = 12f
        val padTop = 6f
        val gap = 9f
        val grid = HexGeometry.layout(
            rows = KeyboardLayouts.hex,
            widthPx = widthPx,
            density = density,
            edgePadPx = edgePad,
            padTopPx = padTop,
            gapPx = gap,
        )

        assertEquals(35, grid.cells.size)
        val r0c0 = grid.cells.first { it.row == 0 && it.col == 0 }
        val r0c1 = grid.cells.first { it.row == 0 && it.col == 1 }
        val r1c0 = grid.cells.first { it.row == 1 && it.col == 0 }
        val r1c4 = grid.cells.first { it.row == 1 && it.col == 4 }

        // 偶数行首键左贴 edgePad，奇数行末键右贴 widthPx - edgePad
        assertEquals(edgePad, r0c0.bounds.left, 1e-3f)
        assertEquals(widthPx - edgePad, r1c4.bounds.right, 1e-3f)
        // 顶行上尖端贴 padTop
        assertEquals(padTop, r0c0.bounds.top, 1e-3f)

        // 奇数行偏移恰好为半个 stepX
        val stepX = r0c1.cx - r0c0.cx
        assertEquals(0.5f * stepX, r1c0.cx - r0c0.cx, 1e-3f)
        // 同行相邻键净距 == gap
        assertEquals(gap, r0c1.bounds.left - r0c0.bounds.right, 1e-3f)

        // 网格总高与末行下尖端一致，并与 measureHeightPx 一致
        val maxBottom = grid.cells.maxOf { it.bounds.bottom }
        assertEquals(maxBottom, grid.totalHeight, 1e-3f)
        val measuredNoBottom = HexGeometry.measureHeightPx(
            widthPx = widthPx,
            rowCount = 7,
            density = density,
            edgePadPx = edgePad,
            padTopPx = padTop,
            padBottomPx = 0f,
            gapPx = gap,
        )
        assertEquals(ceil(grid.totalHeight).toInt(), measuredNoBottom)
        val measuredWithBottom = HexGeometry.measureHeightPx(
            widthPx = widthPx,
            rowCount = 7,
            density = density,
            edgePadPx = edgePad,
            padTopPx = padTop,
            padBottomPx = 15f,
            gapPx = gap,
        )
        assertEquals(ceil(grid.totalHeight + 15f).toInt(), measuredWithBottom)
    }

    @Test
    fun aspectRatioAdaptsSmoothlyBetweenFullAndOneHandWidth() {
        val density = 3f
        val full = HexGeometry.layout(KeyboardLayouts.hex, 390f * density, density, 6f, 0f, 6f)
        val narrow = HexGeometry.layout(KeyboardLayouts.hex, 280f * density, density, 6f, 0f, 6f)
        val mid = HexGeometry.layout(KeyboardLayouts.hex, 325f * density, density, 6f, 0f, 6f)

        assertEquals(0.76f, full.ry / full.rx, 1e-4f)
        assertEquals(0.86f, narrow.ry / narrow.rx, 1e-4f)
        assertEquals(0.81f, mid.ry / mid.rx, 1e-4f)

        val scaled = HexGeometry.layout(KeyboardLayouts.hex, 390f * density, density, 6f, 0f, 6f, heightScale = 1.15f)
        assertEquals(full.ry * 1.15f, scaled.ry, 1e-3f)
    }

    @Test
    fun emptyLayoutReturnsZeroHeight() {
        val grid = HexGeometry.layout(emptyList(), 1080f, 3f, 6f, 4f, 6f)
        assertTrue(grid.cells.isEmpty())
        assertEquals(0f, grid.totalHeight, 1e-6f)
        assertEquals(0, HexGeometry.measureHeightPx(1080f, 0, 3f, 6f, 4f, 8f, 6f))
    }

    @Test
    fun wideLandscapeAndFoldableScreensStayBoundedAndCentered() {
        val density = 3f
        val edgePad = 4f * density
        val padTop = 2f * density
        val padBottom = 4f * density
        val gap = 3f * density

        for (widthDp in listOf(800f, 768f)) {
            val widthPx = widthDp * density
            val measuredPx = HexGeometry.measureHeightPx(
                widthPx = widthPx,
                rowCount = 7,
                density = density,
                edgePadPx = edgePad,
                padTopPx = padTop,
                padBottomPx = padBottom,
                gapPx = gap,
            )
            val measuredDp = measuredPx / density
            assertTrue("width=${widthDp}dp height=${measuredDp}dp should be <= 380dp", measuredDp <= 380f)

            val grid = HexGeometry.layout(
                rows = KeyboardLayouts.hex,
                widthPx = widthPx,
                density = density,
                edgePadPx = edgePad,
                padTopPx = padTop,
                gapPx = gap,
            )
            assertEquals(ceil(grid.totalHeight + padBottom).toInt(), measuredPx)
            assertTrue("ry clamped to MAX_RY_DP", grid.ry <= HexGeometry.MAX_RY_DP * density + 1e-3f)

            // 宽屏下网格水平居中，且有效宽度不超过 MAX_GRID_WIDTH_DP
            val r0c0 = grid.cells.first { it.row == 0 && it.col == 0 }
            val r1c4 = grid.cells.first { it.row == 1 && it.col == 4 }
            val leftMargin = r0c0.bounds.left
            val rightMargin = widthPx - r1c4.bounds.right
            assertEquals("centered left/right margin at ${widthDp}dp", leftMargin, rightMargin, 1e-3f)
            assertEquals(HexGeometry.MAX_GRID_WIDTH_DP * density, r1c4.bounds.right - r0c0.bounds.left, 1e-2f)
        }
    }

    @Test
    fun layoutSkipsSpacerCellsAndPreservesColumnSpacing() {
        val rows = listOf(
            listOf(
                KeyDef("a", KeyAction.Text('a'), id = "a"),
                KeyDef("", KeyAction.Spacer, id = "spacer"),
                KeyDef("b", KeyAction.Text('b'), id = "b"),
                KeyDef("c", KeyAction.Text('c'), id = "c"),
            ),
        )
        val grid = HexGeometry.layout(
            rows = rows,
            widthPx = 1080f,
            density = 3f,
            edgePadPx = 12f,
            padTopPx = 6f,
            gapPx = 9f,
        )
        assertEquals(3, grid.cells.size)
        assertTrue(grid.cells.none { it.key.action == KeyAction.Spacer })

        val a = grid.cells[0]
        val b = grid.cells[1]
        val c = grid.cells[2]
        assertEquals(0, a.col)
        assertEquals(2, b.col)
        assertEquals(3, c.col)

        val stepX = c.cx - b.cx
        assertEquals("spacer occupies exactly 1 stepX", 2f * stepX, b.cx - a.cx, 1e-3f)
    }

    // ── hexVertices ──

    @Test
    fun hexVerticesMatchExactPointyTopAnglesAndBounds() {
        val cx = 200f
        val cy = 150f
        val rx = 60f
        val ry = 45.6f
        val v = HexGeometry.hexVertices(cx, cy, rx, ry)
        assertEquals(12, v.size)
        val anglesDeg = listOf(-30.0, 30.0, 90.0, 150.0, 210.0, 270.0)
        anglesDeg.forEachIndexed { i, deg ->
            val rad = deg * PI / 180.0
            assertEquals("x$i", cx + rx * cos(rad).toFloat(), v[i * 2], 1e-4f)
            assertEquals("y$i", cy + ry * sin(rad).toFloat(), v[i * 2 + 1], 1e-4f)
        }
        val halfW = rx * sqrt(3f) / 2f
        val xs = (0 until 6).map { v[it * 2] }
        val ys = (0 until 6).map { v[it * 2 + 1] }
        assertEquals(cx - halfW, xs.min(), 1e-4f)
        assertEquals(cx + halfW, xs.max(), 1e-4f)
        assertEquals(cy - ry, ys.min(), 1e-4f)
        assertEquals(cy + ry, ys.max(), 1e-4f)
    }

    // ── nearestHex & withinTapZone ──

    @Test
    fun nearestHexReturnsMinusOneWhenEmptyAndHitsEveryCellCenterAndInterior() {
        assertEquals(-1, HexGeometry.nearestHex(emptyList(), 50f, 50f))

        val grid = HexGeometry.layout(KeyboardLayouts.hex, 1080f, 3f, 12f, 6f, 9f)
        for ((idx, cell) in grid.cells.withIndex()) {
            assertEquals("center of ${cell.key.id}", idx, HexGeometry.nearestHex(grid.cells, cell.cx, cell.cy))
            // 往每个顶点方向走 80% 距离仍必落在本键
            val verts = HexGeometry.hexVertices(cell.cx, cell.cy, cell.rx, cell.ry)
            for (k in 0 until 6) {
                val px = cell.cx + (verts[k * 2] - cell.cx) * 0.8f
                val py = cell.cy + (verts[k * 2 + 1] - cell.cy) * 0.8f
                assertEquals("vertex $k interior of ${cell.key.id}", idx, HexGeometry.nearestHex(grid.cells, px, py))
            }
        }

        // 斜向相邻两键中点两侧分别归属各自键
        val a = grid.cells.first { it.row == 0 && it.col == 1 } // e
        val b = grid.cells.first { it.row == 1 && it.col == 1 } // r
        val midX = (a.cx + b.cx) / 2f
        val midY = (a.cy + b.cy) / 2f
        assertEquals(grid.cells.indexOf(a), HexGeometry.nearestHex(grid.cells, midX - 2f, midY - 2f))
        assertEquals(grid.cells.indexOf(b), HexGeometry.nearestHex(grid.cells, midX + 2f, midY + 2f))
    }

    @Test
    fun withinTapZoneRespectsHexBoundaryAndMargin() {
        val grid = HexGeometry.layout(KeyboardLayouts.hex, 1080f, 3f, 12f, 6f, 9f)
        val cell = grid.cells.first { it.row == 2 && it.col == 2 }

        assertTrue(HexGeometry.withinTapZone(cell, cell.cx, cell.cy, 0f))
        // 所有 6 个顶点在 margin=0 时都在容差区内
        val verts = HexGeometry.hexVertices(cell.cx, cell.cy, cell.rx, cell.ry)
        for (k in 0 until 6) {
            assertTrue("vertex $k", HexGeometry.withinTapZone(cell, verts[k * 2], verts[k * 2 + 1], 0f))
        }
        // 外接矩形四角在六边形斜边外，margin=0 时应判为外部
        assertFalse(HexGeometry.withinTapZone(cell, cell.bounds.right, cell.bounds.bottom, 0f))
        assertFalse(HexGeometry.withinTapZone(cell, cell.bounds.left, cell.bounds.top, 0f))

        // 外扩 margin 后，左右边与上下尖端外侧 <= margin 仍在内，超出则在外
        val margin = 18f
        assertTrue(HexGeometry.withinTapZone(cell, cell.bounds.right + margin - 0.5f, cell.cy, margin))
        assertFalse(HexGeometry.withinTapZone(cell, cell.bounds.right + margin + 2f, cell.cy, margin))
        assertTrue(HexGeometry.withinTapZone(cell, cell.cx, cell.bounds.bottom + margin - 0.5f, margin))
        assertFalse(HexGeometry.withinTapZone(cell, cell.cx, cell.bounds.bottom + margin + 2f, margin))
    }

    // ── 奇键残码防误触刹车 & 亚感知落点校准 ──

    @Test
    fun isOddTailBrakeActiveHandlesMultiSegmentSingleCodeSlotFocusAndMohuMask() {
        // 多段奇键残码 -> true
        assertTrue(
            HexGeometry.isOddTailBrakeActive(
                composing = true,
                englishMode = false,
                inSlotFocus = false,
                preedit = "wf j",
                preeditSegmentDisplays = listOf("wf", "j"),
                nextKeyLegalMask = 0,
            ),
        )
        assertTrue(
            HexGeometry.isOddTailBrakeActive(
                composing = true,
                englishMode = false,
                inSlotFocus = false,
                preedit = "wf j",
                preeditSegmentDisplays = listOf("wf", " j ", ""),
                nextKeyLegalMask = 0,
            ),
        )
        // 单字一简（a + Space）-> false
        assertFalse(
            HexGeometry.isOddTailBrakeActive(
                composing = true,
                englishMode = false,
                inSlotFocus = false,
                preedit = "a",
                preeditSegmentDisplays = listOf("a"),
                nextKeyLegalMask = 0,
            ),
        )
        // 含空白占位段的单字残码（["", "a"]）-> 非空段数 < 2，返回 false
        assertFalse(
            HexGeometry.isOddTailBrakeActive(
                composing = true,
                englishMode = false,
                inSlotFocus = false,
                preedit = "a",
                preeditSegmentDisplays = listOf("", "a"),
                nextKeyLegalMask = 0,
            ),
        )
        // 偶键满码段 -> false
        assertFalse(
            HexGeometry.isOddTailBrakeActive(
                composing = true,
                englishMode = false,
                inSlotFocus = false,
                preedit = "wf jk",
                preeditSegmentDisplays = listOf("wf", "jk"),
                nextKeyLegalMask = 0,
            ),
        )
        // SlotFocus / 英文态 / 非 composing -> false
        assertFalse(
            HexGeometry.isOddTailBrakeActive(
                composing = true,
                englishMode = false,
                inSlotFocus = true,
                preedit = "wf j",
                preeditSegmentDisplays = listOf("wf", "j"),
                nextKeyLegalMask = 1,
            ),
        )
        assertFalse(
            HexGeometry.isOddTailBrakeActive(
                composing = true,
                englishMode = true,
                inSlotFocus = false,
                preedit = "wf j",
                preeditSegmentDisplays = listOf("wf", "j"),
                nextKeyLegalMask = 1,
            ),
        )
        assertFalse(
            HexGeometry.isOddTailBrakeActive(
                composing = false,
                englishMode = false,
                inSlotFocus = false,
                preedit = "wf j",
                preeditSegmentDisplays = listOf("wf", "j"),
                nextKeyLegalMask = 1,
            ),
        )
        // 魔虎 legalMask 兜底：>=3 个字母且 mask 非零 -> true；2 个字母 -> false
        assertTrue(
            HexGeometry.isOddTailBrakeActive(
                composing = true,
                englishMode = false,
                inSlotFocus = false,
                preedit = "nih",
                preeditSegmentDisplays = listOf("nih"),
                nextKeyLegalMask = 1 shl ('a' - 'a'),
            ),
        )
        assertFalse(
            HexGeometry.isOddTailBrakeActive(
                composing = true,
                englishMode = false,
                inSlotFocus = false,
                preedit = "ni",
                preeditSegmentDisplays = listOf("ni"),
                nextKeyLegalMask = 1 shl ('a' - 'a'),
            ),
        )
    }

    @Test
    fun oddTailBrakeShiftsSpaceAndSwitchSchemeInFullRightAndLeftMirroredLayouts() {
        val layouts = listOf(
            Triple("full", HexGeometry.layout(KeyboardLayouts.hex, 1080f, 3f, 12f, 6f, 9f), "k" to "n"),
            Triple("right", HexGeometry.layout(KeyboardLayouts.hex, 810f, 3f, 12f, 6f, 9f, refWidthPx = 1080f), "k" to "n"),
            Triple("left", HexGeometry.layout(HexGeometry.mirrorRowsForLeftHand(KeyboardLayouts.hex), 810f, 3f, 12f, 6f, 9f, refWidthPx = 1080f), "s" to "x"),
        )
        val expectedRatio = sqrt(HexGeometry.DEFAULT_ODD_TAIL_BRAKE_WEIGHT) /
            (1f + sqrt(HexGeometry.DEFAULT_ODD_TAIL_BRAKE_WEIGHT))
        assertEquals(0.5585f, expectedRatio, 0.002f)

        for ((name, grid, neighbors) in layouts) {
            val (spaceNeighborId, schemeNeighborId) = neighbors
            val spaceIdx = grid.cells.indexOfFirst { it.key.action == KeyAction.Space }
            val kIdx = grid.cells.indexOfFirst { it.key.id == spaceNeighborId }
            val space = grid.cells[spaceIdx]
            val k = grid.cells[kIdx]
            val dirToSpace = if (space.cx > k.cx) 1f else -1f
            val dist = kotlin.math.abs(space.cx - k.cx)

            // 刹车关闭：中点两侧分别归属各自键
            val mid = (k.cx + space.cx) / 2f
            assertEquals("$name space unbraked", spaceIdx, HexGeometry.nearestHex(grid.cells, mid + dirToSpace * 2f, space.cy, oddTailBrake = false))
            assertEquals("$name $spaceNeighborId unbraked", kIdx, HexGeometry.nearestHex(grid.cells, mid - dirToSpace * 2f, space.cy, oddTailBrake = false))

            // 刹车开启：靠邻键的约 12% 共享边丝带让给邻键，但 Space 键心 75%+ 照常触发
            val yieldedPoint = k.cx + dirToSpace * dist * 0.54f
            val keptPoint = k.cx + dirToSpace * dist * 0.58f
            assertEquals("$name space yields edge ribbon", kIdx, HexGeometry.nearestHex(grid.cells, yieldedPoint, space.cy, oddTailBrake = true))
            assertEquals("$name space keeps body", spaceIdx, HexGeometry.nearestHex(grid.cells, keptPoint, space.cy, oddTailBrake = true))
            assertEquals("$name space center intact", spaceIdx, HexGeometry.nearestHex(grid.cells, space.cx, space.cy, oddTailBrake = true))

            // SwitchScheme 同样受刹车保护（满宽/右手邻键 n，左手镜像邻键 x）
            val schemeIdx = grid.cells.indexOfFirst { it.key.action == KeyAction.SwitchScheme }
            val nIdx = grid.cells.indexOfFirst { it.key.id == schemeNeighborId }
            val scheme = grid.cells[schemeIdx]
            val n = grid.cells[nIdx]
            val dirToScheme = if (scheme.cx > n.cx) 1f else -1f
            val nsDist = kotlin.math.abs(scheme.cx - n.cx)
            assertEquals("$name scheme yields edge ribbon", nIdx, HexGeometry.nearestHex(grid.cells, n.cx + dirToScheme * nsDist * 0.54f, scheme.cy, oddTailBrake = true))
            assertEquals("$name scheme keeps center", schemeIdx, HexGeometry.nearestHex(grid.cells, scheme.cx, scheme.cy, oddTailBrake = true))
        }
    }

    @Test
    fun nearestHexAppliesCalibrationOffsetDirectionAndClampsRadiusRatio() {
        val grid = HexGeometry.layout(KeyboardLayouts.hex, 1080f, 3f, 12f, 6f, 9f)
        val qIdx = grid.cells.indexOfFirst { it.key.id == "q" }
        val eIdx = grid.cells.indexOfFirst { it.key.id == "e" }
        val q = grid.cells[qIdx]
        val e = grid.cells[eIdx]
        val midX = (q.cx + e.cx) / 2f

        val offsets = FloatArray(TouchCentroidCalibrator.OFFSETS_ARRAY_SIZE)
        // 把 q 的隐形中心右移超大值（100px），验证钳制到 <= 0.12 * min(rx, ry)
        offsets[('q' - 'a') * 2] = 100f
        val maxShift = kotlin.math.min(q.rx, q.ry) * TouchCentroidCalibrator.MAX_CELL_RADIUS_RATIO

        // 右移后，原中点右侧 maxShift*0.4 处应归 q
        assertEquals(qIdx, HexGeometry.nearestHex(grid.cells, midX + maxShift * 0.4f, q.cy, letterOffsetsPx = offsets))
        // 超出钳制上限的一半（maxShift*0.6）仍应归 e（证明被钳制在 <= 0.12 * minR）
        assertEquals(eIdx, HexGeometry.nearestHex(grid.cells, midX + maxShift * 0.6f, q.cy, letterOffsetsPx = offsets))

        // 非法 NaN 偏移安全忽略
        offsets[('q' - 'a') * 2] = Float.NaN
        assertEquals(eIdx, HexGeometry.nearestHex(grid.cells, midX + 2f, q.cy, letterOffsetsPx = offsets))
    }

    @Test
    fun oddTailBrakeLegalMaskAndMaxCalibrationOffsetsComposeSafelyForSpace() {
        val grid = HexGeometry.layout(KeyboardLayouts.hex, 1080f, 3f, 12f, 6f, 9f)
        val kIdx = grid.cells.indexOfFirst { it.key.id == "k" }
        val spaceIdx = grid.cells.indexOfFirst { it.key.action == KeyAction.Space }
        val k = grid.cells[kIdx]
        val space = grid.cells[spaceIdx]
        // 假设 k 为非法死键（仅有 q 合法），同时启用奇键刹车
        val legalMask = 1 shl ('q' - 'a')
        val midX = (k.cx + space.cx) / 2f

        // 无校准偏移时，1.8(非法死键) > 1.6(奇键刹车)，非法邻键 k 不得抢占 Space（中点归 Space）
        assertEquals(
            spaceIdx,
            HexGeometry.nearestHex(
                grid.cells,
                midX,
                space.cy,
                legalMask = legalMask,
                oddTailBrake = true,
                letterOffsetsPx = null,
            ),
        )

        // 叠加朝 Space 方向拉满的校准偏移（会被钳制到 <= 0.12 * min(rx, ry)）
        val offsets = FloatArray(TouchCentroidCalibrator.OFFSETS_ARRAY_SIZE)
        offsets[('k' - 'a') * 2] = 100f
        val maxShift = kotlin.math.min(k.rx, k.ry) * TouchCentroidCalibrator.MAX_CELL_RADIUS_RATIO
        val wK = sqrt(HexGeometry.DEFAULT_ILLEGAL_WEIGHT)
        val wS = sqrt(HexGeometry.DEFAULT_ODD_TAIL_BRAKE_WEIGHT)
        val effKCx = k.cx + maxShift
        val expectedBoundary = (wK * effKCx + wS * space.cx) / (wK + wS)

        // 精确验证三重权重叠加后的边界位置（且非法 k 的边界严格左于合法 k 的边界）
        assertEquals(
            spaceIdx,
            HexGeometry.nearestHex(
                grid.cells,
                expectedBoundary + 1f,
                space.cy,
                legalMask = legalMask,
                oddTailBrake = true,
                letterOffsetsPx = offsets,
            ),
        )
        assertEquals(
            kIdx,
            HexGeometry.nearestHex(
                grid.cells,
                expectedBoundary - 1f,
                space.cy,
                legalMask = legalMask,
                oddTailBrake = true,
                letterOffsetsPx = offsets,
            ),
        )
        // 合法 k（legalMask = 0）在同一偏移下会向右多占约 0.05 * span；非法 k 在该点已被压回 Space
        val legalOnlyMask = 0
        val legalBoundary = (effKCx + wS * space.cx) / (1f + wS)
        val between = (expectedBoundary + legalBoundary) / 2f
        assertEquals(
            kIdx,
            HexGeometry.nearestHex(
                grid.cells,
                between,
                space.cy,
                legalMask = legalOnlyMask,
                oddTailBrake = true,
                letterOffsetsPx = offsets,
            ),
        )
        assertEquals(
            spaceIdx,
            HexGeometry.nearestHex(
                grid.cells,
                between,
                space.cy,
                legalMask = legalMask,
                oddTailBrake = true,
                letterOffsetsPx = offsets,
            ),
        )
        // Space 键心在三重叠加下仍稳归 Space
        assertEquals(
            spaceIdx,
            HexGeometry.nearestHex(
                grid.cells,
                space.cx,
                space.cy,
                legalMask = legalMask,
                oddTailBrake = true,
                letterOffsetsPx = offsets,
            ),
        )
    }
}
