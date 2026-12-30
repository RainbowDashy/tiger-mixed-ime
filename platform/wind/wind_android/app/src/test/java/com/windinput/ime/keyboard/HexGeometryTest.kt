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

        // 3 个标点一键 + 29 个中文模式上滑
        val punctMain = keys.mapNotNull { (it.action as? KeyAction.Text)?.char?.takeIf { c -> c !in 'a'..'z' } }
        assertEquals(listOf(';', ',', '.'), punctMain)
        val zhSwipes = keys.mapNotNull { it.swipeUp }
        assertEquals(29, zhSwipes.size)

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
            assertEquals("$name x3b long_press", "^", byId.getValue("x3b").longPress)
            assertEquals("$name comma long_press", ",<;:\"'\\", byId.getValue("comma").longPress)
            assertEquals("$name period long_press", ".>?!^", byId.getValue("period").longPress)
            assertEquals("$name h zh swipe_up", '"', byId.getValue("h").swipeFor(english = false))
            assertEquals("$name h en swipe_up", '"', byId.getValue("h").swipeFor(english = true))
            assertNull("$name h enSwipeUp", byId.getValue("h").enSwipeUp)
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
            "x", "v", "n", "x3b", "switch_lang",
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
        repo.prewarm()

        // 写入覆盖文件后读取并缓存
        val file = File(dir, "layouts/hex.toml").apply { parentFile!!.mkdirs() }
        file.writeText(File("src/main/assets/data/layouts/hex.toml").readText())
        val first = repo.hexRows()
        val second = repo.hexRows()
        assertSame(first, second)
        assertEquals(KeyboardLayouts.hex, first)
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

    // ── HexSwipeMachine（双向水平光标/字位滑动） ──

    @Test
    fun swipeMachineScrubsLeftAndRightContinuouslyPerStep() {
        val m = HexSwipeMachine(activatePx = 30f, stepPx = 20f, horizontalRatio = 1.35f)
        assertEquals(HexSwipeMachine.Direction.NONE, m.direction)
        assertFalse(m.isActive)
        // 未按下不触发
        assertTrue(m.onMove(0f, 0f).isEmpty())

        m.onDown(200f, 100f)
        // 距离不足
        assertTrue(m.onMove(175f, 100f).isEmpty())
        assertEquals(HexSwipeMachine.Direction.NONE, m.direction)
        // 偏斜（|dx|=40, |dy|=35 => 40 <= 35*1.35=47.25）不触发
        assertTrue(m.onMove(160f, 135f).isEmpty())
        assertEquals(HexSwipeMachine.Direction.NONE, m.direction)

        // 左滑越过阈值：激活 LEFT，发 1 次 CursorLeft，anchor = 165
        assertEquals(listOf(HexSwipeMachine.Event.CursorLeft), m.onMove(165f, 105f))
        assertEquals(HexSwipeMachine.Direction.LEFT, m.direction)
        assertTrue(m.isActive)

        // 再左移不到 stepPx 不重复
        assertTrue(m.onMove(146f, 105f).isEmpty())
        // 越过 1 个 stepPx（165 - 145 = 20）：发 1 次 CursorLeft，anchor = 145
        assertEquals(listOf(HexSwipeMachine.Event.CursorLeft), m.onMove(145f, 105f))
        // 一次跳 2.5 个 stepPx（145 - 95 = 50）：连发 2 次 CursorLeft，anchor = 105
        assertEquals(
            listOf(HexSwipeMachine.Event.CursorLeft, HexSwipeMachine.Event.CursorLeft),
            m.onMove(95f, 105f),
        )

        // 滑过头后平滑反向右拉：anchor=105，右移不到 stepPx（124 - 105 = 19）不抖动
        assertTrue(m.onMove(124f, 105f).isEmpty())
        // 右移满 1 个 stepPx（125 - 105 = 20）：平滑切回 RIGHT 并发 CursorRight，anchor = 125
        assertEquals(listOf(HexSwipeMachine.Event.CursorRight), m.onMove(125f, 105f))
        assertEquals(HexSwipeMachine.Direction.RIGHT, m.direction)
        // 再右移 2.5 个 stepPx（175 - 125 = 50）：连发 2 次 CursorRight，anchor = 165
        assertEquals(
            listOf(HexSwipeMachine.Event.CursorRight, HexSwipeMachine.Event.CursorRight),
            m.onMove(175f, 105f),
        )

        m.reset()
        assertEquals(HexSwipeMachine.Direction.NONE, m.direction)
        assertFalse(m.isActive)
        assertTrue(m.onMove(0f, 0f).isEmpty())
    }

    @Test
    fun swipeMachineRightStartScrubsRightAndReversesLeftSmoothly() {
        val m = HexSwipeMachine(activatePx = 30f, stepPx = 20f)
        m.onDown(100f, 100f)
        // 右滑激活：发 1 次 CursorRight，anchor = 135
        assertEquals(listOf(HexSwipeMachine.Event.CursorRight), m.onMove(135f, 102f))
        assertEquals(HexSwipeMachine.Direction.RIGHT, m.direction)
        assertTrue(m.isActive)

        // 继续右移 2 个 stepPx（178 - 135 = 43）：发 2 次 CursorRight，anchor = 175
        assertEquals(
            listOf(HexSwipeMachine.Event.CursorRight, HexSwipeMachine.Event.CursorRight),
            m.onMove(178f, 102f),
        )
        // 反向左滑 2 个 stepPx（175 - 130 = 45）：平滑反向发 2 次 CursorLeft，anchor = 135
        assertEquals(
            listOf(HexSwipeMachine.Event.CursorLeft, HexSwipeMachine.Event.CursorLeft),
            m.onMove(130f, 102f),
        )
        assertEquals(HexSwipeMachine.Direction.LEFT, m.direction)

        // 下一次 onDown 自动重置
        m.onDown(100f, 100f)
        assertEquals(HexSwipeMachine.Direction.NONE, m.direction)
        assertFalse(m.isActive)
    }
}
