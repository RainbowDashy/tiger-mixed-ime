package com.windinput.ime.swipe

import com.windinput.ime.keyboard.KeyAction
import com.windinput.ime.keyboard.KeyboardLayouts
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class GlideGeometryTest {

    private fun buildQwertyBoxes(originX: Float, originY: Float, width: Float, rowHeight: Float): List<GlideGeometry.KeyBox> {
        val rows = listOf(
            "qwertyuiop" to 0f,
            "asdfghjkl" to 0.5f,
            "zxcvbnm" to 1.5f,
        )
        val keyW = width / 10f
        val boxes = ArrayList<GlideGeometry.KeyBox>(26)
        rows.forEachIndexed { r, (letters, colOffset) ->
            val top = originY + r * rowHeight
            val bottom = top + rowHeight
            letters.forEachIndexed { c, ch ->
                val left = originX + (colOffset + c) * keyW
                val right = left + keyW
                boxes += GlideGeometry.KeyBox(
                    ch = ch,
                    cx = (left + right) * 0.5f,
                    cy = (top + bottom) * 0.5f,
                    left = left,
                    top = top,
                    right = right,
                    bottom = bottom,
                )
            }
        }
        return boxes
    }

    private fun buildHexBoxes(originX: Float, originY: Float, width: Float, height: Float): List<GlideGeometry.KeyBox> {
        val rows = KeyboardLayouts.hex
        val colW = width / 5.5f
        val rowH = height / rows.size.toFloat()
        val boxes = ArrayList<GlideGeometry.KeyBox>(26)
        rows.forEachIndexed { r, row ->
            val stagger = if (r % 2 == 1) colW * 0.5f else 0f
            val top = originY + r * rowH
            val bottom = top + rowH
            row.forEachIndexed { c, def ->
                val ch = (def.action as? KeyAction.Text)?.char ?: return@forEachIndexed
                if (ch !in 'a'..'z') return@forEachIndexed
                val left = originX + stagger + c * colW
                val right = left + colW
                boxes += GlideGeometry.KeyBox(
                    ch = ch,
                    cx = (left + right) * 0.5f,
                    cy = (top + bottom) * 0.5f,
                    left = left,
                    top = top,
                    right = right,
                    bottom = bottom,
                )
            }
        }
        return boxes
    }

    @Test
    fun qwertyPortraitAndOneHandMapToCanonicalFrameAndEnableDecoder() {
        val fullBoxes = buildQwertyBoxes(originX = 0f, originY = 20f, width = 1080f, rowHeight = 160f)
        val oneHandBoxes = buildQwertyBoxes(originX = 260f, originY = 20f, width = 820f, rowHeight = 140f)

        val fullSpec = GlideGeometry.buildLayoutSpec(fullBoxes, isHex = false)
        val oneHandSpec = GlideGeometry.buildLayoutSpec(oneHandBoxes, isHex = false)

        assertNotNull(fullSpec)
        assertNotNull(oneHandSpec)
        assertTrue(fullSpec!!.useQwertyDecoder)
        assertTrue(oneHandSpec!!.useQwertyDecoder)
        assertEquals(GlideGeometry.EN_LETTERS, fullSpec.letters)
        assertTrue("One-hand QWERTY must map to identical canonical coordinates", fullSpec.geometryEquals(oneHandSpec))

        // Canonical Q=(0.05, 0.1667), P=(0.95, 0.1667), G=(0.50, 0.50), M=(0.80, 0.8333)
        assertEquals(0.05f, fullSpec.cx['q' - 'a'], 1e-3f)
        assertEquals(0.1667f, fullSpec.cy['q' - 'a'], 1e-3f)
        assertEquals(0.95f, fullSpec.cx['p' - 'a'], 1e-3f)
        assertEquals(0.1667f, fullSpec.cy['p' - 'a'], 1e-3f)
        assertEquals(0.50f, fullSpec.cx['g' - 'a'], 1e-3f)
        assertEquals(0.50f, fullSpec.cy['g' - 'a'], 1e-3f)

        // Touching the center of 'q' and 'p' in one-hand pixel space lands exactly on canonical centers.
        val qBox = oneHandBoxes.first { it.ch == 'q' }
        val pBox = oneHandBoxes.first { it.ch == 'p' }
        assertEquals(oneHandSpec.cx['q' - 'a'], oneHandSpec.normalizeX(qBox.cx), 1e-4f)
        assertEquals(oneHandSpec.cy['q' - 'a'], oneHandSpec.normalizeY(qBox.cy), 1e-4f)
        assertEquals(oneHandSpec.cx['p' - 'a'], oneHandSpec.normalizeX(pBox.cx), 1e-4f)
        assertEquals(oneHandSpec.cy['p' - 'a'], oneHandSpec.normalizeY(pBox.cy), 1e-4f)
    }

    @Test
    fun hexLayoutNormalizesIntoUnitSquareAndDisablesQwertyDecoder() {
        val fullHex = buildHexBoxes(originX = 0f, originY = 0f, width = 1080f, height = 700f)
        val oneHandHex = buildHexBoxes(originX = 240f, originY = 40f, width = 800f, height = 620f)
        assertEquals(26, fullHex.size)

        val fullSpec = GlideGeometry.buildLayoutSpec(fullHex, isHex = true)
        val oneHandSpec = GlideGeometry.buildLayoutSpec(oneHandHex, isHex = true)
        assertNotNull(fullSpec)
        assertNotNull(oneHandSpec)
        assertFalse("Hex layout must disable QWERTY magic_macaw decoder", fullSpec!!.useQwertyDecoder)
        assertFalse(oneHandSpec!!.useQwertyDecoder)
        assertTrue("Scaled/offset one-hand Hex must match full Hex geometry", fullSpec.geometryEquals(oneHandSpec))

        for (i in 0 until 26) {
            assertTrue("cx[$i] out of (0,1): ${fullSpec.cx[i]}", fullSpec.cx[i] > 0f && fullSpec.cx[i] < 1f)
            assertTrue("cy[$i] out of (0,1): ${fullSpec.cy[i]}", fullSpec.cy[i] > 0f && fullSpec.cy[i] < 1f)
        }
        for (box in fullHex) {
            val idx = box.ch - 'a'
            assertEquals(fullSpec.cx[idx], fullSpec.normalizeX(box.cx), 1e-4f)
            assertEquals(fullSpec.cy[idx], fullSpec.normalizeY(box.cy), 1e-4f)
        }
    }

    @Test
    fun nonQwertyRectangularLayoutFallsBackToEncoderOnly() {
        // Reversed alphabet in QWERTY slots does not match canonical QWERTY coordinates.
        val qwerty = buildQwertyBoxes(0f, 0f, 1000f, 150f)
        val shuffled = qwerty.mapIndexed { i, box -> box.copy(ch = ('z' - i)) }
        val spec = GlideGeometry.buildLayoutSpec(shuffled, isHex = false)
        assertNotNull(spec)
        assertFalse(spec!!.useQwertyDecoder)
    }

    @Test
    fun incompleteOrDegenerateLayoutReturnsNull() {
        val partial = buildQwertyBoxes(0f, 0f, 1000f, 150f).dropLast(1)
        assertNull(GlideGeometry.buildLayoutSpec(partial, isHex = false))

        val collapsed = ('a'..'z').map { ch -> GlideGeometry.KeyBox(ch, 10f, 10f, 10f, 10f, 10f, 10f) }
        assertNull(GlideGeometry.buildLayoutSpec(collapsed, isHex = false))
    }

    @Test
    fun normalizePointsClampsCoordsAndEnforcesMonotonicTimestamps() {
        val spec = GlideGeometry.buildLayoutSpec(buildQwertyBoxes(0f, 0f, 1000f, 150f), isHex = false)!!
        val (nx, ny, nt) = GlideGeometry.normalizePoints(
            spec = spec,
            rawX = floatArrayOf(-500f, 500f, 5000f, 500f),
            rawY = floatArrayOf(-100f, 225f, 9999f, 225f),
            rawT = longArrayOf(1000L, 1000L, 995L, 1020L),
            count = 4,
        )
        assertEquals(4, nx.size)
        assertEquals(0f, nx[0], 1e-6f)
        assertEquals(0f, ny[0], 1e-6f)
        assertEquals(1f, nx[2], 1e-6f)
        assertEquals(1f, ny[2], 1e-6f)

        assertEquals(0f, nt[0], 1e-6f)
        assertTrue("duplicate timestamp must advance strictly", nt[1] > nt[0])
        assertTrue("backward timestamp must advance strictly", nt[2] > nt[1])
        assertEquals(20f, nt[3], 1e-4f)

        val (ex, ey, et) = GlideGeometry.normalizePoints(spec, FloatArray(0), FloatArray(0), LongArray(0), 0)
        assertEquals(0, ex.size)
        assertEquals(0, ey.size)
        assertEquals(0, et.size)
    }
}
