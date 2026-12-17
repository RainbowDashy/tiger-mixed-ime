package com.windinput.ime.swipe

import kotlin.math.abs

/**
 * Pure-JVM layout geometry normalization for FUTO Swipe (`honorable_sturgeon` + optional `magic_macaw`).
 *
 * - On standard 26-key QWERTY (including portrait, landscape, custom row heights, and one-hand mode):
 *   affine-maps the 3 alphabet rows onto FUTO's canonical QWERTY frame (`x in [0.05, 0.95]`,
 *   `y in [0.1667, 0.8333]`) so the paired `magic_macaw` English QWERTY decoder activates cleanly.
 * - On Hex 5·5 honeycomb layout (or any non-QWERTY 26-letter arrangement, including one-hand mode):
 *   normalizes the active letter bounding box into `[0, 1] x [0, 1]` and disables the fixed-layout
 *   decoder (`useQwertyDecoder = false`), using the layout-agnostic `honorable_sturgeon` encoder directly.
 */
object GlideGeometry {

    const val EN_LETTERS = "abcdefghijklmnopqrstuvwxyz"

    /** Letter key box in view-local pixel coordinates. */
    data class KeyBox(
        val ch: Char,
        val cx: Float,
        val cy: Float,
        val left: Float,
        val top: Float,
        val right: Float,
        val bottom: Float,
    )

    /** Normalized layout coordinates + view-pixel-to-model-frame affine transform. */
    data class LayoutSpec(
        val letters: String,
        val cx: FloatArray,
        val cy: FloatArray,
        val useQwertyDecoder: Boolean,
        val sx: Float,
        val ox: Float,
        val sy: Float,
        val oy: Float,
    ) {
        fun normalizeX(px: Float): Float = (px * sx + ox).coerceIn(0f, 1f)
        fun normalizeY(py: Float): Float = (py * sy + oy).coerceIn(0f, 1f)

        /** Structural equality ignoring minor floating-point noise (< 1e-4) to avoid redundant setMode(). */
        fun geometryEquals(other: LayoutSpec?): Boolean {
            if (other == null) return false
            if (useQwertyDecoder != other.useQwertyDecoder || letters != other.letters) return false
            if (cx.size != other.cx.size || cy.size != other.cy.size) return false
            for (i in cx.indices) {
                if (abs(cx[i] - other.cx[i]) > 1e-4f || abs(cy[i] - other.cy[i]) > 1e-4f) return false
            }
            return true
        }
    }

    // Canonical QWERTY coordinates matching FUTO's `magic_macaw` decoder (`SwipeDecoderDictionary.kt`),
    // in sorted `a..z` order over normalized [0, 1] range before (xScale=0.90, xOffset=0.05) and
    // (yScale=0.6666, yOffset=0.1667).
    private const val QWERTY_X_OFFSET = 0.05f
    private const val QWERTY_X_SCALE = 0.90f
    private const val QWERTY_Y_OFFSET = 0.1667f
    private const val QWERTY_Y_SCALE = 0.6666f
    private const val MAX_QWERTY_X_DEV = 0.12f
    private const val MAX_QWERTY_Y_DEV = 0.12f

    // Normalized [0, 1] unit positions for a..z inside QWERTY's 3-row letter box.
    private val CANONICAL_QWERTY_UNIT_X = floatArrayOf(
        /* a */ 0.0556f, /* b */ 0.6111f, /* c */ 0.3889f, /* d */ 0.2778f, /* e */ 0.2222f,
        /* f */ 0.3889f, /* g */ 0.5000f, /* h */ 0.6111f, /* i */ 0.7778f, /* j */ 0.7222f,
        /* k */ 0.8333f, /* l */ 0.9444f, /* m */ 0.8333f, /* n */ 0.7222f, /* o */ 0.8889f,
        /* p */ 1.0000f, /* q */ 0.0000f, /* r */ 0.3333f, /* s */ 0.1667f, /* t */ 0.4444f,
        /* u */ 0.6667f, /* v */ 0.5000f, /* w */ 0.1111f, /* x */ 0.2778f, /* y */ 0.5556f,
        /* z */ 0.1667f,
    )
    private val CANONICAL_QWERTY_UNIT_Y = floatArrayOf(
        /* a */ 0.5f, /* b */ 1.0f, /* c */ 1.0f, /* d */ 0.5f, /* e */ 0.0f,
        /* f */ 0.5f, /* g */ 0.5f, /* h */ 0.5f, /* i */ 0.0f, /* j */ 0.5f,
        /* k */ 0.5f, /* l */ 0.5f, /* m */ 1.0f, /* n */ 1.0f, /* o */ 0.0f,
        /* p */ 0.0f, /* q */ 0.0f, /* r */ 0.0f, /* s */ 0.5f, /* t */ 0.0f,
        /* u */ 0.0f, /* v */ 1.0f, /* w */ 0.0f, /* x */ 1.0f, /* y */ 0.0f,
        /* z */ 1.0f,
    )

    /**
     * Build a [LayoutSpec] from the currently measured letter key boxes in view-local pixel space.
     * Returns null if fewer than 26 distinct a..z keys are present or geometry is degenerate.
     */
    fun buildLayoutSpec(keys: List<KeyBox>, isHex: Boolean): LayoutSpec? {
        val byChar = arrayOfNulls<KeyBox>(26)
        for (k in keys) {
            val lo = k.ch.lowercaseChar()
            if (lo in 'a'..'z') {
                val idx = lo - 'a'
                if (byChar[idx] == null) {
                    byChar[idx] = k
                }
            }
        }
        for (i in 0 until 26) {
            if (byChar[i] == null) return null
        }

        val ordered = Array(26) { i -> byChar[i]!! }

        // Check if layout matches canonical English QWERTY (rectangular 3-row letter grid).
        if (!isHex) {
            val minCx = ordered.minOf { it.cx }
            val maxCx = ordered.maxOf { it.cx }
            val minCy = ordered.minOf { it.cy }
            val maxCy = ordered.maxOf { it.cy }
            val spanX = maxCx - minCx
            val spanY = maxCy - minCy
            if (spanX > 1f && spanY > 1f) {
                var qwertyMatch = true
                for (i in 0 until 26) {
                    val ux = (ordered[i].cx - minCx) / spanX
                    val uy = (ordered[i].cy - minCy) / spanY
                    if (abs(ux - CANONICAL_QWERTY_UNIT_X[i]) > MAX_QWERTY_X_DEV ||
                        abs(uy - CANONICAL_QWERTY_UNIT_Y[i]) > MAX_QWERTY_Y_DEV
                    ) {
                        qwertyMatch = false
                        break
                    }
                }
                if (qwertyMatch) {
                    val sx = QWERTY_X_SCALE / spanX
                    val sy = QWERTY_Y_SCALE / spanY
                    val ox = QWERTY_X_OFFSET - minCx * sx
                    val oy = QWERTY_Y_OFFSET - minCy * sy
                    val cx = FloatArray(26) { i -> CANONICAL_QWERTY_UNIT_X[i] * QWERTY_X_SCALE + QWERTY_X_OFFSET }
                    val cy = FloatArray(26) { i -> CANONICAL_QWERTY_UNIT_Y[i] * QWERTY_Y_SCALE + QWERTY_Y_OFFSET }
                    return LayoutSpec(
                        letters = EN_LETTERS,
                        cx = cx,
                        cy = cy,
                        useQwertyDecoder = true,
                        sx = sx,
                        ox = ox,
                        sy = sy,
                        oy = oy,
                    )
                }
            }
        }

        // Layout-agnostic path (Hex 5·5 honeycomb or any custom non-QWERTY layout):
        // map the outer bounding box of all 26 letter cells into [0, 1] x [0, 1] so edge keys
        // sit with natural half-key margins inside the DCT unit square.
        val minLeft = ordered.minOf { it.left }
        val maxRight = ordered.maxOf { it.right }
        val minTop = ordered.minOf { it.top }
        val maxBottom = ordered.maxOf { it.bottom }
        val w = maxRight - minLeft
        val h = maxBottom - minTop
        if (w <= 1f || h <= 1f) return null

        val sx = 1f / w
        val sy = 1f / h
        val ox = -minLeft * sx
        val oy = -minTop * sy
        val cx = FloatArray(26) { i -> (ordered[i].cx * sx + ox).coerceIn(0f, 1f) }
        val cy = FloatArray(26) { i -> (ordered[i].cy * sy + oy).coerceIn(0f, 1f) }
        return LayoutSpec(
            letters = EN_LETTERS,
            cx = cx,
            cy = cy,
            useQwertyDecoder = false,
            sx = sx,
            ox = ox,
            sy = sy,
            oy = oy,
        )
    }

    /** Transform raw view-pixel trajectory into normalized (x, y, t_rel_ms) arrays for SwipeDecoder. */
    fun normalizePoints(
        spec: LayoutSpec,
        rawX: FloatArray,
        rawY: FloatArray,
        rawT: LongArray,
        count: Int,
    ): Triple<FloatArray, FloatArray, FloatArray> {
        val n = count.coerceAtMost(minOf(rawX.size, rawY.size, rawT.size))
        if (n <= 0) return Triple(FloatArray(0), FloatArray(0), FloatArray(0))
        val t0 = rawT[0]
        val nx = FloatArray(n)
        val ny = FloatArray(n)
        val nt = FloatArray(n)
        var prevT = -1f
        for (i in 0 until n) {
            nx[i] = spec.normalizeX(rawX[i])
            ny[i] = spec.normalizeY(rawY[i])
            var dt = (rawT[i] - t0).coerceAtLeast(0L).toFloat()
            if (i > 0 && dt <= prevT) dt = prevT + 0.001f
            nt[i] = dt
            prevT = dt
        }
        return Triple(nx, ny, nt)
    }
}
