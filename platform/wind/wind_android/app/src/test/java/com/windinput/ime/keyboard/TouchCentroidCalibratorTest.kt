package com.windinput.ime.keyboard

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.hypot

class TouchCentroidCalibratorTest {

    private fun cal() = TouchCentroidCalibrator()

    @Test
    fun delayedConfirmAndDiscardProtectEmaFromTypos() {
        val c = cal()
        val rx = 30f
        val ry = 24f

        // 暂存 'a'，尚未确认 -> 样本数仍为 0
        c.stageTap(GripPosture.FULL, 'a', 102f, 100f, 100f, 100f, rx, ry, density = 1f, nowMs = 100L)
        assertTrue(c.hasPending)
        assertEquals(0, c.sampleCount(GripPosture.FULL, 'a'))

        // 退格丢弃 -> 样本数仍为 0，绝不污染 EMA
        c.discardPending()
        assertFalse(c.hasPending)
        assertEquals(0, c.sampleCount(GripPosture.FULL, 'a'))
        assertEquals(0f to 0f, c.offsetDp(GripPosture.FULL, 'a'))

        // 暂存 'a' 后再点按 'b' -> 'a' 自动确认，'b' 保持暂存
        c.stageTap(GripPosture.FULL, 'a', 102f, 100f, 100f, 100f, rx, ry, density = 1f, nowMs = 200L)
        c.stageTap(GripPosture.FULL, 'b', 201f, 199f, 200f, 200f, rx, ry, density = 1f, nowMs = 300L)
        assertEquals(1, c.sampleCount(GripPosture.FULL, 'a'))
        assertEquals(0, c.sampleCount(GripPosture.FULL, 'b'))

        // 确认动作提交 'b'
        assertTrue(c.confirmPending(350L))
        assertEquals(1, c.sampleCount(GripPosture.FULL, 'b'))
        assertFalse(c.hasPending)

        // 超龄样本（> MAX_PENDING_AGE_MS）丢弃不入 EMA
        c.stageTap(GripPosture.FULL, 'c', 102f, 100f, 100f, 100f, rx, ry, density = 1f, nowMs = 1000L)
        assertFalse(c.confirmPending(1000L + TouchCentroidCalibrator.MAX_PENDING_AGE_MS + 1L))
        assertEquals(0, c.sampleCount(GripPosture.FULL, 'c'))
    }

    @Test
    fun outlierRejectionAndSlowEmaMinSamplesGate() {
        val c = cal()
        val rx = 40f
        val ry = 20f // minR = 20dp, outlier limit = 9dp

        // 外点（10dp > 9dp）被剔除
        c.stageTap(GripPosture.FULL, 'k', 110f, 100f, 100f, 100f, rx, ry, density = 1f, nowMs = 100L)
        assertFalse(c.hasPending)
        assertFalse(c.confirmPending(150L))
        assertEquals(0, c.sampleCount(GripPosture.FULL, 'k'))

        // 连续 7 次合法偏差（2dp）确认后仍未达 MIN_SAMPLES(8)，输出全为 0
        val out = FloatArray(TouchCentroidCalibrator.OFFSETS_ARRAY_SIZE)
        for (i in 1 until TouchCentroidCalibrator.MIN_SAMPLES) {
            c.stageTap(GripPosture.FULL, 'k', 102f, 100f, 100f, 100f, rx, ry, density = 1f, nowMs = i * 100L)
            assertTrue(c.confirmPending(i * 100L + 20L))
            c.fillOffsetsPx(GripPosture.FULL, density = 3f, out = out)
            assertEquals(0f, out[('k' - 'a') * 2], 1e-6f)
        }

        // 第 8 次确认后生效
        c.stageTap(GripPosture.FULL, 'k', 102f, 100f, 100f, 100f, rx, ry, density = 1f, nowMs = 900L)
        assertTrue(c.confirmPending(920L))
        assertEquals(TouchCentroidCalibrator.MIN_SAMPLES, c.sampleCount(GripPosture.FULL, 'k'))
        c.fillOffsetsPx(GripPosture.FULL, density = 3f, out = out)
        val (dxDp, dyDp) = c.offsetDp(GripPosture.FULL, 'k')
        assertTrue("expected positive slow EMA dxDp, got $dxDp", dxDp > 0.4f && dxDp < 0.7f)
        assertEquals(0f, dyDp, 1e-6f)
        assertEquals(dxDp * 3f, out[('k' - 'a') * 2], 1e-4f)
        assertEquals(0f, out[('k' - 'a') * 2 + 1], 1e-4f)
    }

    @Test
    fun emaVectorIsClampedToMaxOffsetDp() {
        val c = cal()
        val rx = 40f
        val ry = 40f // outlier limit = 18dp, far larger than MAX_OFFSET_DP (2.5dp)

        repeat(250) { i ->
            c.stageTap(GripPosture.FULL, 'm', 110f, 110f, 100f, 100f, rx, ry, density = 1f, nowMs = i * 20L)
            c.confirmPending(i * 20L + 10L)
        }
        val (dxDp, dyDp) = c.offsetDp(GripPosture.FULL, 'm')
        assertEquals(TouchCentroidCalibrator.MAX_OFFSET_DP, hypot(dxDp, dyDp), 1e-3f)
        assertTrue(dxDp > 0f && dyDp > 0f)
    }

    @Test
    fun posturesAreStrictlyIsolatedAndCrossPostureDiscardsPending() {
        val c = cal()
        assertEquals(GripPosture.FULL, GripPosture.fromOneHandMode("off"))
        assertEquals(GripPosture.FULL, GripPosture.fromOneHandMode(null))
        assertEquals(GripPosture.ONE_HAND_LEFT, GripPosture.fromOneHandMode("left"))
        assertEquals(GripPosture.ONE_HAND_RIGHT, GripPosture.fromOneHandMode("right"))

        repeat(10) { i ->
            c.stageTap(GripPosture.ONE_HAND_RIGHT, 'e', 102f, 100f, 100f, 100f, 30f, 24f, density = 1f, nowMs = i * 20L)
            c.confirmPending(i * 20L + 10L)
        }
        val outRight = FloatArray(52)
        val outLeft = FloatArray(52)
        val outFull = FloatArray(52)
        c.fillOffsetsPx(GripPosture.ONE_HAND_RIGHT, 1f, outRight)
        c.fillOffsetsPx(GripPosture.ONE_HAND_LEFT, 1f, outLeft)
        c.fillOffsetsPx(GripPosture.FULL, 1f, outFull)

        val eIdx = ('e' - 'a') * 2
        assertTrue(outRight[eIdx] > 0f)
        assertEquals(0f, outLeft[eIdx], 1e-6f)
        assertEquals(0f, outFull[eIdx], 1e-6f)

        // 跨握姿 stageTap 丢弃上一握姿 pending
        c.stageTap(GripPosture.ONE_HAND_LEFT, 'f', 102f, 100f, 100f, 100f, 30f, 24f, density = 1f, nowMs = 500L)
        c.stageTap(GripPosture.FULL, 'g', 102f, 100f, 100f, 100f, 30f, 24f, density = 1f, nowMs = 520L)
        assertEquals(0, c.sampleCount(GripPosture.ONE_HAND_LEFT, 'f'))
    }

    @Test
    fun disabledCalibratorIgnoresUpdatesAndOutputsZeros() {
        val c = cal()
        repeat(10) { i ->
            c.stageTap(GripPosture.FULL, 'a', 102f, 100f, 100f, 100f, 30f, 24f, density = 1f, nowMs = i * 20L)
            c.confirmPending(i * 20L + 10L)
        }
        c.stageTap(GripPosture.FULL, 'a', 102f, 100f, 100f, 100f, 30f, 24f, density = 1f, nowMs = 500L)
        c.enabled = false
        assertFalse(c.hasPending)
        val out = FloatArray(52) { 99f }
        c.fillOffsetsPx(GripPosture.FULL, 2f, out)
        assertTrue(out.all { it == 0f })

        c.stageTap(GripPosture.FULL, 'b', 102f, 100f, 100f, 100f, 30f, 24f, density = 1f, nowMs = 600L)
        assertFalse(c.confirmPending(610L))
        assertEquals(0, c.sampleCount(GripPosture.FULL, 'b'))
    }

    @Test
    fun encodeDecodeRoundTripAndMalformedDataTolerance() {
        val c = cal()
        repeat(10) { i ->
            c.stageTap(GripPosture.FULL, 'q', 102f, 99f, 100f, 100f, 30f, 24f, density = 1f, nowMs = i * 20L)
            c.confirmPending(i * 20L + 10L)
            c.stageTap(GripPosture.ONE_HAND_LEFT, 'z', 98f, 101f, 100f, 100f, 30f, 24f, density = 1f, nowMs = i * 20L + 5L)
            c.confirmPending(i * 20L + 15L)
        }
        assertTrue(c.dirty)
        val encoded = c.encode()
        c.markFlushed()
        assertFalse(c.dirty)

        val restored = cal()
        restored.decode(encoded)
        assertFalse(restored.dirty)
        assertEquals(c.sampleCount(GripPosture.FULL, 'q'), restored.sampleCount(GripPosture.FULL, 'q'))
        assertEquals(c.offsetDp(GripPosture.FULL, 'q').first, restored.offsetDp(GripPosture.FULL, 'q').first, 1e-5f)
        assertEquals(c.offsetDp(GripPosture.FULL, 'q').second, restored.offsetDp(GripPosture.FULL, 'q').second, 1e-5f)
        assertEquals(c.sampleCount(GripPosture.ONE_HAND_LEFT, 'z'), restored.sampleCount(GripPosture.ONE_HAND_LEFT, 'z'))

        // 坏数据 / NaN / 超限钳制 / 未知版本容错
        restored.decode("v1|full:a,NaN,0,5;b,10,0,9;1,1,1,9;c,1,2,-3;bad|bogus:d,1,1,9")
        assertEquals(0, restored.sampleCount(GripPosture.FULL, 'a'))
        assertEquals(9, restored.sampleCount(GripPosture.FULL, 'b'))
        assertEquals(TouchCentroidCalibrator.MAX_OFFSET_DP, restored.offsetDp(GripPosture.FULL, 'b').first, 1e-4f)
        assertEquals(0, restored.sampleCount(GripPosture.FULL, 'c'))
        assertEquals(0, restored.sampleCount(GripPosture.FULL, 'd'))

        restored.decode("v99|full:a,1,1,10")
        assertEquals(0, restored.sampleCount(GripPosture.FULL, 'a'))

        restored.decode(null)
        assertEquals(0, restored.sampleCount(GripPosture.FULL, 'b'))
    }

    @Test
    fun clearAllResetsTablesPendingAndDirtyFlags() {
        val c = cal()
        repeat(8) { i ->
            c.stageTap(GripPosture.FULL, 'a', 102f, 100f, 100f, 100f, 30f, 24f, density = 1f, nowMs = i * 20L)
            c.confirmPending(i * 20L + 10L)
        }
        c.stageTap(GripPosture.FULL, 'b', 102f, 100f, 100f, 100f, 30f, 24f, density = 1f, nowMs = 500L)
        assertTrue(c.dirty)
        assertTrue(c.hasPending)
        c.clearAll()
        assertFalse(c.dirty)
        assertFalse(c.hasPending)
        assertEquals(0, c.updatesSinceFlush)
        assertEquals(0, c.sampleCount(GripPosture.FULL, 'a'))
    }

    @Test
    fun clockRollbackDiscardsPendingWithoutPollutingEma() {
        val c = cal()
        c.stageTap(GripPosture.FULL, 'a', 102f, 100f, 100f, 100f, 30f, 24f, density = 1f, nowMs = 5000L)
        assertTrue(c.hasPending)
        // confirmPending 时钟倒退（nowMs < pendingTimeMs）-> 丢弃不污染 EMA
        assertFalse(c.confirmPending(4999L))
        assertFalse(c.hasPending)
        assertEquals(0, c.sampleCount(GripPosture.FULL, 'a'))
        assertEquals(0f to 0f, c.offsetDp(GripPosture.FULL, 'a'))

        // stageTap 时钟倒退 -> 同样丢弃上一拍 pending
        c.stageTap(GripPosture.FULL, 'b', 102f, 100f, 100f, 100f, 30f, 24f, density = 1f, nowMs = 5000L)
        c.stageTap(GripPosture.FULL, 'c', 102f, 100f, 100f, 100f, 30f, 24f, density = 1f, nowMs = 4500L)
        assertEquals(0, c.sampleCount(GripPosture.FULL, 'b'))
        assertTrue(c.hasPending)
    }

    @Test
    fun saturatingIncrementPreventsOverflowAtIntMaxValue() {
        val c = cal()
        c.decode("v1|full:a,1.0,-0.5,${Int.MAX_VALUE}")
        assertEquals(Int.MAX_VALUE, c.sampleCount(GripPosture.FULL, 'a'))

        c.stageTap(GripPosture.FULL, 'a', 102f, 100f, 100f, 100f, 30f, 24f, density = 1f, nowMs = 100L)
        assertTrue(c.confirmPending(120L))
        assertEquals(Int.MAX_VALUE, c.sampleCount(GripPosture.FULL, 'a'))

        val encoded = c.encode()
        assertTrue("encoded must contain 'a,' with Int.MAX_VALUE, got: $encoded", encoded.contains(",${Int.MAX_VALUE}"))
        val restored = cal()
        restored.decode(encoded)
        assertEquals(Int.MAX_VALUE, restored.sampleCount(GripPosture.FULL, 'a'))
    }
}
