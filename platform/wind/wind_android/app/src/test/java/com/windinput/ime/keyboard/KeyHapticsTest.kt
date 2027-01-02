package com.windinput.ime.keyboard

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class KeyHapticsTest {

    /** 强度单调：调大一定不会变轻 */
    @Test
    fun amplitudeAndDurationGrowWithStrength() {
        for (s in 5 until 100) {
            assertTrue(KeyHaptics.amplitudeFor(s + 1) >= KeyHaptics.amplitudeFor(s))
            assertTrue(KeyHaptics.durationFor(s + 1) >= KeyHaptics.durationFor(s))
        }
    }

    /** 两端落在振动器接受的范围里：幅度 0 会抛异常，255 是上限 */
    @Test
    fun boundsAreValid() {
        assertEquals(255, KeyHaptics.amplitudeFor(100))
        assertTrue(KeyHaptics.amplitudeFor(0) >= 1)
        assertEquals(20L, KeyHaptics.durationFor(100))
    }

    private fun route(mode: KeyHaptics.Mode, vib: Boolean = true, prim: Boolean = true, amp: Boolean = true) =
        KeyHaptics.resolveRoute(mode, vib, prim, amp)

    @Test
    fun autoPicksFinestSupported() {
        assertEquals(KeyHaptics.Route.PRIMITIVE, route(KeyHaptics.Mode.AUTO))
        assertEquals(KeyHaptics.Route.AMPLITUDE, route(KeyHaptics.Mode.AUTO, prim = false))
        assertEquals(KeyHaptics.Route.DURATION, route(KeyHaptics.Mode.AUTO, prim = false, amp = false))
    }

    @Test
    fun forcedModeFallsBackWhenUnsupported() {
        assertEquals(KeyHaptics.Route.DURATION, route(KeyHaptics.Mode.AMPLITUDE, amp = false))
        assertEquals(KeyHaptics.Route.AMPLITUDE, route(KeyHaptics.Mode.AMPLITUDE))
        assertEquals(KeyHaptics.Route.DURATION, route(KeyHaptics.Mode.DURATION))
    }

    @Test
    fun systemModeOrNoVibratorUsesSystemFeedback() {
        assertEquals(KeyHaptics.Route.SYSTEM, route(KeyHaptics.Mode.SYSTEM))
        assertEquals(KeyHaptics.Route.SYSTEM, route(KeyHaptics.Mode.AUTO, vib = false))
    }

    private fun applies(key: String, route: KeyHaptics.Route, amp: Boolean = true) =
        KeyHaptics.paramApplies("ui.android.haptic_$key", route, amp)

    @Test
    fun pulseOnlyForAmplitudeAndPrimitiveTypeOnlyForPrimitive() {
        assertTrue(applies("pulse_ms", KeyHaptics.Route.AMPLITUDE))
        assertTrue(!applies("pulse_ms", KeyHaptics.Route.PRIMITIVE))
        assertTrue(!applies("pulse_ms", KeyHaptics.Route.DURATION))
        assertTrue(applies("primitive", KeyHaptics.Route.PRIMITIVE))
        assertTrue(!applies("primitive", KeyHaptics.Route.AMPLITUDE))
    }

    @Test
    fun systemRouteHidesEveryTuningParam() {
        for (k in listOf("strength", "wake_ms", "usage", "warmup", "pulse_ms", "primitive")) {
            assertTrue(k, !applies(k, KeyHaptics.Route.SYSTEM))
        }
        assertTrue(!applies("warmup", KeyHaptics.Route.DURATION, amp = false))
    }

    @Test
    fun hapticStyleParsingAndSystemStyleRoute() {
        assertEquals(KeyHaptics.HapticStyle.CRISP, KeyHaptics.HapticStyle.fromId(null))
        assertEquals(KeyHaptics.HapticStyle.CRISP, KeyHaptics.HapticStyle.fromId("unknown"))
        assertEquals(KeyHaptics.HapticStyle.CRISP, KeyHaptics.HapticStyle.fromId("crisp"))
        assertEquals(KeyHaptics.HapticStyle.SOFT, KeyHaptics.HapticStyle.fromId("soft"))
        assertEquals(KeyHaptics.HapticStyle.SYSTEM, KeyHaptics.HapticStyle.fromId("system"))
        assertEquals(
            KeyHaptics.Route.SYSTEM,
            KeyHaptics.resolveRoute(
                mode = KeyHaptics.Mode.AUTO,
                hasVibrator = true,
                primitives = true,
                amplitude = true,
                style = KeyHaptics.HapticStyle.SYSTEM,
            ),
        )
    }

    @Test
    fun feedbackKindsScaleMonotonicallyAndSoftStyleReducesStrength() {
        val base = 40
        val action = KeyHaptics.effectiveStrength(base, KeyHaptics.FeedbackKind.ACTION_KEY, KeyHaptics.HapticStyle.CRISP)
        val text = KeyHaptics.effectiveStrength(base, KeyHaptics.FeedbackKind.TEXT_KEY, KeyHaptics.HapticStyle.CRISP)
        val tick = KeyHaptics.effectiveStrength(base, KeyHaptics.FeedbackKind.TICK, KeyHaptics.HapticStyle.CRISP)
        val boundary = KeyHaptics.effectiveStrength(base, KeyHaptics.FeedbackKind.BOUNDARY, KeyHaptics.HapticStyle.CRISP)
        assertTrue("expected action > text > tick > boundary, got $action, $text, $tick, $boundary", action > text && text > tick && tick > boundary)

        for (kind in KeyHaptics.FeedbackKind.entries) {
            val crisp = KeyHaptics.effectiveStrength(base, kind, KeyHaptics.HapticStyle.CRISP)
            val soft = KeyHaptics.effectiveStrength(base, kind, KeyHaptics.HapticStyle.SOFT)
            assertTrue("$kind soft ($soft) should be lighter than crisp ($crisp)", soft < crisp)
            assertTrue(KeyHaptics.amplitudeFor(0, kind, KeyHaptics.HapticStyle.SOFT) in 1..255)
            assertTrue(KeyHaptics.amplitudeFor(100, kind, KeyHaptics.HapticStyle.CRISP) in 1..255)
            assertTrue(KeyHaptics.durationFor(100, kind, KeyHaptics.HapticStyle.CRISP) in 4L..20L)
            assertTrue(KeyHaptics.pulseDurationFor(12, kind, KeyHaptics.HapticStyle.SOFT) > KeyHaptics.pulseDurationFor(12, kind, KeyHaptics.HapticStyle.CRISP))
        }
    }

    @Test
    fun preferredPrimitivesMatchFeedbackSemantics() {
        assertEquals("click", KeyHaptics.preferredPrimitiveName(KeyHaptics.FeedbackKind.TEXT_KEY, "click"))
        assertEquals("thud", KeyHaptics.preferredPrimitiveName(KeyHaptics.FeedbackKind.TEXT_KEY, "thud"))
        assertEquals("low_tick", KeyHaptics.preferredPrimitiveName(KeyHaptics.FeedbackKind.ACTION_KEY, "click"))
        assertEquals("tick", KeyHaptics.preferredPrimitiveName(KeyHaptics.FeedbackKind.TICK, "click"))
        assertEquals("tick", KeyHaptics.preferredPrimitiveName(KeyHaptics.FeedbackKind.BOUNDARY, "click"))
    }
}
