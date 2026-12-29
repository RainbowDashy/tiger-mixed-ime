package com.windinput.ime.keyboard

import com.windinput.ime.core.AmendPhase
import com.windinput.ime.core.AmendUiState
import com.windinput.ime.core.PreeditFocusKind
import com.windinput.ime.core.PreeditSegment
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class AmendUiTest {

    @Test
    fun emptyPreeditAlwaysHidesAmendControls() {
        val ui = AmendUiState(phase = AmendPhase.NORMAL, canAmend = true)
        assertFalse(AmendUiPresenter.present(ui, hasPreedit = false).visible)
        assertFalse(
            AmendUiPresenter.present(
                AmendUiState(phase = AmendPhase.CAPSULE_AUX1, auxKeys = "s", canAmend = true),
                hasPreedit = false,
            ).visible,
        )
    }

    @Test
    fun normalPhaseShowsLightweightChipOnlyWhenAmendable() {
        val hidden = AmendUiPresenter.present(AmendUiState(phase = AmendPhase.NORMAL, canAmend = false), true)
        assertFalse(hidden.visible)

        val shown = AmendUiPresenter.present(AmendUiState(phase = AmendPhase.NORMAL, canAmend = true), true)
        assertTrue(shown.visible)
        assertEquals("补码", shown.chipText)
        assertEquals(AmendChipAction.TRIGGER, shown.chipAction)
        assertFalse(shown.showConfirm)
        assertFalse(shown.showCancel)
        assertFalse(shown.isWarning)
    }

    @Test
    fun slotEmptyShowsCapsuleAndCancelWithoutConfirm() {
        val pres = AmendUiPresenter.present(
            AmendUiState(phase = AmendPhase.SLOT_EMPTY, digitPinsOnly = true, canAmend = true),
            hasPreedit = true,
        )
        assertTrue(pres.visible)
        assertEquals("[+__]", pres.chipText)
        assertEquals(AmendChipAction.TRIGGER, pres.chipAction)
        assertFalse(pres.showConfirm)
        assertTrue(pres.showCancel)
        assertFalse(pres.isWarning)
    }

    @Test
    fun capsuleAux1ShowsAuxKeyWithConfirmAndCancel() {
        val pres = AmendUiPresenter.present(
            AmendUiState(phase = AmendPhase.CAPSULE_AUX1, auxKeys = "s", digitPinsOnly = true, canAmend = true),
            hasPreedit = true,
        )
        assertTrue(pres.visible)
        assertEquals("[+s_]", pres.chipText)
        assertEquals(AmendChipAction.CONFIRM, pres.chipAction)
        assertTrue(pres.showConfirm)
        assertTrue(pres.showCancel)
        assertFalse(pres.isWarning)
    }

    @Test
    fun capsuleAux2HoldRendersWarningCapsule() {
        val pres = AmendUiPresenter.present(
            AmendUiState(
                phase = AmendPhase.CAPSULE_AUX2_HOLD,
                auxKeys = "sb",
                warning = "+s · b? 低置信跨位，默认保 1 码",
                digitPinsOnly = true,
                canAmend = true,
            ),
            hasPreedit = true,
        )
        assertTrue(pres.visible)
        assertEquals("[+s·b?]", pres.chipText)
        assertEquals(AmendChipAction.CONFIRM, pres.chipAction)
        assertTrue(pres.showConfirm)
        assertTrue(pres.showCancel)
        assertTrue(pres.isWarning)
    }

    @Test
    fun lockedFocusSwitchesBetweenBareLockAndAuxCapsule() {
        val bare = AmendUiPresenter.present(
            AmendUiState(phase = AmendPhase.LOCKED_FOCUS, focusSpanIndex = 1, digitPinsOnly = true, canAmend = true),
            hasPreedit = true,
        )
        assertEquals("锁格", bare.chipText)
        assertEquals(AmendChipAction.TRIGGER, bare.chipAction)
        assertFalse(bare.showConfirm)
        assertTrue(bare.showCancel)

        val withAux = AmendUiPresenter.present(
            AmendUiState(
                phase = AmendPhase.LOCKED_FOCUS,
                auxKeys = "k",
                focusSpanIndex = 1,
                digitPinsOnly = true,
                canAmend = true,
            ),
            hasPreedit = true,
        )
        assertEquals("[+k_]", withAux.chipText)
        assertEquals(AmendChipAction.CONFIRM, withAux.chipAction)
        assertTrue(withAux.showConfirm)
        assertTrue(withAux.showCancel)
    }

    @Test
    fun segmentLabelIncludesSurfaceOnlyWhenHighlighted() {
        assertEquals(
            "wf",
            AmendUiPresenter.segmentLabel(
                PreeditSegment(display = "wf", surface = "写", suspectLevel = 1, focusKind = PreeditFocusKind.NONE, spanIndex = 0),
            ),
        )
        assertEquals(
            "写·wf",
            AmendUiPresenter.segmentLabel(
                PreeditSegment(display = "wf", surface = "写", focusKind = PreeditFocusKind.LOCKED_SOLID, spanIndex = 0),
            ),
        )
        assertEquals(
            "写·wf",
            AmendUiPresenter.segmentLabel(
                PreeditSegment(display = "wf", surface = "写", focusKind = PreeditFocusKind.SOFT_SUSPECT, spanIndex = 0),
            ),
        )
        // English/non-surface segment does not duplicate display as "rust·rust".
        assertEquals(
            "rust",
            AmendUiPresenter.segmentLabel(
                PreeditSegment(display = "rust", surface = "rust", focusKind = PreeditFocusKind.LOCKED_SOLID, spanIndex = 0),
            ),
        )
    }

    @Test
    fun expandedSummaryAppendsActiveCapsule() {
        assertEquals(
            "wf jg",
            AmendUiPresenter.expandedSummary("wf jg", AmendUiState(phase = AmendPhase.NORMAL, canAmend = true)),
        )
        assertEquals(
            "wf jg  [+s_]",
            AmendUiPresenter.expandedSummary("wf jg", AmendUiState(phase = AmendPhase.CAPSULE_AUX1, auxKeys = "s")),
        )
    }

    @Test
    fun withAlphaReplacesTopByteCleanly() {
        assertEquals(0x80112233.toInt(), AmendUiPresenter.withAlpha(0xFF112233.toInt(), 0x80))
        assertEquals(0x00112233, AmendUiPresenter.withAlpha(0xFF112233.toInt(), -5))
        assertEquals(0xFF112233.toInt(), AmendUiPresenter.withAlpha(0x00112233, 999))
    }
}
