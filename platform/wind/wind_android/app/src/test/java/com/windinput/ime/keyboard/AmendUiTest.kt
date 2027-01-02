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

    // ── AmendUiPresenter (2-state Normal ↔ SlotFocus) ──

    @Test
    fun emptyPreeditAlwaysHidesAmendControls() {
        val ui = AmendUiState(phase = AmendPhase.NORMAL, canAmend = true)
        assertFalse(AmendUiPresenter.present(ui, hasPreedit = false).visible)
        assertFalse(
            AmendUiPresenter.present(
                AmendUiState(phase = AmendPhase.SLOT_FOCUS, auxKeys = "s", canAmend = true),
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
        assertEquals("改字", shown.chipText)
        assertEquals(AmendChipAction.TRIGGER, shown.chipAction)
        assertFalse(shown.showConfirm)
        assertFalse(shown.showCancel)
        assertFalse(shown.isWarning)
    }

    @Test
    fun slotFocusBareShowsFocusSurfaceAndCancelWithoutConfirm() {
        val pres = AmendUiPresenter.present(
            AmendUiState(
                phase = AmendPhase.SLOT_FOCUS,
                focusSpanIndex = 1,
                focusSurface = "但",
                focusRawCode = "da",
                digitPinsOnly = true,
                canAmend = true,
            ),
            hasPreedit = true,
        )
        assertTrue(pres.visible)
        assertEquals("改·但", pres.chipText)
        assertEquals(AmendChipAction.TRIGGER, pres.chipAction)
        assertFalse(pres.showConfirm)
        assertTrue(pres.showCancel)
        assertFalse(pres.isWarning)
    }

    @Test
    fun slotFocusWithAuxShowsConfirmAndCancelAndWarningState() {
        val clean = AmendUiPresenter.present(
            AmendUiState(
                phase = AmendPhase.SLOT_FOCUS,
                auxKeys = "s",
                focusSpanIndex = 0,
                focusSurface = "蛋",
                focusRawCode = "da",
                digitPinsOnly = true,
                canAmend = true,
            ),
            hasPreedit = true,
        )
        assertTrue(clean.visible)
        assertEquals("[+s_]", clean.chipText)
        assertEquals(AmendChipAction.CONFIRM, clean.chipAction)
        assertTrue(clean.showConfirm)
        assertTrue(clean.showCancel)
        assertFalse(clean.isWarning)

        val warned = AmendUiPresenter.present(
            AmendUiState(
                phase = AmendPhase.SLOT_FOCUS,
                auxKeys = "s",
                warning = "+sx 无匹配",
                digitPinsOnly = true,
                canAmend = true,
            ),
            hasPreedit = true,
        )
        assertTrue(warned.isWarning)
    }

    @Test
    fun slotFocusEditingRawShowsConfirmOnlyWhenDraftIsConfirmable() {
        // MohuZrm 1-key CJK draft (0 candidates, empty focusSurface) MUST hide `✓`.
        val mohuOneKeyUi = AmendUiState(
            phase = AmendPhase.SLOT_FOCUS,
            focusSpanIndex = 2,
            focusRawCode = "j",
            focusSurface = "",
            editingRaw = true,
            warning = "继续输入第 2 码",
            digitPinsOnly = true,
            canAmend = true,
        )
        assertFalse(AmendUiPresenter.canConfirm(mohuOneKeyUi, hasCandidates = false))
        val mohuOneKey = AmendUiPresenter.present(mohuOneKeyUi, hasPreedit = true, hasCandidates = false)
        assertTrue(mohuOneKey.visible)
        assertEquals("✎ j|", mohuOneKey.chipText)
        assertEquals(AmendChipAction.NONE, mohuOneKey.chipAction)
        assertFalse(mohuOneKey.showConfirm)
        assertTrue(mohuOneKey.showCancel)
        assertTrue(mohuOneKey.isWarning)

        // Tiger 1-key CJK draft with Single1 candidate (`m` -> `大`) shows `✓`.
        val tigerOneKeyUi = AmendUiState(
            phase = AmendPhase.SLOT_FOCUS,
            focusSpanIndex = 0,
            focusRawCode = "m",
            focusSurface = "大",
            editingRaw = true,
            digitPinsOnly = true,
            canAmend = true,
        )
        assertTrue(AmendUiPresenter.canConfirm(tigerOneKeyUi, hasCandidates = true))
        val tigerOneKey = AmendUiPresenter.present(tigerOneKeyUi, hasPreedit = true, hasCandidates = true)
        assertTrue(tigerOneKey.visible)
        assertEquals("✎ m|", tigerOneKey.chipText)
        assertEquals(AmendChipAction.CONFIRM, tigerOneKey.chipAction)
        assertTrue(tigerOneKey.showConfirm)
        assertTrue(tigerOneKey.showCancel)

        // Non-CJK 1-key & multi-key draft (0 CJK candidates, focusSurface == focusRawCode) shows `✓`.
        val nonCjkOneKeyUi = AmendUiState(
            phase = AmendPhase.SLOT_FOCUS,
            focusSpanIndex = 0,
            focusRawCode = "M",
            focusSurface = "M",
            editingRaw = true,
            digitPinsOnly = true,
            canAmend = true,
        )
        assertTrue(AmendUiPresenter.canConfirm(nonCjkOneKeyUi, hasCandidates = false))
        val nonCjkOneKey = AmendUiPresenter.present(nonCjkOneKeyUi, hasPreedit = true, hasCandidates = false)
        assertTrue(nonCjkOneKey.showConfirm)
        assertEquals(AmendChipAction.CONFIRM, nonCjkOneKey.chipAction)

        // >=2-key draft shows `✓` even when caller passes hasCandidates = false.
        val twoKeyUi = AmendUiState(
            phase = AmendPhase.SLOT_FOCUS,
            focusSpanIndex = 1,
            focusRawCode = "aa",
            editingRaw = true,
            digitPinsOnly = true,
            canAmend = true,
        )
        assertTrue(AmendUiPresenter.canConfirm(twoKeyUi, hasCandidates = false))
        assertTrue(AmendUiPresenter.present(twoKeyUi, hasPreedit = true, hasCandidates = false).showConfirm)

        // Empty draft hides `✓` and keeps TRIGGER / cancel.
        val emptyUi = AmendUiState(
            phase = AmendPhase.SLOT_FOCUS,
            focusSpanIndex = 2,
            focusRawCode = "",
            editingRaw = true,
            digitPinsOnly = true,
            canAmend = true,
        )
        assertFalse(AmendUiPresenter.canConfirm(emptyUi, hasCandidates = false))
        val empty = AmendUiPresenter.present(emptyUi, hasPreedit = true, hasCandidates = false)
        assertTrue(empty.visible)
        assertEquals("✎ |", empty.chipText)
        assertEquals(AmendChipAction.TRIGGER, empty.chipAction)
        assertFalse(empty.showConfirm)
        assertTrue(empty.showCancel)
    }

    @Test
    fun segmentLabelAndTileLabelFormatAllFourFocusKinds() {
        val normal = PreeditSegment(display = "wf", surface = "写", suspectLevel = 1, focusKind = PreeditFocusKind.NONE, spanIndex = 0)
        val focused = PreeditSegment(display = "da", surface = "但", focusKind = PreeditFocusKind.SLOT_FOCUS, spanIndex = 1)
        val editing = PreeditSegment(display = "d", surface = "", focusKind = PreeditFocusKind.EDITING_RAW, spanIndex = 1)
        val editingEmpty = PreeditSegment(display = "", surface = "", focusKind = PreeditFocusKind.EDITING_RAW, spanIndex = 1)
        val pinned = PreeditSegment(display = "qd", surface = "奇", focusKind = PreeditFocusKind.PINNED, spanIndex = 0)
        val english = PreeditSegment(display = "rust", surface = "rust", focusKind = PreeditFocusKind.SLOT_FOCUS, spanIndex = 2)

        assertEquals("wf", AmendUiPresenter.segmentLabel(normal))
        assertEquals("但·da|", AmendUiPresenter.segmentLabel(focused))
        assertEquals("✎ d|", AmendUiPresenter.segmentLabel(editing))
        assertEquals("✎ |", AmendUiPresenter.segmentLabel(editingEmpty))
        assertEquals("奇·qd", AmendUiPresenter.segmentLabel(pinned))
        assertEquals("rust|", AmendUiPresenter.segmentLabel(english))

        val ui = AmendUiState(phase = AmendPhase.SLOT_FOCUS, focusSurface = "但", focusRawCode = "da")
        assertEquals("写", AmendUiPresenter.tileLabel(normal, ui))
        assertEquals("奇", AmendUiPresenter.tileLabel(pinned, ui))
        assertEquals("但·da|", AmendUiPresenter.tileLabel(focused, ui))
        assertEquals("✎ d|", AmendUiPresenter.tileLabel(editing, ui.copy(editingRaw = true, focusRawCode = "d")))
        assertEquals("✎ |", AmendUiPresenter.tileLabel(editingEmpty, ui.copy(editingRaw = true, focusRawCode = "")))
        assertEquals("rust|", AmendUiPresenter.tileLabel(english, ui))
        // Fallback to raw display when surface is empty on non-focused segment.
        assertEquals("qd", AmendUiPresenter.tileLabel(PreeditSegment(display = "qd", surface = ""), ui))
    }

    @Test
    fun expandedSummaryAppendsActiveSlotFocusState() {
        assertEquals(
            "wf jg",
            AmendUiPresenter.expandedSummary("wf jg", AmendUiState(phase = AmendPhase.NORMAL, canAmend = true)),
        )
        assertEquals(
            "wf jg  [+s_]",
            AmendUiPresenter.expandedSummary("wf jg", AmendUiState(phase = AmendPhase.SLOT_FOCUS, auxKeys = "s")),
        )
        assertEquals(
            "wf jg  ✎ d|",
            AmendUiPresenter.expandedSummary("wf jg", AmendUiState(phase = AmendPhase.SLOT_FOCUS, editingRaw = true, focusRawCode = "d")),
        )
    }

    @Test
    fun withAlphaReplacesTopByteCleanly() {
        assertEquals(0x80112233.toInt(), AmendUiPresenter.withAlpha(0xFF112233.toInt(), 0x80))
        assertEquals(0x00112233, AmendUiPresenter.withAlpha(0xFF112233.toInt(), -5))
        assertEquals(0xFF112233.toInt(), AmendUiPresenter.withAlpha(0x00112233, 999))
    }

    // ── SentenceEditorLayout (constant TOTAL_DP split & one-hand alignment) ──

    @Test
    fun sentenceEditorRowHeightsPreserveConstantTotalDp() {
        assertEquals(33f to 36f, SentenceEditorLayout.rowHeightsDp(69f))
        assertEquals(26f to 28f, SentenceEditorLayout.rowHeightsDp(54f))
        assertEquals(28f to 29f, SentenceEditorLayout.rowHeightsDp(57f))
        assertEquals(20f to 22f, SentenceEditorLayout.rowHeightsDp(42f))
        for (total in listOf(42f, 46f, 54f, 57f, 60f, 68f, 69f, 84f, 98f)) {
            val (top, bottom) = SentenceEditorLayout.rowHeightsDp(total)
            assertEquals(total, top + bottom, 1e-4f)
            assertTrue("top=$top bottom=$bottom for total=$total", top > 0f && bottom >= top)
        }
    }

    @Test
    fun sentenceEditorAlignmentPrioritizesThumbSideInOneHandModes() {
        val right = SentenceEditorLayout.alignmentFor(OneHandStrip.RIGHT)
        assertTrue(right.tilesRightAligned)
        assertTrue(right.candidatesRightAligned)
        assertFalse(right.controlsOnLeft)
        assertTrue(right.normalChipOnRight)

        val left = SentenceEditorLayout.alignmentFor(OneHandStrip.LEFT)
        assertFalse(left.tilesRightAligned)
        assertFalse(left.candidatesRightAligned)
        assertTrue(left.controlsOnLeft)
        assertFalse(left.normalChipOnRight)

        val off = SentenceEditorLayout.alignmentFor(OneHandStrip.OFF)
        assertFalse(off.tilesRightAligned)
        assertFalse(off.candidatesRightAligned)
        assertFalse(off.controlsOnLeft)
        assertTrue(off.normalChipOnRight)
    }

    @Test
    fun compactTileBarPlanUsesSingleLine42dpWithMirroredAlignment() {
        val right = SentenceEditorLayout.compactTileBarPlan(OneHandStrip.RIGHT)
        assertEquals(42f, right.totalHeightDp, 1e-4f)
        assertTrue(right.tilesRightAligned)
        assertTrue(right.controlsOnRight)
        assertTrue(right.expandOnLeft)

        val left = SentenceEditorLayout.compactTileBarPlan(OneHandStrip.LEFT)
        assertEquals(42f, left.totalHeightDp, 1e-4f)
        assertFalse(left.tilesRightAligned)
        assertFalse(left.controlsOnRight)
        assertFalse(left.expandOnLeft)

        val off = SentenceEditorLayout.compactTileBarPlan(OneHandStrip.OFF)
        assertEquals(42f, off.totalHeightDp, 1e-4f)
        assertFalse(off.tilesRightAligned)
        assertTrue(off.controlsOnRight)
        assertFalse(off.expandOnLeft)
    }

    // ── SentenceEditorController (dockedEditorStrip lifecycle) ──

    @Test
    fun dockedEditorStaysOpenAfterCandidatePinAndDismissesOnTypingBackspaceCommitOrCancel() {
        val ctrl = SentenceEditorController()

        // 1. Normal typing -> editor closed
        assertFalse(ctrl.onCandidateFrame(true, AmendUiState(phase = AmendPhase.NORMAL, canAmend = true)))
        assertFalse(ctrl.dockedEditorStrip)

        // 2. Enter SlotFocus -> editor open
        assertTrue(ctrl.onCandidateFrame(true, AmendUiState(phase = AmendPhase.SLOT_FOCUS, focusSpanIndex = 1, canAmend = true)))
        assertFalse(ctrl.dockedEditorStrip)

        // 3. Tap replacement char in SlotFocus -> core pins and returns Normal -> docked strip stays open!
        ctrl.onCandidateTapped(currentlyAmending = true)
        assertTrue(
            ctrl.onCandidateFrame(
                hasPreedit = true,
                amendUi = AmendUiState(
                    phase = AmendPhase.NORMAL,
                    pinnedCount = 1,
                    canAmend = true,
                    resumeNextSurface = "无",
                ),
            ),
        )
        assertTrue(ctrl.dockedEditorStrip)

        // 4. Tap next tile in docked strip -> re-enters SlotFocus seamlessly
        assertTrue(
            ctrl.onCandidateFrame(
                hasPreedit = true,
                amendUi = AmendUiState(phase = AmendPhase.SLOT_FOCUS, focusSpanIndex = 2, pinnedCount = 1, canAmend = true),
            ),
        )

        // 5. Re-pin last span (pinnedCount unchanged, resumeNextSurface == null) -> still stays docked!
        ctrl.onCandidateTapped(currentlyAmending = true)
        assertTrue(
            ctrl.onCandidateFrame(
                hasPreedit = true,
                amendUi = AmendUiState(phase = AmendPhase.NORMAL, pinnedCount = 1, canAmend = true, resumeNextSurface = null),
            ),
        )
        assertTrue(ctrl.dockedEditorStrip)

        // 6. Type a new letter in Normal -> auto-dismisses docked strip immediately
        ctrl.onNormalInputOrBackspace(currentlyAmending = false)
        assertFalse(ctrl.dockedEditorStrip)
        assertFalse(ctrl.onCandidateFrame(true, AmendUiState(phase = AmendPhase.NORMAL, pinnedCount = 1, canAmend = true)))

        // 7. Auto-pin via 2nd aux key (without tap) also docks editor, then Backspace dismisses it
        assertTrue(ctrl.onCandidateFrame(true, AmendUiState(phase = AmendPhase.SLOT_FOCUS, focusSpanIndex = 0, pinnedCount = 1, canAmend = true)))
        assertTrue(
            ctrl.onCandidateFrame(
                hasPreedit = true,
                amendUi = AmendUiState(phase = AmendPhase.NORMAL, pinnedCount = 2, canAmend = true, resumeNextSurface = "蛋"),
            ),
        )
        assertTrue(ctrl.dockedEditorStrip)
        ctrl.onNormalInputOrBackspace(currentlyAmending = false)
        assertFalse(ctrl.dockedEditorStrip)

        // 8. Cancel (`×` / `Escape`) in SlotFocus does NOT dock editor
        assertTrue(ctrl.onCandidateFrame(true, AmendUiState(phase = AmendPhase.SLOT_FOCUS, focusSpanIndex = 0, pinnedCount = 2, canAmend = true)))
        ctrl.onAmendCancelAction()
        assertFalse(ctrl.onCandidateFrame(true, AmendUiState(phase = AmendPhase.NORMAL, pinnedCount = 2, canAmend = true)))
        assertFalse(ctrl.dockedEditorStrip)

        // 9. Right-past-end exit (not a pin) does NOT dock editor
        assertTrue(ctrl.onCandidateFrame(true, AmendUiState(phase = AmendPhase.SLOT_FOCUS, focusSpanIndex = 2, pinnedCount = 2, canAmend = true)))
        assertFalse(ctrl.onCandidateFrame(true, AmendUiState(phase = AmendPhase.NORMAL, pinnedCount = 2, canAmend = true)))
        assertFalse(ctrl.dockedEditorStrip)

        // 10. Commit / empty preedit resets docked strip cleanly
        assertTrue(ctrl.onCandidateFrame(true, AmendUiState(phase = AmendPhase.SLOT_FOCUS, focusSpanIndex = 0, pinnedCount = 2, canAmend = true)))
        ctrl.onAmendConfirmAction(currentlyAmending = true)
        assertTrue(ctrl.onCandidateFrame(true, AmendUiState(phase = AmendPhase.NORMAL, pinnedCount = 3, canAmend = true)))
        assertTrue(ctrl.dockedEditorStrip)
        assertFalse(ctrl.onCandidateFrame(false, AmendUiState.NONE))
        assertFalse(ctrl.dockedEditorStrip)
    }

    @Test
    fun pendingBackspaceUndoOfFourCodeAutoPinStaysInSentenceEditorWithoutFlicker() {
        val ctrl = SentenceEditorController()

        // 1. Enter SlotFocus with 1 aux key, then 4-code auto-pin returns Normal and docks editor.
        assertTrue(
            ctrl.onCandidateFrame(
                hasPreedit = true,
                amendUi = AmendUiState(phase = AmendPhase.SLOT_FOCUS, focusSpanIndex = 0, auxKeys = "s", pinnedCount = 0, canAmend = true),
            ),
        )
        assertTrue(
            ctrl.onCandidateFrame(
                hasPreedit = true,
                amendUi = AmendUiState(phase = AmendPhase.NORMAL, pinnedCount = 1, canAmend = true, resumeNextSurface = "微"),
            ),
        )
        assertTrue(ctrl.dockedEditorStrip)

        // 2. Backspace in Normal quietly clears `dockedEditorStrip` pending core response (no eager view flip);
        //    core immediately reverts the 4-code auto-pin back into `SlotFocus` -> stays `true` (SENTENCE_EDITOR) in 1 frame!
        ctrl.onNormalInputOrBackspace(currentlyAmending = false)
        assertFalse(ctrl.dockedEditorStrip)
        assertTrue(
            ctrl.onCandidateFrame(
                hasPreedit = true,
                amendUi = AmendUiState(phase = AmendPhase.SLOT_FOCUS, focusSpanIndex = 0, auxKeys = "s", pinnedCount = 0, canAmend = true),
            ),
        )
        assertFalse(ctrl.dockedEditorStrip)

        // 3. Re-completing 4-code auto-pin docks again cleanly (`prevPinnedCount` reset to 0 on undo frame).
        assertTrue(
            ctrl.onCandidateFrame(
                hasPreedit = true,
                amendUi = AmendUiState(phase = AmendPhase.NORMAL, pinnedCount = 1, canAmend = true, resumeNextSurface = "微"),
            ),
        )
        assertTrue(ctrl.dockedEditorStrip)

        // 4. Normal Backspace (not an auto-pin undo) returns Normal -> single-frame exit to CANDIDATES.
        ctrl.onNormalInputOrBackspace(currentlyAmending = false)
        assertFalse(
            ctrl.onCandidateFrame(
                hasPreedit = true,
                amendUi = AmendUiState(phase = AmendPhase.NORMAL, pinnedCount = 1, canAmend = true),
            ),
        )
        assertFalse(ctrl.dockedEditorStrip)
    }

    @Test
    fun resetOnFinishInputOrPasswordFieldClearsDockedEditorSynchronously() {
        val ctrl = SentenceEditorController()
        assertTrue(ctrl.onCandidateFrame(true, AmendUiState(phase = AmendPhase.SLOT_FOCUS, focusSpanIndex = 0, canAmend = true)))
        ctrl.onCandidateTapped(currentlyAmending = true)
        assertTrue(ctrl.onCandidateFrame(true, AmendUiState(phase = AmendPhase.NORMAL, pinnedCount = 1, canAmend = true)))
        assertTrue(ctrl.dockedEditorStrip)

        // Simulate `onFinishInput()` / password field `directInput` synchronous reset.
        ctrl.reset()
        assertFalse(ctrl.dockedEditorStrip)
        assertFalse(ctrl.onCandidateFrame(true, AmendUiState(phase = AmendPhase.NORMAL, pinnedCount = 0, canAmend = true)))
    }
}
