package com.windinput.ime.keyboard

import android.view.KeyEvent
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class HardwareKeysTest {

    @Test
    fun lowercaseLetterIsPlainText() {
        assertEquals(
            HardwareKeys.Mapped(KeyAction.Text('a'), false),
            HardwareKeys.map(KeyEvent.KEYCODE_A, 'a'.code, 0),
        )
    }

    @Test
    fun shiftedLetterBecomesLowercaseWithShift() {
        assertEquals(
            HardwareKeys.Mapped(KeyAction.Text('a'), true),
            HardwareKeys.map(KeyEvent.KEYCODE_A, 'A'.code, KeyEvent.META_SHIFT_ON),
        )
    }

    @Test
    fun shiftedSymbolKeepsTheResolvedChar() {
        assertEquals(
            HardwareKeys.Mapped(KeyAction.Text('!'), false),
            HardwareKeys.map(KeyEvent.KEYCODE_1, '!'.code, KeyEvent.META_SHIFT_ON),
        )
    }

    @Test
    fun editingKeysMapToTheirActions() {
        assertEquals(KeyAction.Space, HardwareKeys.map(KeyEvent.KEYCODE_SPACE, ' '.code, 0)?.action)
        assertEquals(KeyAction.Enter, HardwareKeys.map(KeyEvent.KEYCODE_ENTER, 0, 0)?.action)
        assertEquals(KeyAction.Enter, HardwareKeys.map(KeyEvent.KEYCODE_NUMPAD_ENTER, 0, 0)?.action)
        assertEquals(KeyAction.Backspace, HardwareKeys.map(KeyEvent.KEYCODE_DEL, 0, 0)?.action)
    }

    @Test
    fun smartAmendNavigationKeysMapIncludingShiftChunkNavigation() {
        assertEquals(
            HardwareKeys.Mapped(KeyAction.Tab, false),
            HardwareKeys.map(KeyEvent.KEYCODE_TAB, '\t'.code, 0),
        )
        assertEquals(
            HardwareKeys.Mapped(KeyAction.ShiftTab, false),
            HardwareKeys.map(KeyEvent.KEYCODE_TAB, '\t'.code, KeyEvent.META_SHIFT_ON),
        )
        assertEquals(
            HardwareKeys.Mapped(KeyAction.Left, false),
            HardwareKeys.map(KeyEvent.KEYCODE_DPAD_LEFT, 0, 0),
        )
        assertEquals(
            HardwareKeys.Mapped(KeyAction.ShiftLeft, false),
            HardwareKeys.map(KeyEvent.KEYCODE_DPAD_LEFT, 0, KeyEvent.META_SHIFT_ON),
        )
        assertEquals(
            HardwareKeys.Mapped(KeyAction.Right, false),
            HardwareKeys.map(KeyEvent.KEYCODE_DPAD_RIGHT, 0, 0),
        )
        assertEquals(
            HardwareKeys.Mapped(KeyAction.ShiftRight, false),
            HardwareKeys.map(KeyEvent.KEYCODE_DPAD_RIGHT, 0, KeyEvent.META_SHIFT_ON),
        )
        assertEquals(
            HardwareKeys.Mapped(KeyAction.Escape, false),
            HardwareKeys.map(KeyEvent.KEYCODE_ESCAPE, 0, 0),
        )
        // Composing-only guard: strictly pass through when idle (!composing).
        assertTrue(HardwareKeys.isComposingOnlyAction(KeyAction.Tab))
        assertTrue(HardwareKeys.isComposingOnlyAction(KeyAction.ShiftTab))
        assertTrue(HardwareKeys.isComposingOnlyAction(KeyAction.Left))
        assertTrue(HardwareKeys.isComposingOnlyAction(KeyAction.Right))
        assertTrue(HardwareKeys.isComposingOnlyAction(KeyAction.ShiftLeft))
        assertTrue(HardwareKeys.isComposingOnlyAction(KeyAction.ShiftRight))
        assertTrue(HardwareKeys.isComposingOnlyAction(KeyAction.Escape))
        assertFalse(HardwareKeys.isComposingOnlyAction(KeyAction.Space))
        assertFalse(HardwareKeys.isComposingOnlyAction(KeyAction.Text('a')))
    }

    @Test
    fun ctrlAltMetaShortcutsAreLeftToTheApp() {
        assertNull(HardwareKeys.map(KeyEvent.KEYCODE_C, 'c'.code, KeyEvent.META_CTRL_ON))
        assertNull(HardwareKeys.map(KeyEvent.KEYCODE_TAB, '\t'.code, KeyEvent.META_ALT_ON))
        assertNull(HardwareKeys.map(KeyEvent.KEYCODE_TAB, '\t'.code, KeyEvent.META_CTRL_ON or KeyEvent.META_SHIFT_ON))
        assertNull(HardwareKeys.map(KeyEvent.KEYCODE_DPAD_LEFT, 0, KeyEvent.META_CTRL_ON))
        assertNull(HardwareKeys.map(KeyEvent.KEYCODE_DPAD_RIGHT, 0, KeyEvent.META_ALT_ON))
        assertNull(HardwareKeys.map(KeyEvent.KEYCODE_ESCAPE, 0, KeyEvent.META_META_ON))
        assertNull(HardwareKeys.map(KeyEvent.KEYCODE_SPACE, ' '.code, KeyEvent.META_META_ON))
    }

    @Test
    fun nonCharacterAndNonAsciiKeysAreIgnored() {
        assertNull(HardwareKeys.map(KeyEvent.KEYCODE_DPAD_UP, 0, 0))
        assertNull(HardwareKeys.map(KeyEvent.KEYCODE_DPAD_DOWN, 0, 0))
        assertNull(HardwareKeys.map(KeyEvent.KEYCODE_A, 'é'.code, 0))
    }
}
