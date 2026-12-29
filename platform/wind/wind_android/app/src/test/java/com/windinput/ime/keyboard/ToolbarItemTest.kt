package com.windinput.ime.keyboard

import org.junit.Assert.assertEquals
import org.junit.Test

class ToolbarItemTest {

    @Test
    fun defaultPinsAreKeyboardOneHandIncognitoAndSettings() {
        assertEquals(
            listOf(ToolbarItem.KEYBOARD, ToolbarItem.ONE_HAND, ToolbarItem.INCOGNITO, ToolbarItem.SETTINGS),
            ToolbarItem.parse(ToolbarItem.DEFAULT_PINS),
        )
    }

    @Test
    fun parseSkipsUnknownAndDuplicateIds() {
        assertEquals(
            listOf(ToolbarItem.ONE_HAND, ToolbarItem.SETTINGS),
            ToolbarItem.parse("one_hand, nope,settings,one_hand"),
        )
    }

    @Test
    fun parseCapsAtMaxPins() {
        val all = ToolbarItem.format(ToolbarItem.entries)
        assertEquals(ToolbarItem.MAX_PINS, ToolbarItem.parse(all).size)
    }

    @Test
    fun emptyConfigMeansNoPins() {
        assertEquals(emptyList<ToolbarItem>(), ToolbarItem.parse(""))
    }
}
