package com.windinput.ime.swipe

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class GlidePostProcessorTest {

    @Test
    fun extractContextWordsHandlesApostrophesPunctuationAndNewlines() {
        assertEquals(
            listOf("Don't", "stop", "I'm", "here"),
            GlidePostProcessor.extractContextWords("Earlier line\nDon't stop 42 I'm here"),
        )
        assertEquals(
            listOf("Don't", "hello", "world", "I'm"),
            GlidePostProcessor.extractContextWords("Don\u2019t \u2018hello\u2019 'world' I\u2019m"),
        )
        assertEquals(
            listOf("w3", "w4", "w5"),
            GlidePostProcessor.extractContextWords("w1 w2 w3 w4 w5", maxWords = 3),
        )
        assertEquals(emptyList<String>(), GlidePostProcessor.extractContextWords(""))
        assertEquals(emptyList<String>(), GlidePostProcessor.extractContextWords("12345 ... ---"))
    }

    @Test
    fun extractContextWordsTruncatesAtCjkChinesePunctAndSentenceBreaks() {
        assertEquals(emptyList<String>(), GlidePostProcessor.extractContextWords("我用 Rust 写完后今天改"))
        assertEquals(listOf("Rust"), GlidePostProcessor.extractContextWords("我用 Rust"))
        assertEquals(emptyList<String>(), GlidePostProcessor.extractContextWords("I saw a dog. "))
        assertEquals(emptyList<String>(), GlidePostProcessor.extractContextWords("Wait!"))
        assertEquals(emptyList<String>(), GlidePostProcessor.extractContextWords("Really? "))
        assertEquals(emptyList<String>(), GlidePostProcessor.extractContextWords("hello world！"))
        assertEquals(listOf("hello", "world"), GlidePostProcessor.extractContextWords("中文，hello world"))
        assertEquals(listOf("I", "saw", "a", "dog", "and"), GlidePostProcessor.extractContextWords("I saw a dog, and "))
        assertEquals(listOf("first", "second"), GlidePostProcessor.extractContextWords("first; second "))
        assertEquals(listOf("Yes", "I"), GlidePostProcessor.extractContextWords("Did you? Yes I "))
    }

    @Test
    fun needsLeadingSpaceRespectsAutoSpaceAndPunctuation() {
        assertFalse(GlidePostProcessor.needsLeadingSpace("", autoSpaceEnabled = true))
        assertFalse(GlidePostProcessor.needsLeadingSpace("hello ", autoSpaceEnabled = true))
        assertFalse(GlidePostProcessor.needsLeadingSpace("hello\n", autoSpaceEnabled = true))
        assertFalse(GlidePostProcessor.needsLeadingSpace("(", autoSpaceEnabled = true))
        assertFalse(GlidePostProcessor.needsLeadingSpace("\"", autoSpaceEnabled = true))
        assertFalse(GlidePostProcessor.needsLeadingSpace("say \"", autoSpaceEnabled = true))
        assertFalse(GlidePostProcessor.needsLeadingSpace("don'", autoSpaceEnabled = true))
        assertFalse(GlidePostProcessor.needsLeadingSpace("path/", autoSpaceEnabled = true))
        assertFalse(GlidePostProcessor.needsLeadingSpace("well-", autoSpaceEnabled = true))
        assertFalse(GlidePostProcessor.needsLeadingSpace("@", autoSpaceEnabled = true))
        assertFalse(GlidePostProcessor.needsLeadingSpace("3.", autoSpaceEnabled = true))
        assertFalse(GlidePostProcessor.needsLeadingSpace("10:", autoSpaceEnabled = true))
        assertFalse(GlidePostProcessor.needsLeadingSpace("hello", autoSpaceEnabled = false))
        assertFalse(GlidePostProcessor.needsLeadingSpace("中文。", autoSpaceEnabled = true, panguSpacingEnabled = true))

        assertTrue(GlidePostProcessor.needsLeadingSpace("hello", autoSpaceEnabled = true))
        assertTrue(GlidePostProcessor.needsLeadingSpace("hello.", autoSpaceEnabled = true))
        assertTrue(GlidePostProcessor.needsLeadingSpace("hello,", autoSpaceEnabled = true))
        assertTrue(GlidePostProcessor.needsLeadingSpace("hello!", autoSpaceEnabled = true))
        assertTrue(GlidePostProcessor.needsLeadingSpace("hello?", autoSpaceEnabled = true))
        assertTrue(GlidePostProcessor.needsLeadingSpace("done)", autoSpaceEnabled = true))
        assertTrue(GlidePostProcessor.needsLeadingSpace("\"hello\"", autoSpaceEnabled = true))
        assertTrue(GlidePostProcessor.needsLeadingSpace("123", autoSpaceEnabled = true))

        // Separate CJK panguSpacingEnabled vs ASCII autoSpaceEnabled tracks
        assertTrue(GlidePostProcessor.needsLeadingSpace("中文", autoSpaceEnabled = false, panguSpacingEnabled = true))
        assertFalse(GlidePostProcessor.needsLeadingSpace("中文", autoSpaceEnabled = true, panguSpacingEnabled = false))
        assertTrue(GlidePostProcessor.needsLeadingSpace("hello", autoSpaceEnabled = true, panguSpacingEnabled = false))
        assertFalse(GlidePostProcessor.needsLeadingSpace("hello", autoSpaceEnabled = false, panguSpacingEnabled = true))
        // Default panguSpacingEnabled falls back to autoSpaceEnabled
        assertTrue(GlidePostProcessor.needsLeadingSpace("中文", autoSpaceEnabled = true))
        assertFalse(GlidePostProcessor.needsLeadingSpace("中文", autoSpaceEnabled = false))
    }

    @Test
    fun applyCapitalizationPreservesDictionarySurfacesAndCamelCaseBrands() {
        assertEquals("don't", GlidePostProcessor.applyCapitalization("don't", GlideShiftMode.NONE))
        assertEquals("I", GlidePostProcessor.applyCapitalization("I", GlideShiftMode.NONE))
        assertEquals("JavaScript", GlidePostProcessor.applyCapitalization("JavaScript", GlideShiftMode.NONE))

        assertEquals("Hello", GlidePostProcessor.applyCapitalization("hello", GlideShiftMode.ONCE))
        assertEquals("Don't", GlidePostProcessor.applyCapitalization("don't", GlideShiftMode.ONCE))
        assertEquals("I", GlidePostProcessor.applyCapitalization("I", GlideShiftMode.ONCE))
        assertEquals("JavaScript", GlidePostProcessor.applyCapitalization("JavaScript", GlideShiftMode.ONCE))
        assertEquals("iPhone", GlidePostProcessor.applyCapitalization("iPhone", GlideShiftMode.ONCE))
        assertEquals("iPad", GlidePostProcessor.applyCapitalization("iPad", GlideShiftMode.ONCE))
        assertEquals("macOS", GlidePostProcessor.applyCapitalization("macOS", GlideShiftMode.ONCE))
        assertEquals("iOS", GlidePostProcessor.applyCapitalization("iOS", GlideShiftMode.ONCE))
        assertEquals("eBay", GlidePostProcessor.applyCapitalization("eBay", GlideShiftMode.ONCE))
        assertEquals("gRPC", GlidePostProcessor.applyCapitalization("gRPC", GlideShiftMode.ONCE))
        assertEquals("xCode", GlidePostProcessor.applyCapitalization("xCode", GlideShiftMode.ONCE))

        assertEquals("DON'T", GlidePostProcessor.applyCapitalization("don't", GlideShiftMode.LOCKED))
        assertEquals("JAVASCRIPT", GlidePostProcessor.applyCapitalization("JavaScript", GlideShiftMode.LOCKED))
    }

    @Test
    fun effectiveShiftModePromotesSentenceAndWordCapsOnLeadingSpace() {
        assertEquals(
            GlideShiftMode.ONCE,
            GlidePostProcessor.effectiveShiftMode(
                requested = GlideShiftMode.NONE,
                textBeforeCursor = "Hello.",
                leadingSpace = true,
                capSentences = true,
                capWords = false,
            ),
        )
        assertEquals(
            GlideShiftMode.ONCE,
            GlidePostProcessor.effectiveShiftMode(
                requested = GlideShiftMode.NONE,
                textBeforeCursor = "Hello. ",
                leadingSpace = true,
                capSentences = true,
                capWords = false,
            ),
        )
        assertEquals(
            GlideShiftMode.ONCE,
            GlidePostProcessor.effectiveShiftMode(
                requested = GlideShiftMode.NONE,
                textBeforeCursor = "Wait!\"",
                leadingSpace = true,
                capSentences = true,
                capWords = false,
            ),
        )
        assertEquals(
            GlideShiftMode.ONCE,
            GlidePostProcessor.effectiveShiftMode(
                requested = GlideShiftMode.NONE,
                textBeforeCursor = "Wait!\" ",
                leadingSpace = true,
                capSentences = true,
                capWords = false,
            ),
        )
        assertEquals(
            GlideShiftMode.NONE,
            GlidePostProcessor.effectiveShiftMode(
                requested = GlideShiftMode.NONE,
                textBeforeCursor = "hello",
                leadingSpace = true,
                capSentences = true,
                capWords = false,
            ),
        )
        assertEquals(
            GlideShiftMode.NONE,
            GlidePostProcessor.effectiveShiftMode(
                requested = GlideShiftMode.NONE,
                textBeforeCursor = "Hello.",
                leadingSpace = true,
                capSentences = false,
                capWords = false,
            ),
        )
        assertEquals(
            GlideShiftMode.ONCE,
            GlidePostProcessor.effectiveShiftMode(
                requested = GlideShiftMode.NONE,
                textBeforeCursor = "hello",
                leadingSpace = true,
                capSentences = false,
                capWords = true,
            ),
        )
        assertEquals(
            GlideShiftMode.LOCKED,
            GlidePostProcessor.effectiveShiftMode(
                requested = GlideShiftMode.LOCKED,
                textBeforeCursor = "hello",
                leadingSpace = true,
                capSentences = false,
                capWords = false,
            ),
        )
    }

    @Test
    fun buildCommitStateSplitsTop1AndThreeAlternativesAndDeduplicates() {
        val state = GlidePostProcessor.buildCommitState(
            rawCandidates = listOf("hello", "Hello", "helps", "hills", "jello", "extra"),
            shiftMode = GlideShiftMode.ONCE,
            leadingSpace = true,
        )
        assertNotNull(state)
        assertEquals("Hello", state!!.committedWord)
        assertEquals(listOf("Helps", "Hills", "Jello"), state.alternatives)
        assertEquals(1, state.leadingSpaceCount)
        assertEquals(" Hello", state.committedTextWithSpace)
        assertEquals(6, state.totalUndoCodePoints)

        val single = GlidePostProcessor.buildCommitState(
            rawCandidates = listOf("world"),
            shiftMode = GlideShiftMode.NONE,
            leadingSpace = false,
        )
        assertNotNull(single)
        assertEquals("world", single!!.committedWord)
        assertEquals(emptyList<String>(), single.alternatives)
        assertEquals(0, single.leadingSpaceCount)
        assertEquals(5, single.totalUndoCodePoints)

        assertNull(GlidePostProcessor.buildCommitState(listOf("", "   "), GlideShiftMode.NONE, false))
        assertNull(GlidePostProcessor.buildCommitState(emptyList(), GlideShiftMode.NONE, false))
    }

    @Test
    fun buildCommitStatePreservesCaseDistinctAlternatives() {
        val state = GlidePostProcessor.buildCommitState(
            rawCandidates = listOf("March", "march", "US", "us"),
            shiftMode = GlideShiftMode.NONE,
            leadingSpace = false,
        )
        assertNotNull(state)
        assertEquals("March", state!!.committedWord)
        assertEquals(listOf("march", "US", "us"), state.alternatives)
    }

    @Test
    fun buildCommitStatePromotesSecondCandidateWhenTopMatchesRejectedWord() {
        val promoted = GlidePostProcessor.buildCommitState(
            rawCandidates = listOf("hello", "helps", "hills", "jello"),
            shiftMode = GlideShiftMode.ONCE,
            leadingSpace = true,
            rejectedTopWord = "hello",
        )
        assertNotNull(promoted)
        assertEquals("Helps", promoted!!.committedWord)
        assertEquals(listOf("Hello", "Hills", "Jello"), promoted.alternatives)
        assertEquals(1, promoted.leadingSpaceCount)

        // Single candidate still stays committed even if it matches rejectedTopWord
        val single = GlidePostProcessor.buildCommitState(
            rawCandidates = listOf("hello"),
            shiftMode = GlideShiftMode.NONE,
            leadingSpace = false,
            rejectedTopWord = "hello",
        )
        assertEquals("hello", single!!.committedWord)
        assertEquals(emptyList<String>(), single.alternatives)
    }

    @Test
    fun pickAlternativeSwapsInPlaceAndPreservesLeadingSpaceForUndo() {
        val initial = GlidePostProcessor.buildCommitState(
            rawCandidates = listOf("world", "would", "word", "work"),
            shiftMode = GlideShiftMode.NONE,
            leadingSpace = true,
        )!!
        assertEquals(" world", initial.committedTextWithSpace)
        assertEquals(6, initial.totalUndoCodePoints)

        // Tap alternative #2 ("word", index 1) -> replaces "world" (5 cp), swaps "world" into slot 1.
        val swap1 = initial.pickAlternative(1)
        assertNotNull(swap1)
        val (picked1, deleteCp1, state1) = swap1!!
        assertEquals("word", picked1)
        assertEquals(5, deleteCp1)
        assertEquals("word", state1.committedWord)
        assertEquals(listOf("would", "world", "work"), state1.alternatives)
        assertEquals(1, state1.leadingSpaceCount)
        assertEquals(" word", state1.committedTextWithSpace)
        assertEquals(5, state1.totalUndoCodePoints)

        // Tap slot 1 again -> swaps back to "world".
        val swap2 = state1.pickAlternative(1)!!
        assertEquals("world", swap2.first)
        assertEquals(4, swap2.second)
        assertEquals(listOf("would", "word", "work"), swap2.third.alternatives)

        assertNull(initial.pickAlternative(-1))
        assertNull(initial.pickAlternative(3))
    }
}
