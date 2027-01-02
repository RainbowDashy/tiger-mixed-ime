package com.windinput.ime.swipe

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class EnglishSpaceStateMachineTest {

    /** Helper simulating an editor buffer applying [TextMutation]s step by step. */
    private class EditorSim(private val sm: EnglishSpaceStateMachine) {
        val buf = StringBuilder()
        var lastAutoCapsRefresh = false
        var lastSwallowed = false

        val text: String get() = buf.toString()

        private fun apply(mut: TextMutation) {
            lastAutoCapsRefresh = mut.needsAutoCapsRefresh
            lastSwallowed = mut.swallowKey
            if (mut.deleteBefore > 0) {
                val del = mut.deleteBefore.coerceAtMost(buf.length)
                buf.delete(buf.length - del, buf.length)
            }
            if (mut.commitText.isNotEmpty()) {
                buf.append(mut.commitText)
            }
        }

        fun glide(word: String, autoSpace: Boolean = true, hadTrailingSpace: Boolean = false) {
            apply(sm.onBeforeGlideCommit(text))
            val lead = if (GlidePostProcessor.needsLeadingSpace(text, autoSpace)) " " else ""
            buf.append(lead)
            buf.append(word)
            if (hadTrailingSpace) buf.append(' ')
            sm.onGlideCommitted(hadTrailingSpace = hadTrailingSpace)
        }

        fun tap(ch: Char, autoSpace: Boolean = true, nowMs: Long = 100L) {
            apply(sm.onEnglishTapChar(ch, text, autoSpaceEnabled = autoSpace, nowMs = nowMs))
        }

        fun space(autoSpace: Boolean = true, doubleSpacePeriod: Boolean = true, nowMs: Long = 100L) {
            apply(sm.onEnglishSpace(text, autoSpace, doubleSpacePeriod, nowMs))
        }

        fun enter() {
            apply(sm.onEnglishEnter(text))
        }

        fun backspace(consumedByGlideUndo: Boolean = false) {
            val mut = sm.onEnglishBackspace(consumedByGlideUndo, textBeforeCursor = text)
            if (mut.swallowKey) {
                apply(mut)
            } else if (buf.isNotEmpty()) {
                buf.deleteCharAt(buf.length - 1)
            }
        }
    }

    @Test
    fun glideTapGlideInsertsSeamlessSpaces() {
        val sm = EnglishSpaceStateMachine()
        val ed = EditorSim(sm)

        ed.glide("this")
        assertEquals(SpaceState.PHANTOM, sm.spaceState)
        assertTrue(sm.hasPendingAutoSpaceForCaps())

        ed.glide("is")
        assertEquals("this is", ed.text)
        assertEquals(SpaceState.PHANTOM, sm.spaceState)

        ed.tap('a')
        assertEquals("this is a", ed.text)
        assertEquals(SpaceState.NONE, sm.spaceState)
        assertFalse(sm.hasPendingAutoSpaceForCaps())

        ed.glide("test")
        assertEquals("this is a test", ed.text)
        assertEquals(SpaceState.PHANTOM, sm.spaceState)
    }

    @Test
    fun glideThenTapIThenGlideCapitalizesIAndSpacesBothSides() {
        val sm = EnglishSpaceStateMachine()
        val ed = EditorSim(sm)

        ed.glide("this")
        ed.tap('i')
        assertEquals("this i", ed.text)

        ed.glide("am")
        assertEquals("this I am", ed.text)
    }

    @Test
    fun standaloneICapitalizesOnSpaceApostropheEnterAndPunctuationButNotMultiLetterWord() {
        val sm = EnglishSpaceStateMachine()
        val ed = EditorSim(sm)

        // i + Space -> "I "
        ed.tap('i')
        ed.space(nowMs = 100L)
        assertEquals("I ", ed.text)

        // i'm -> "I'm"
        ed.tap('i')
        ed.tap('\'')
        ed.tap('m')
        assertEquals("I I'm", ed.text)

        // i + Enter -> "I\n"
        ed.space(nowMs = 1000L)
        ed.tap('i')
        ed.enter()
        assertEquals("I I'm I\n", ed.text)

        // i + ',' -> "I, " (autoSpace enabled)
        ed.tap('i')
        ed.tap(',')
        assertEquals("I I'm I\nI, ", ed.text)
        assertEquals(SpaceState.ANTIPHANTOM, sm.spaceState)

        // in -> "in" (must NOT capitalize)
        ed.tap('i')
        ed.tap('n')
        ed.space(nowMs = 2000L)
        assertEquals("I I'm I\nI, in ", ed.text)
    }

    @Test
    fun glideThenPeriodThenTapSignalsAutoCapsAndAutoSpace() {
        val sm = EnglishSpaceStateMachine()
        val ed = EditorSim(sm)

        ed.glide("hello")
        assertEquals(SpaceState.PHANTOM, sm.spaceState)

        ed.tap('.')
        assertEquals("hello. ", ed.text)
        assertEquals(SpaceState.ANTIPHANTOM, sm.spaceState)
        assertTrue(ed.lastAutoCapsRefresh)
        assertTrue(sm.hasPendingAutoSpaceForCaps())

        // Simulated auto-caps uppercase on the next sentence starter
        val nextChar = if (ed.lastAutoCapsRefresh) 'a'.uppercaseChar() else 'a'
        ed.tap(nextChar)
        assertEquals("hello. A", ed.text)
        assertEquals(SpaceState.NONE, sm.spaceState)
    }

    @Test
    fun antiphantomSwallowsFirstSpaceAndStillArmsDoubleSpacePeriod() {
        val sm = EnglishSpaceStateMachine()
        val ed = EditorSim(sm)

        ed.glide("hello")
        ed.tap(')')
        assertEquals("hello) ", ed.text)
        assertEquals(SpaceState.ANTIPHANTOM, sm.spaceState)

        // First space is swallowed while arming double-space-to-period
        ed.space(nowMs = 1000L)
        assertTrue(ed.lastSwallowed)
        assertEquals("hello) ", ed.text)
        assertEquals(SpaceState.NONE, sm.spaceState)

        // Second space within 500ms converts trailing space into ". "
        ed.space(nowMs = 1250L)
        assertEquals("hello). ", ed.text)
        assertEquals(SpaceState.DOUBLE_SPACE, sm.spaceState)
        assertTrue(ed.lastAutoCapsRefresh)

        // Immediate backspace reverts ". " back to "  "
        ed.backspace()
        assertEquals("hello)  ", ed.text)
        assertEquals(SpaceState.NONE, sm.spaceState)
    }

    @Test
    fun antiphantomStripsAutoSpaceOnConsecutivePunctUrlSlashAndEnter() {
        val sm = EnglishSpaceStateMachine()
        val ed = EditorSim(sm)

        // Ellipsis: ". " + "." -> ".." (no space inserted) -> "." -> "..."
        ed.glide("wait")
        ed.tap('.')
        assertEquals("wait. ", ed.text)
        ed.tap('.')
        assertEquals("wait..", ed.text)
        assertEquals(SpaceState.NONE, sm.spaceState)
        ed.tap('.')
        assertEquals("wait...", ed.text)
        assertEquals(SpaceState.NONE, sm.spaceState)

        // Space + Enter strips ANTIPHANTOM trailing space
        ed.enter()
        ed.glide("https")
        ed.tap(':')
        assertEquals("wait...\nhttps: ", ed.text)
        assertEquals(SpaceState.ANTIPHANTOM, sm.spaceState)
        ed.tap('/')
        assertEquals("wait...\nhttps:/", ed.text)
        assertEquals(SpaceState.NONE, sm.spaceState)
        ed.tap('/')
        assertEquals("wait...\nhttps://", ed.text)

        // ANTIPHANTOM + Enter strips trailing space before newline
        ed.enter()
        ed.glide("done")
        ed.tap('!')
        assertEquals("wait...\nhttps://\ndone! ", ed.text)
        ed.enter()
        assertEquals("wait...\nhttps://\ndone!\n", ed.text)
        assertEquals(SpaceState.NONE, sm.spaceState)

        // ANTIPHANTOM + "word " + '.' -> "word. "
        ed.glide("word", hadTrailingSpace = true)
        assertEquals(SpaceState.ANTIPHANTOM, sm.spaceState)
        ed.tap('.')
        assertEquals("wait...\nhttps://\ndone!\nword. ", ed.text)
        assertEquals(SpaceState.ANTIPHANTOM, sm.spaceState)

        // ANTIPHANTOM + Backspace removes trailing auto-space cleanly
        ed.backspace()
        assertEquals("wait...\nhttps://\ndone!\nword.", ed.text)
        assertEquals(SpaceState.NONE, sm.spaceState)
    }

    @Test
    fun numbersHyphensAndApostrophesDoNotInsertUnwantedSpaces() {
        val sm = EnglishSpaceStateMachine()
        val ed = EditorSim(sm)

        // Decimal 3.14
        "3.14".forEach { ed.tap(it) }
        assertEquals("3.14", ed.text)
        assertEquals(SpaceState.NONE, sm.spaceState)

        ed.space(nowMs = 100L)

        // Time 10:30
        "10:30".forEach { ed.tap(it) }
        assertEquals("3.14 10:30", ed.text)
        assertEquals(SpaceState.NONE, sm.spaceState)

        ed.space(nowMs = 1000L)

        // Hyphenated compound well-known (tap)
        "well-known".forEach { ed.tap(it) }
        assertEquals("3.14 10:30 well-known", ed.text)

        ed.space(nowMs = 2000L)

        // Hyphenated after glide skips PHANTOM
        ed.glide("self")
        ed.tap('-')
        ed.glide("hosted")
        assertEquals("3.14 10:30 well-known self-hosted", ed.text)

        ed.space(nowMs = 3000L)

        // Contraction don't
        "don't".forEach { ed.tap(it) }
        assertEquals("3.14 10:30 well-known self-hosted don't", ed.text)

        // Apostrophe right after glided word skips PHANTOM
        ed.space(nowMs = 4000L)
        ed.glide("hello")
        ed.tap('\'')
        ed.tap('s')
        assertEquals("3.14 10:30 well-known self-hosted don't hello's", ed.text)
    }

    @Test
    fun doubleSpaceTimesOutAfter500msAndDoesNotTriggerOnPeriodSpace() {
        val sm = EnglishSpaceStateMachine()
        val ed = EditorSim(sm)

        ed.glide("hello")
        ed.space(nowMs = 1000L)
        ed.space(nowMs = 1600L) // > 500ms timeout
        assertEquals("hello  ", ed.text)
        assertEquals(SpaceState.NONE, sm.spaceState)

        // Double space within 500ms works on normal letter tail
        val sm2 = EnglishSpaceStateMachine()
        val ed2 = EditorSim(sm2)
        ed2.glide("hi")
        ed2.space(nowMs = 100L)
        ed2.space(nowMs = 500L)
        assertEquals("hi. ", ed2.text)
        assertEquals(SpaceState.DOUBLE_SPACE, sm2.spaceState)

        // Backspace reverts ". " -> "  "
        ed2.backspace()
        assertEquals("hi  ", ed2.text)
        assertEquals(SpaceState.NONE, sm2.spaceState)
    }

    @Test
    fun doubleSpaceIgnoredAfterPeriodAntiphantom() {
        val sm = EnglishSpaceStateMachine()
        val ed = EditorSim(sm)

        ed.glide("done")
        ed.tap('.')
        assertEquals("done. ", ed.text)
        ed.space(nowMs = 100L) // swallowed
        assertEquals("done. ", ed.text)
        ed.space(nowMs = 200L) // prev char is '.', must NOT turn into "done.. "
        assertEquals("done.  ", ed.text)
        assertEquals(SpaceState.NONE, sm.spaceState)
    }

    @Test
    fun cursorMoveAndResetClearStateAndTrackedI() {
        val sm = EnglishSpaceStateMachine()
        val ed = EditorSim(sm)

        ed.tap('i')
        sm.onCursorMovedOrReset()
        assertEquals(SpaceState.NONE, sm.spaceState)
        assertFalse(sm.hasPendingAutoSpaceForCaps())
        assertEquals(TextMutation(commitText = " "), sm.onEnglishSpace("i", true, true, 100L))
    }

    @Test
    fun backspaceAfterConsumedGlideUndoClearsPhantomState() {
        val sm = EnglishSpaceStateMachine()
        sm.onGlideCommitted()
        assertEquals(SpaceState.PHANTOM, sm.spaceState)

        val mut = sm.onEnglishBackspace(consumedByGlideUndo = true, textBeforeCursor = "hello")
        assertTrue(mut.swallowKey)
        assertEquals(SpaceState.NONE, sm.spaceState)
    }

    @Test
    fun doubleHyphenStripsAutoSpaceInsteadOfProducingSpacedDashes() {
        val sm = EnglishSpaceStateMachine()
        val ed = EditorSim(sm)

        ed.glide("foo")
        ed.space(nowMs = 100L)
        assertEquals("foo ", ed.text)

        ed.tap('-')
        assertEquals("foo - ", ed.text)
        assertEquals(SpaceState.ANTIPHANTOM, sm.spaceState)

        ed.tap('-')
        assertEquals("foo --", ed.text)
        assertEquals(SpaceState.NONE, sm.spaceState)
    }

    @Test
    fun autoCapStandaloneIFalseLeavesLowercaseIForUrlsEmailsAndDisabledAutoCap() {
        val sm = EnglishSpaceStateMachine()
        val urlBuf = StringBuilder()

        // i.redd.it with autoCapStandaloneI = false
        for (ch in "i.redd.it") {
            val mut = sm.onEnglishTapChar(
                ch = ch,
                textBeforeCursor = urlBuf.toString(),
                autoSpaceEnabled = false,
                nowMs = 100L,
                autoCapStandaloneI = false,
            )
            if (mut.deleteBefore > 0) urlBuf.delete(urlBuf.length - mut.deleteBefore, urlBuf.length)
            urlBuf.append(mut.commitText)
        }
        assertEquals("i.redd.it", urlBuf.toString())

        // Space, Enter, Apostrophe, and onBeforeGlideCommit also respect autoCapStandaloneI = false
        val sm2 = EnglishSpaceStateMachine()
        assertEquals(TextMutation(commitText = "i"), sm2.onEnglishTapChar('i', "", false, 100L, autoCapStandaloneI = false))
        assertEquals(TextMutation(commitText = " "), sm2.onEnglishSpace("i", true, true, 200L, autoCapStandaloneI = false))

        val sm3 = EnglishSpaceStateMachine()
        sm3.onEnglishTapChar('i', "", false, 100L, autoCapStandaloneI = false)
        assertEquals(TextMutation(commitText = "\n", needsAutoCapsRefresh = true), sm3.onEnglishEnter("i", autoCapStandaloneI = false))

        val sm4 = EnglishSpaceStateMachine()
        sm4.onEnglishTapChar('i', "", false, 100L, autoCapStandaloneI = false)
        assertEquals(TextMutation(), sm4.onBeforeGlideCommit("i", autoCapStandaloneI = false))
    }

    @Test
    fun backspaceDoesNotDeleteWhenTextBeforeCursorDoesNotMatchState() {
        // ANTIPHANTOM with non-space tail resets safely to NONE without swallowing/deleting
        val smAnti = EnglishSpaceStateMachine()
        smAnti.onEnglishTapChar('.', "hello", autoSpaceEnabled = true, nowMs = 100L)
        assertEquals(SpaceState.ANTIPHANTOM, smAnti.spaceState)
        val mutAnti = smAnti.onEnglishBackspace(consumedByGlideUndo = false, textBeforeCursor = "hello.")
        assertFalse(mutAnti.swallowKey)
        assertEquals(0, mutAnti.deleteBefore)
        assertEquals(SpaceState.NONE, smAnti.spaceState)

        // DOUBLE_SPACE with non-". " tail resets safely to NONE without swallowing/deleting
        val smDouble = EnglishSpaceStateMachine()
        smDouble.onEnglishSpace("hi ", autoSpaceEnabled = true, doubleSpacePeriodEnabled = true, nowMs = 100L)
        smDouble.onEnglishSpace("hi ", autoSpaceEnabled = true, doubleSpacePeriodEnabled = true, nowMs = 200L)
        assertEquals(SpaceState.DOUBLE_SPACE, smDouble.spaceState)
        val mutDouble = smDouble.onEnglishBackspace(consumedByGlideUndo = false, textBeforeCursor = "hi!")
        assertFalse(mutDouble.swallowKey)
        assertEquals(0, mutDouble.deleteBefore)
        assertEquals(SpaceState.NONE, smDouble.spaceState)

        // DOUBLE_SPACE with matching ". " tail reverts back to "  "
        val smOk = EnglishSpaceStateMachine()
        smOk.onEnglishSpace("hi", autoSpaceEnabled = true, doubleSpacePeriodEnabled = true, nowMs = 100L)
        smOk.onEnglishSpace("hi ", autoSpaceEnabled = true, doubleSpacePeriodEnabled = true, nowMs = 200L)
        assertEquals(SpaceState.DOUBLE_SPACE, smOk.spaceState)
        val mutOk = smOk.onEnglishBackspace(consumedByGlideUndo = false, textBeforeCursor = "hi. ")
        assertTrue(mutOk.swallowKey)
        assertEquals(2, mutOk.deleteBefore)
        assertEquals("  ", mutOk.commitText)
        assertEquals(SpaceState.NONE, smOk.spaceState)
    }

    @Test
    fun emptyTextBeforeCursorReturnsFalseForTrailingSpaceAndStandaloneI() {
        val sm = EnglishSpaceStateMachine()
        sm.onEnglishTapChar('.', "hello", autoSpaceEnabled = true, nowMs = 100L)
        assertEquals(SpaceState.ANTIPHANTOM, sm.spaceState)

        // Empty textBeforeCursor must NOT behave as if there were a trailing space
        assertEquals(TextMutation(commitText = "/"), sm.onEnglishTapChar('/', "", autoSpaceEnabled = true, nowMs = 120L))

        val sm2 = EnglishSpaceStateMachine()
        sm2.onEnglishTapChar('.', "hello", autoSpaceEnabled = true, nowMs = 100L)
        assertEquals(TextMutation(commitText = " "), sm2.onEnglishSpace("", autoSpaceEnabled = true, doubleSpacePeriodEnabled = true, nowMs = 120L))

        val sm3 = EnglishSpaceStateMachine()
        sm3.onEnglishTapChar('.', "hello", autoSpaceEnabled = true, nowMs = 100L)
        assertEquals(TextMutation(commitText = "\n", needsAutoCapsRefresh = true), sm3.onEnglishEnter(""))

        // Empty textBeforeCursor must NOT trigger standalone-i capitalization
        val sm4 = EnglishSpaceStateMachine()
        sm4.onEnglishTapChar('i', "", autoSpaceEnabled = true, nowMs = 100L)
        assertEquals(TextMutation(commitText = " "), sm4.onEnglishSpace("", autoSpaceEnabled = true, doubleSpacePeriodEnabled = true, nowMs = 120L))
        assertEquals(TextMutation(), sm4.onBeforeGlideCommit(""))
    }

    @Test
    fun doubleSpaceReportsPendingAutoSpaceForCaps() {
        val sm = EnglishSpaceStateMachine()
        sm.onEnglishSpace("hi", autoSpaceEnabled = true, doubleSpacePeriodEnabled = true, nowMs = 100L)
        assertFalse(sm.hasPendingAutoSpaceForCaps())
        sm.onEnglishSpace("hi ", autoSpaceEnabled = true, doubleSpacePeriodEnabled = true, nowMs = 200L)
        assertEquals(SpaceState.DOUBLE_SPACE, sm.spaceState)
        assertTrue(sm.hasPendingAutoSpaceForCaps())
    }
}
