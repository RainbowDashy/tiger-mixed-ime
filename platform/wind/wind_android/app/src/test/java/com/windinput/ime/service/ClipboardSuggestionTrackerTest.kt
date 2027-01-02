package com.windinput.ime.service

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ClipboardSuggestionTrackerTest {

    private val tracker = ClipboardSuggestionTracker()

    @Test
    fun shortTextShowsPreviewAndKeepsFullText() {
        val raw = "  验证码 123456  "
        val suggestion = tracker.evaluate(
            rawText = raw,
            timestampMs = 1_000L,
            nowMs = 5_000L,
            isSensitive = false,
        )
        assertNotNull(suggestion)
        assertEquals("验证码 123456", suggestion!!.preview)
        assertEquals(raw, suggestion.fullText)
        assertFalse(suggestion.isSensitive)
        assertTrue(suggestion.signature.startsWith("1000:${raw.length}:"))
    }

    @Test
    fun longTextCollapsesWhitespaceAndTruncatesWithEllipsis() {
        val raw = "  第一行\r\n\t第二行   第三行\n第四行超长内容ABCDEFGHIJKLMNOPQRSTUVWXYZ  "
        val suggestion = tracker.evaluate(
            rawText = raw,
            timestampMs = 1_000L,
            nowMs = 2_000L,
            isSensitive = false,
        )
        assertNotNull(suggestion)
        val expectedCollapsed = "第一行 第二行 第三行 第四行超长内容ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        assertEquals(expectedCollapsed.take(28) + "…", suggestion!!.preview)
        assertEquals(raw, suggestion.fullText)
    }

    @Test
    fun exactLimitAndTrailingWhitespaceDoNotTruncate() {
        val raw = "a".repeat(28) + "   \n\t  "
        val suggestion = tracker.evaluate(
            rawText = raw,
            timestampMs = 1_000L,
            nowMs = 1_500L,
            isSensitive = false,
        )
        assertNotNull(suggestion)
        assertEquals("a".repeat(28), suggestion!!.preview)
        assertEquals(raw, suggestion.fullText)
    }

    @Test
    fun emojiAtTruncationBoundaryDoesNotSplitSurrogatePair() {
        val raw = "a".repeat(27) + "😀tail"
        val suggestion = tracker.evaluate(
            rawText = raw,
            timestampMs = 1_000L,
            nowMs = 1_500L,
            isSensitive = false,
        )
        assertNotNull(suggestion)
        assertEquals("a".repeat(27) + "…", suggestion!!.preview)
    }

    @Test
    fun sensitiveTextMasksPreviewToBulletsButKeepsFullText() {
        val secret = "s3cr3t-P@ssw0rd!"
        val suggestion = tracker.evaluate(
            rawText = secret,
            timestampMs = 1_000L,
            nowMs = 3_000L,
            isSensitive = true,
        )
        assertNotNull(suggestion)
        assertEquals("••••", suggestion!!.preview)
        assertEquals(secret, suggestion.fullText)
        assertTrue(suggestion.isSensitive)
    }

    @Test
    fun expiredClipboardReturnsNull() {
        val atBoundary = tracker.evaluate(
            rawText = "hello",
            timestampMs = 10_000L,
            nowMs = 70_000L,
            isSensitive = false,
        )
        assertNotNull(atBoundary)

        val expired = tracker.evaluate(
            rawText = "hello",
            timestampMs = 10_000L,
            nowMs = 70_001L,
            isSensitive = false,
        )
        assertNull(expired)
    }

    @Test
    fun unknownTimestampAllowsOnceThenSuppresses() {
        val first = tracker.evaluate(
            rawText = "no-ts",
            timestampMs = 0L,
            nowMs = 100_000L,
            isSensitive = false,
        )
        assertNotNull(first)
        tracker.markConsumed(first!!.signature)

        val second = tracker.evaluate(
            rawText = "no-ts",
            timestampMs = 0L,
            nowMs = 100_500L,
            isSensitive = false,
        )
        assertNull(second)

        val differentText = tracker.evaluate(
            rawText = "no-ts-2",
            timestampMs = -1L,
            nowMs = 100_600L,
            isSensitive = false,
        )
        assertNotNull(differentText)
        assertNotEquals(first.signature, differentText!!.signature)
    }

    @Test
    fun consumedSuggestionDoesNotRepeat() {
        val first = tracker.evaluate(
            rawText = "copy-once",
            timestampMs = 1_000L,
            nowMs = 2_000L,
            isSensitive = false,
        )
        assertNotNull(first)
        tracker.markConsumed(first!!.signature)

        val repeated = tracker.evaluate(
            rawText = "copy-once",
            timestampMs = 1_000L,
            nowMs = 3_000L,
            isSensitive = false,
        )
        assertNull(repeated)
    }

    @Test
    fun dismissedSuggestionDoesNotRepeat() {
        val first = tracker.evaluate(
            rawText = "dismiss-me",
            timestampMs = 2_000L,
            nowMs = 4_000L,
            isSensitive = false,
        )
        assertNotNull(first)
        tracker.markDismissed(first!!.signature)

        val repeated = tracker.evaluate(
            rawText = "dismiss-me",
            timestampMs = 2_000L,
            nowMs = 5_000L,
            isSensitive = false,
        )
        assertNull(repeated)
    }

    @Test
    fun newCopyShowsAgainAfterConsumeOrDismiss() {
        val first = tracker.evaluate(
            rawText = "same-text",
            timestampMs = 1_000L,
            nowMs = 2_000L,
            isSensitive = false,
        )!!
        tracker.markConsumed(first.signature)

        val recopied = tracker.evaluate(
            rawText = "same-text",
            timestampMs = 5_000L,
            nowMs = 6_000L,
            isSensitive = false,
        )
        assertNotNull(recopied)
        assertNotEquals(first.signature, recopied!!.signature)
        tracker.markDismissed(recopied.signature)

        val different = tracker.evaluate(
            rawText = "new-text",
            timestampMs = 5_000L,
            nowMs = 6_500L,
            isSensitive = false,
        )
        assertNotNull(different)
        assertEquals("new-text", different!!.preview)
    }

    @Test
    fun blankAndWhitespaceOnlyReturnNull() {
        for (input in listOf(null, "", "   ", "\r\n\t  ")) {
            val result = tracker.evaluate(
                rawText = input,
                timestampMs = 1_000L,
                nowMs = 2_000L,
                isSensitive = false,
            )
            assertNull(result)
        }
    }

    @Test
    fun overMaxClipboardLengthReturnsNullWhileBoundaryAllowed() {
        val atLimit = "a".repeat(ClipboardSuggestionTracker.MAX_CLIPBOARD_CHARS)
        val ok = tracker.evaluate(
            rawText = atLimit,
            timestampMs = 1_000L,
            nowMs = 2_000L,
            isSensitive = false,
        )
        assertNotNull(ok)
        assertEquals(ClipboardSuggestionTracker.MAX_CLIPBOARD_CHARS, ok!!.fullText.length)

        val tooLong = "a".repeat(ClipboardSuggestionTracker.MAX_CLIPBOARD_CHARS + 1)
        val rejected = tracker.evaluate(
            rawText = tooLong,
            timestampMs = 1_000L,
            nowMs = 2_000L,
            isSensitive = false,
        )
        assertNull(rejected)
    }

    @Test
    fun signatureUsesO1HeadAndTailSlices() {
        val middleA = "A".repeat(200)
        val middleB = "B".repeat(200)
        val head = "h".repeat(64)
        val tail = "t".repeat(64)

        val s1 = tracker.evaluate(head + middleA + tail, 1_000L, 2_000L, false)!!
        val sSameEdges = tracker.evaluate(head + middleB + tail, 1_000L, 2_000L, false)!!
        assertEquals(s1.signature, sSameEdges.signature)

        val sDiffHead = tracker.evaluate("H" + head.drop(1) + middleA + tail, 1_000L, 2_000L, false)!!
        val sDiffTail = tracker.evaluate(head + middleA + tail.dropLast(1) + "T", 1_000L, 2_000L, false)!!
        assertNotEquals(s1.signature, sDiffHead.signature)
        assertNotEquals(s1.signature, sDiffTail.signature)
    }
}
