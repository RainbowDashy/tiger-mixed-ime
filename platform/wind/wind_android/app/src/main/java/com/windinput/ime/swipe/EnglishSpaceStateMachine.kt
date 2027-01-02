package com.windinput.ime.swipe

/**
 * Pure-JVM English spacing & standalone-`i` state machine inspired by FUTO Keyboard's `SpaceState`.
 *
 * Designed exclusively for English-mode tap and glide interaction (never runs on Chinese code input).
 * Zero `android.*` dependencies so every transition can be unit-tested exhaustively on the JVM.
 */
enum class SpaceState {
    /** Normal state; no pending phantom space or auto-inserted trailing space. */
    NONE,

    /**
     * A glided word (or replaced alternative) was just committed without a physical trailing space.
     * The next English letter/digit tap or glide prepends a single space; punctuation, Enter,
     * Backspace, or cursor moves discard the phantom space without inserting one.
     */
    PHANTOM,

    /**
     * Punctuation (or a space-appending action) just inserted a single physical trailing space.
     * - Pressing Space silently swallows the redundant space (while arming double-space-to-period).
     * - Pressing punctuation or `/` strips the trailing space before attaching tightly.
     * - Pressing Enter strips the trailing space before inserting the newline.
     * - Pressing Backspace removes that trailing space and resets to [NONE].
     */
    ANTIPHANTOM,

    /**
     * Double-space just turned `" "` into `". "`.
     * An immediate Backspace reverts `". "` back to `"  "` and returns to [NONE].
     */
    DOUBLE_SPACE,
}

/**
 * Immutable edit instruction returned by [EnglishSpaceStateMachine].
 *
 * Contract: when [deleteBefore] > 0, [commitText] is non-empty, or [swallowKey] is true,
 * the caller applies `deleteBefore` then `commitText` instead of dispatching the raw key event.
 */
data class TextMutation(
    val deleteBefore: Int = 0,
    val commitText: String = "",
    val swallowKey: Boolean = false,
    val needsAutoCapsRefresh: Boolean = false,
)

class EnglishSpaceStateMachine(
    private val doubleSpaceTimeoutMs: Long = DEFAULT_DOUBLE_SPACE_TIMEOUT_MS,
) {
    companion object {
        const val DEFAULT_DOUBLE_SPACE_TIMEOUT_MS = 500L
        private const val MAX_TAPPED_WORD_LEN = 24

        private const val OPENING_BOUNDARIES = "([{<'\"“‘"
        private const val FOLLOWED_BY_SPACE_PUNCT = ",.!?;:)]}"
        private const val ANTIPHANTOM_STRIP_ONLY_PUNCT = "/\""
        private const val DOUBLE_SPACE_CLOSING_CHARS = ")]}>”’\"'"
    }

    var spaceState: SpaceState = SpaceState.NONE
        private set

    private val tappedWord = StringBuilder(MAX_TAPPED_WORD_LEN)
    private var tappedWordStartedAtBoundary = false
    private var tappedWordOverflowed = false

    private var lastSpaceTimeMs = -1L
    private var doubleSpaceArmed = false

    /**
     * True when the logical state implies a space precedes the next typed character
     * (used so auto-caps can light up immediately after glide or auto-spaced punctuation).
     */
    fun hasPendingAutoSpaceForCaps(): Boolean =
        spaceState == SpaceState.PHANTOM ||
            spaceState == SpaceState.ANTIPHANTOM ||
            spaceState == SpaceState.DOUBLE_SPACE

    /** Call right before committing a glided word so a preceding standalone `i` becomes `I`. */
    fun onBeforeGlideCommit(
        textBeforeCursor: String,
        autoCapStandaloneI: Boolean = true,
    ): TextMutation {
        clearDoubleSpace()
        val capI = shouldCapitalizeStandaloneI(textBeforeCursor, autoCapStandaloneI)
        clearTappedWord()
        return if (capI) {
            TextMutation(deleteBefore = 1, commitText = "I")
        } else {
            TextMutation()
        }
    }

    /** Record that a glided word finished committing. */
    fun onGlideCommitted(hadTrailingSpace: Boolean = false) {
        clearTappedWord()
        clearDoubleSpace()
        spaceState = if (hadTrailingSpace) SpaceState.ANTIPHANTOM else SpaceState.PHANTOM
    }

    /** Record that the user replaced the just-glided word with an alternative candidate. */
    fun onGlideAlternativePicked(hasTrailingSpace: Boolean = false) {
        clearTappedWord()
        clearDoubleSpace()
        spaceState = if (hasTrailingSpace) SpaceState.ANTIPHANTOM else SpaceState.PHANTOM
    }

    /** Handle a non-space, non-newline English tap character. */
    fun onEnglishTapChar(
        ch: Char,
        textBeforeCursor: String,
        autoSpaceEnabled: Boolean,
        nowMs: Long,
        autoCapStandaloneI: Boolean = true,
    ): TextMutation {
        clearDoubleSpace()

        if (isAsciiLetterOrDigit(ch)) {
            val prevState = spaceState
            spaceState = SpaceState.NONE
            return if (prevState == SpaceState.PHANTOM) {
                val prefix = if (textBeforeCursor.isEmpty() || !textBeforeCursor.last().isWhitespace()) {
                    " "
                } else {
                    ""
                }
                tappedWord.setLength(0)
                tappedWord.append(ch)
                tappedWordStartedAtBoundary = true
                tappedWordOverflowed = false
                TextMutation(commitText = prefix + ch)
            } else {
                if (tappedWord.isEmpty() && !tappedWordOverflowed) {
                    tappedWordStartedAtBoundary =
                        textBeforeCursor.isEmpty() || isOpeningBoundary(textBeforeCursor.last())
                    tappedWord.append(ch)
                } else if (!tappedWordOverflowed) {
                    if (tappedWord.length < MAX_TAPPED_WORD_LEN) {
                        tappedWord.append(ch)
                    } else {
                        tappedWordOverflowed = true
                    }
                }
                TextMutation(commitText = ch.toString())
            }
        }

        val prevState = spaceState
        val capI = shouldCapitalizeStandaloneI(textBeforeCursor, autoCapStandaloneI)
        clearTappedWord()
        spaceState = SpaceState.NONE

        if (ch == '\'') {
            return when {
                capI -> TextMutation(deleteBefore = 1, commitText = "I'")
                prevState == SpaceState.ANTIPHANTOM && hasTrailingSpace(textBeforeCursor) ->
                    TextMutation(deleteBefore = 1, commitText = "'")
                else -> TextMutation(commitText = "'")
            }
        }

        if (ch == '-') {
            if (prevState == SpaceState.ANTIPHANTOM && textBeforeCursor.endsWith("- ")) {
                return TextMutation(deleteBefore = 1, commitText = "-")
            }
            if (autoSpaceEnabled && prevState != SpaceState.PHANTOM && textBeforeCursor.lastOrNull() == ' ') {
                spaceState = SpaceState.ANTIPHANTOM
                return TextMutation(commitText = "- ")
            }
            return TextMutation(commitText = "-")
        }

        if (ch in FOLLOWED_BY_SPACE_PUNCT) {
            val stripAutoSpace = prevState == SpaceState.ANTIPHANTOM && hasTrailingSpace(textBeforeCursor)
            val deleteBefore = if (capI || stripAutoSpace) 1 else 0
            val baseText = when {
                capI -> "I$ch"
                else -> ch.toString()
            }
            val effectiveBefore = when {
                capI && textBeforeCursor.isNotEmpty() -> textBeforeCursor.dropLast(1) + "I"
                stripAutoSpace && textBeforeCursor.isNotEmpty() -> textBeforeCursor.dropLast(1)
                else -> textBeforeCursor
            }
            val prevEffectiveChar = effectiveBefore.lastOrNull()
            val isNumericDecimalOrTime = (ch == '.' || ch == ':') && prevEffectiveChar?.let(::isAsciiDigit) == true
            val isStackedSentencePunct =
                (ch == '.' || ch == '!' || ch == '?') &&
                    prevEffectiveChar != null &&
                    prevEffectiveChar in ".!?"
            val appendSpace = autoSpaceEnabled && !isNumericDecimalOrTime && !isStackedSentencePunct

            return if (appendSpace) {
                spaceState = SpaceState.ANTIPHANTOM
                TextMutation(
                    deleteBefore = deleteBefore,
                    commitText = "$baseText ",
                    needsAutoCapsRefresh = true,
                )
            } else {
                TextMutation(
                    deleteBefore = deleteBefore,
                    commitText = baseText,
                )
            }
        }

        if (ch in ANTIPHANTOM_STRIP_ONLY_PUNCT) {
            return if (prevState == SpaceState.ANTIPHANTOM && hasTrailingSpace(textBeforeCursor)) {
                TextMutation(deleteBefore = 1, commitText = ch.toString())
            } else {
                TextMutation(commitText = ch.toString())
            }
        }

        return TextMutation(commitText = ch.toString())
    }

    /** Handle Space key in English mode, including `ANTIPHANTOM` swallow and double-space-to-period. */
    fun onEnglishSpace(
        textBeforeCursor: String,
        autoSpaceEnabled: Boolean,
        doubleSpacePeriodEnabled: Boolean,
        nowMs: Long,
        autoCapStandaloneI: Boolean = true,
    ): TextMutation {
        val prevState = spaceState
        val capI = shouldCapitalizeStandaloneI(textBeforeCursor, autoCapStandaloneI)
        clearTappedWord()

        val withinTimeout = doubleSpaceArmed &&
            lastSpaceTimeMs >= 0L &&
            (nowMs - lastSpaceTimeMs) in 0L..doubleSpaceTimeoutMs

        if (doubleSpacePeriodEnabled && withinTimeout && !capI && isDoubleSpaceTriggerTail(textBeforeCursor)) {
            clearDoubleSpace()
            spaceState = SpaceState.DOUBLE_SPACE
            return TextMutation(deleteBefore = 1, commitText = ". ", needsAutoCapsRefresh = true)
        }

        spaceState = SpaceState.NONE
        if (doubleSpacePeriodEnabled) {
            doubleSpaceArmed = true
            lastSpaceTimeMs = nowMs
        } else {
            clearDoubleSpace()
        }

        if (capI) {
            return TextMutation(deleteBefore = 1, commitText = "I ", needsAutoCapsRefresh = true)
        }
        if (prevState == SpaceState.ANTIPHANTOM && hasTrailingSpace(textBeforeCursor)) {
            return TextMutation(swallowKey = true)
        }
        return TextMutation(commitText = " ")
    }

    /** Handle Enter key in English mode (strips `ANTIPHANTOM` trailing space and fixes standalone `i`). */
    fun onEnglishEnter(
        textBeforeCursor: String = "",
        autoCapStandaloneI: Boolean = true,
    ): TextMutation {
        val prevState = spaceState
        val capI = shouldCapitalizeStandaloneI(textBeforeCursor, autoCapStandaloneI)
        clearTappedWord()
        clearDoubleSpace()
        spaceState = SpaceState.NONE
        return when {
            capI -> TextMutation(deleteBefore = 1, commitText = "I\n", needsAutoCapsRefresh = true)
            prevState == SpaceState.ANTIPHANTOM && hasTrailingSpace(textBeforeCursor) ->
                TextMutation(deleteBefore = 1, commitText = "\n", needsAutoCapsRefresh = true)
            else -> TextMutation(commitText = "\n", needsAutoCapsRefresh = true)
        }
    }

    /** Handle Backspace in English mode, reverting double-space `. ` or stripping `ANTIPHANTOM` space only when [textBeforeCursor] matches. */
    fun onEnglishBackspace(
        consumedByGlideUndo: Boolean,
        textBeforeCursor: String = "",
    ): TextMutation {
        clearDoubleSpace()
        val prevState = spaceState
        if (consumedByGlideUndo) {
            clearTappedWord()
            spaceState = SpaceState.NONE
            return TextMutation(swallowKey = true, needsAutoCapsRefresh = true)
        }
        return when (prevState) {
            SpaceState.DOUBLE_SPACE -> {
                clearTappedWord()
                spaceState = SpaceState.NONE
                if (textBeforeCursor.endsWith(". ")) {
                    TextMutation(deleteBefore = 2, commitText = "  ", swallowKey = true, needsAutoCapsRefresh = true)
                } else {
                    TextMutation(needsAutoCapsRefresh = true)
                }
            }
            SpaceState.ANTIPHANTOM -> {
                clearTappedWord()
                spaceState = SpaceState.NONE
                if (textBeforeCursor.endsWith(" ")) {
                    TextMutation(deleteBefore = 1, commitText = "", swallowKey = true, needsAutoCapsRefresh = true)
                } else {
                    TextMutation(needsAutoCapsRefresh = true)
                }
            }
            SpaceState.PHANTOM -> {
                clearTappedWord()
                spaceState = SpaceState.NONE
                TextMutation(needsAutoCapsRefresh = true)
            }
            SpaceState.NONE -> {
                if (tappedWord.isNotEmpty() && !tappedWordOverflowed) {
                    tappedWord.deleteCharAt(tappedWord.length - 1)
                    if (tappedWord.isEmpty()) {
                        tappedWordStartedAtBoundary = false
                    }
                } else {
                    clearTappedWord()
                }
                TextMutation(needsAutoCapsRefresh = true)
            }
        }
    }

    fun onCursorMovedOrReset() {
        clearTappedWord()
        clearDoubleSpace()
        spaceState = SpaceState.NONE
    }

    fun reset() {
        onCursorMovedOrReset()
    }

    private fun shouldCapitalizeStandaloneI(
        textBeforeCursor: String,
        autoCapStandaloneI: Boolean = true,
    ): Boolean {
        if (!autoCapStandaloneI) return false
        if (textBeforeCursor.isEmpty()) return false
        if (tappedWordOverflowed || !tappedWordStartedAtBoundary) return false
        if (tappedWord.length != 1 || tappedWord[0] != 'i') return false
        if (textBeforeCursor.last() != 'i') return false
        if (textBeforeCursor.length >= 2 && !isOpeningBoundary(textBeforeCursor[textBeforeCursor.length - 2])) {
            return false
        }
        return true
    }

    private fun isDoubleSpaceTriggerTail(textBeforeCursor: String): Boolean {
        if (textBeforeCursor.length < 2) return false
        if (textBeforeCursor.last() != ' ') return false
        val prev = textBeforeCursor[textBeforeCursor.length - 2]
        return prev.isLetterOrDigit() || prev in DOUBLE_SPACE_CLOSING_CHARS
    }

    private fun hasTrailingSpace(textBeforeCursor: String): Boolean =
        textBeforeCursor.isNotEmpty() && textBeforeCursor.last() == ' '

    private fun isOpeningBoundary(ch: Char): Boolean =
        ch.isWhitespace() || ch in OPENING_BOUNDARIES

    private fun isAsciiLetterOrDigit(ch: Char): Boolean =
        ch in 'a'..'z' || ch in 'A'..'Z' || isAsciiDigit(ch)

    private fun isAsciiDigit(ch: Char): Boolean = ch in '0'..'9'

    private fun clearTappedWord() {
        tappedWord.setLength(0)
        tappedWordStartedAtBoundary = false
        tappedWordOverflowed = false
    }

    private fun clearDoubleSpace() {
        doubleSpaceArmed = false
        lastSpaceTimeMs = -1L
    }
}
