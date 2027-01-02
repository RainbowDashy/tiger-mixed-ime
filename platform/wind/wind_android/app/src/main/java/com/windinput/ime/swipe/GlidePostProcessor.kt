package com.windinput.ime.swipe

import java.util.Locale

enum class GlideShiftMode {
    NONE,
    ONCE,
    LOCKED,
}

/**
 * Tracks the most recently auto-committed glide word so the user can:
 * 1. Tap one of the 3 alternative candidates (#2/#3/#4) in the candidate bar to replace it in-place.
 * 2. Press Backspace immediately to delete the whole swiped word (including any auto-inserted leading space).
 */
data class GlideCommitState(
    val committedWord: String,
    val alternatives: List<String>,
    val leadingSpaceCount: Int,
) {
    val wordCodePoints: Int
        get() = committedWord.codePointCount(0, committedWord.length)

    val totalUndoCodePoints: Int
        get() = leadingSpaceCount + wordCodePoints

    val committedTextWithSpace: String
        get() = if (leadingSpaceCount > 0) " ".repeat(leadingSpaceCount) + committedWord else committedWord

    /**
     * Swap the currently committed word with `alternatives[altIndex]`, returning
     * `(replacementWord, deleteCodePoints, nextState)`.
     */
    fun pickAlternative(altIndex: Int): Triple<String, Int, GlideCommitState>? {
        if (altIndex !in alternatives.indices) return null
        val picked = alternatives[altIndex]
        val deleteCp = wordCodePoints
        val nextAlts = alternatives.toMutableList()
        nextAlts[altIndex] = committedWord
        val nextState = GlideCommitState(
            committedWord = picked,
            alternatives = nextAlts,
            leadingSpaceCount = leadingSpaceCount,
        )
        return Triple(picked, deleteCp, nextState)
    }
}

/**
 * Pure-JVM English glide post-processing helpers (zero Android deps, fully unit-testable):
 * - Context word extraction matching FUTO's apostrophe-safe regex
 * - Leading auto-space decision
 * - Shift / CapsLock capitalization preserving dictionary surfaces (`I`, `don't`, `JavaScript`)
 * - Top-1 commit + 3-alternative candidate bar split
 */
object GlidePostProcessor {

    private val CONTEXT_SPLIT_REGEX = Regex("[^\\w']+")
    private const val CHINESE_CONTEXT_BREAK_PUNCT = "，。！？；：、（）【】《》「」『』—…"
    private const val CHINESE_NO_SPACE_AFTER_PUNCT = "，。！？；：、（）【】《》「」『』"
    private const val NO_SPACE_AFTER = "([{<'“‘/\n\t-_@#，。！？；：、（）【】《》「」『』"
    private const val CONTEXT_BREAK_ASCII = ".!?"
    const val MAX_ALTERNATIVES = 3

    /** Returns true for CJK Unified Ideographs (BMP + Extension A–G + Compatibility). */
    fun isCjkCodePoint(cp: Int): Boolean =
        cp in 0x4E00..0x9FFF ||
            cp in 0x3400..0x4DBF ||
            cp in 0xF900..0xFAFF ||
            cp in 0x20000..0x2CEAF ||
            cp in 0x2CEB0..0x2EBEF ||
            cp in 0x30000..0x323AF

    /** Extract up to [maxWords] preceding English words after the last CJK char, Chinese punct, or clause/sentence break. */
    fun extractContextWords(textBeforeCursor: String, maxWords: Int = 10): List<String> {
        if (textBeforeCursor.isEmpty() || maxWords <= 0) return emptyList()
        val lastLine = textBeforeCursor.substringAfterLast('\n')
        var cutIndex = 0
        var idx = lastLine.length
        while (idx > 0) {
            val cp = lastLine.codePointBefore(idx)
            val charCount = Character.charCount(cp)
            val ch = if (charCount == 1) cp.toChar() else '\u0000'
            if (isCjkCodePoint(cp) ||
                (charCount == 1 && (ch in CHINESE_CONTEXT_BREAK_PUNCT || ch in CONTEXT_BREAK_ASCII))
            ) {
                cutIndex = idx
                break
            }
            idx -= charCount
        }
        val segment = lastLine.substring(cutIndex)
            .replace('\u2019', '\'')
            .replace('\u2018', '\'')
        return segment
            .splitToSequence(CONTEXT_SPLIT_REGEX)
            .map { it.trim('\'') }
            .filter { it.isNotEmpty() && it.any(Char::isLetter) }
            .toList()
            .takeLast(maxWords)
    }

    /**
     * Decide whether to prepend a single ASCII space before committing a glided word.
     * Prepending (instead of appending) lets punctuation immediately follow a glided word cleanly.
     *
     * CJK characters consult [panguSpacingEnabled] (defaulting to [autoSpaceEnabled] for compatibility);
     * straight double quotes `"` distinguish closing vs opening quotes while straight `'` stays a
     * word connector; digits followed by `.` or `:` (e.g. `3.`, `10:`) never receive an automatic space.
     */
    fun needsLeadingSpace(
        textBeforeCursor: String,
        autoSpaceEnabled: Boolean,
        panguSpacingEnabled: Boolean = autoSpaceEnabled,
    ): Boolean {
        if (textBeforeCursor.isEmpty()) return false
        val lastCp = textBeforeCursor.codePointBefore(textBeforeCursor.length)
        if (isCjkCodePoint(lastCp)) return panguSpacingEnabled
        val last = textBeforeCursor.last()
        if (last.isWhitespace()) return false
        if (last in CHINESE_NO_SPACE_AFTER_PUNCT) {
            // Chinese fullwidth punctuation never gets an ASCII space afterward.
            return false
        }
        if (last == '"') {
            if (!autoSpaceEnabled) return false
            val prev = if (textBeforeCursor.length >= 2) textBeforeCursor[textBeforeCursor.length - 2] else null
            return prev != null && (prev.isLetterOrDigit() || prev in ".,!?;:)]}>”’%")
        }
        if (last == '\'') return false
        if ((last == '.' || last == ':') &&
            textBeforeCursor.length >= 2 &&
            textBeforeCursor[textBeforeCursor.length - 2] in '0'..'9'
        ) {
            return false
        }
        if (!autoSpaceEnabled) return false
        if (last in NO_SPACE_AFTER) return false
        return last.isLetterOrDigit() || last in ".,!?;:)]}>”’%"
    }

    /**
     * When a leading space is about to be auto-inserted (e.g. gliding directly after `"Hello."`),
     * Android's `getCursorCapsMode()` has not seen the space yet. Promote [GlideShiftMode.NONE] to
     * [GlideShiftMode.ONCE] if the preceding text ends a sentence (or on CAP_WORDS fields).
     */
    fun effectiveShiftMode(
        requested: GlideShiftMode,
        textBeforeCursor: String,
        leadingSpace: Boolean,
        capSentences: Boolean,
        capWords: Boolean,
    ): GlideShiftMode {
        if (requested != GlideShiftMode.NONE || !leadingSpace) return requested
        if (capWords) return GlideShiftMode.ONCE
        if (!capSentences) return GlideShiftMode.NONE
        var i = textBeforeCursor.length - 1
        while (i >= 0 && textBeforeCursor[i] == ' ') i--
        while (i >= 0 && textBeforeCursor[i] in "\"'”’)]}") i--
        return if (i >= 0 && textBeforeCursor[i] in ".!?") GlideShiftMode.ONCE else GlideShiftMode.NONE
    }

    /** Apply shift state to a decoded dictionary word without corrupting intrinsic casing/apostrophes/camelCase brands. */
    fun applyCapitalization(word: String, shiftMode: GlideShiftMode): String {
        if (word.isEmpty()) return word
        return when (shiftMode) {
            GlideShiftMode.NONE -> word
            GlideShiftMode.LOCKED -> word.uppercase(Locale.ROOT)
            GlideShiftMode.ONCE -> {
                if (word.length >= 2 && word.substring(1).any(Char::isUpperCase)) {
                    return word
                }
                val first = word[0]
                if (first.isLowerCase()) {
                    first.uppercaseChar() + word.substring(1)
                } else {
                    word
                }
            }
        }
    }

    /**
     * Convert ranked decoder words into a [GlideCommitState]:
     * - Exact case-sensitive deduplication so `March`/`march` and `US`/`us` both survive as alternatives
     * - Optional [rejectedTopWord] promotes `#2` to `top1` and moves the rejected `#1` into `alternatives`
     * - Top-1 becomes `committedWord` (auto-committed immediately on finger lift)
     * - Next up to 3 distinct words (#2, #3, #4) populate `alternatives` for the candidate bar
     */
    fun buildCommitState(
        rawCandidates: List<String>,
        shiftMode: GlideShiftMode,
        leadingSpace: Boolean,
        rejectedTopWord: String? = null,
    ): GlideCommitState? {
        val seen = HashSet<String>(8)
        val formatted = ArrayList<String>(4)
        for (raw in rawCandidates) {
            val trimmed = raw.trim()
            if (trimmed.isEmpty()) continue
            val cased = applyCapitalization(trimmed, shiftMode)
            if (seen.add(cased)) {
                formatted += cased
                if (formatted.size >= 1 + MAX_ALTERNATIVES) break
            }
        }
        if (formatted.isEmpty()) return null
        if (!rejectedTopWord.isNullOrEmpty() &&
            formatted.size >= 2 &&
            formatted[0].equals(rejectedTopWord, ignoreCase = true)
        ) {
            val promoted = formatted[1]
            formatted[1] = formatted[0]
            formatted[0] = promoted
        }
        val top1 = formatted[0]
        val alts = if (formatted.size > 1) formatted.subList(1, formatted.size).toList() else emptyList()
        return GlideCommitState(
            committedWord = top1,
            alternatives = alts,
            leadingSpaceCount = if (leadingSpace) 1 else 0,
        )
    }
}
