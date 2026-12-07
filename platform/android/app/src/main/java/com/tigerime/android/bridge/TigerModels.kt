package com.tigerime.android.bridge

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

val TigerJson = Json {
    ignoreUnknownKeys = true
    encodeDefaults = true
    explicitNulls = false
}

@Serializable
data class DecodeConfig(
    @SerialName("redundant3_penalty") val redundant3Penalty: Double = 1.8,
    @SerialName("redundant4_penalty") val redundant4Penalty: Double = 2.4,
    @SerialName("rare4_protection_bonus") val rare4ProtectionBonus: Double = 0.6,
    @SerialName("rank_penalty_beta") val rankPenaltyBeta: Double = 0.85,
    @SerialName("cs_gate_2letter") val csGate2Letter: Double = 3.2,
    @SerialName("cs_gate_3letter") val csGate3Letter: Double = 1.25,
    @SerialName("cs_gate_4letter") val csGate4Letter: Double = 0.75,
    @SerialName("cs_bonus_5plus") val csBonus5Plus: Double = 0.6,
    @SerialName("char_reward") val charReward: Double = 1.6,
    @SerialName("freeze_horizon_keys") val freezeHorizonKeys: Int = 8,
    @SerialName("beam_width") val beamWidth: Int = 48,
    @SerialName("enable_1jian_stem2") val enable1JianStem2: Boolean = true,
    @SerialName("pangu_spacing") val panguSpacing: Boolean = true,
    @SerialName("smart_punctuation") val smartPunctuation: Boolean = true,
    @SerialName("enable_user_learning") val enableUserLearning: Boolean = true,
    @SerialName("user_learning_scale") val userLearningScale: Double = 1.0,
    @SerialName("quick_symbol_auto_commit") val quickSymbolAutoCommit: Boolean = true,
    @SerialName("freeze_min_score_gap") val freezeMinScoreGap: Double = 1.2,
    @SerialName("enable_post_filters") val enablePostFilters: Boolean = true,
    @SerialName("traditional_output") val traditionalOutput: Boolean = false,
    @SerialName("config_version") val configVersion: Int = 1,
    @SerialName("page_size") val pageSize: Int = 8,
    @SerialName("habit_half_life_ticks") val habitHalfLifeTicks: Long = 10000L,
    @SerialName("enabled_packs") val enabledPacks: List<String> = emptyList(),
)

@Serializable
data class CandidateView(val text: String, val comment: String? = null)

@Serializable
data class PreeditSegment(
    val display: String,
    val frozen: Boolean = false,
    val style: String = "active_zh",
    val badge: String? = null,
)

@Serializable
data class SessionSnapshot(
    val committed: String? = null,
    @SerialName("raw_display") val rawDisplay: String = "",
    val mode: String = "idle",
    @SerialName("preedit_segments") val preeditSegments: List<PreeditSegment> = emptyList(),
    val candidates: List<CandidateView> = emptyList(),
    @SerialName("page_index") val pageIndex: Int = 0,
    @SerialName("total_pages") val totalPages: Int = 1,
    val revision: Long = 0L,
) {
    val hasActivePreedit: Boolean
        get() = mode != "idle" || preeditSegments.isNotEmpty() || rawDisplay.isNotEmpty()
}

@Serializable
data class PollRefinedResponse(val ready: Boolean = false, val snapshot: SessionSnapshot? = null)

@Serializable
data class EngineStats(
    @SerialName("tiger_char_count") val tigerCharCount: Int = 0,
    @SerialName("en_word_count") val enWordCount: Int = 0,
    @SerialName("zh_phrase_count") val zhPhraseCount: Int = 0,
    @SerialName("has_fivegram") val hasFivegram: Boolean = false,
    @SerialName("has_neural") val hasNeural: Boolean = false,
    @SerialName("fivegram_model") val fivegramModel: String? = null,
    @SerialName("neural_model") val neuralModel: String? = null,
)

@Serializable
data class RuntimeStatus(val stats: EngineStats = EngineStats())

object KeyActionJson {
    const val BACKSPACE = """{"type":"backspace"}"""
    const val SPACE = """{"type":"space"}"""
    const val ENTER = """{"type":"enter"}"""
    const val ESCAPE = """{"type":"escape"}"""
    const val PAGE_NEXT = """{"type":"page_next"}"""
    const val PAGE_PREV = """{"type":"page_prev"}"""

    fun charOf(ch: Char): String {
        val esc = when {
            ch == '\\' -> "\\\\"
            ch == '"' -> "\\\""
            ch == '\b' -> "\\b"
            ch == '\u000C' -> "\\f"
            ch == '\n' -> "\\n"
            ch == '\r' -> "\\r"
            ch == '\t' -> "\\t"
            ch.code < 0x20 -> String.format(java.util.Locale.US, "\\u%04x", ch.code)
            else -> ch.toString()
        }
        return """{"type":"char","ch":"$esc"}"""
    }

    fun selectCandidate(oneBasedIndex: Int): String = """{"type":"select_candidate","index":$oneBasedIndex}"""
}
