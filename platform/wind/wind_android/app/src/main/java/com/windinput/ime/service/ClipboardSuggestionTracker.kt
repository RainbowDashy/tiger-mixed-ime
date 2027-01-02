package com.windinput.ime.service

/**
 * 剪贴板建议条的一条展示快照（纯 Kotlin，可 JVM 单测）。
 *
 * @property preview 胶囊中展示的摘要：敏感内容固定为 `"••••"`，普通文本折叠空白并截断
 * @property fullText 原始剪贴板全文，点击粘贴时原样 `commitText`
 * @property isSensitive 是否为敏感内容（密码、一次性验证码等）
 * @property signature 稳定去重签名，用于记录已消费或已关闭的条目
 */
data class ClipboardSuggestion(
    val preview: String,
    val fullText: String,
    val isSensitive: Boolean,
    val signature: String,
)

/**
 * 顶栏剪贴板建议胶囊的状态机（纯 JVM，不依赖 Android Framework）。
 *
 * 过滤空白文本、超时陈年剪贴板及已消费/已关闭的条目，并对超长文本做单遍折叠截断、
 * 对敏感内容强制脱敏，防止卡顿与密码泄露。
 */
class ClipboardSuggestionTracker(
    private val maxAgeMs: Long = DEFAULT_MAX_AGE_MS,
    private val maxPreviewChars: Int = DEFAULT_MAX_PREVIEW_CHARS,
) {
    private var lastConsumedSignature: String? = null
    private var lastDismissedSignature: String? = null

    /**
     * 评估一条剪贴板内容是否应展示粘贴胶囊。
     *
     * - 空白或仅含空白字符返回 `null`。
     * - 当 `timestampMs > 0L` 且 `nowMs - timestampMs > maxAgeMs` 时返回 `null`；
     *   当 `timestampMs <= 0L` 时仅按 [ClipboardSuggestion.signature] 对未消费/未关闭的新文本放行一次。
     */
    fun evaluate(
        rawText: String?,
        timestampMs: Long,
        nowMs: Long,
        isSensitive: Boolean,
    ): ClipboardSuggestion? {
        if (rawText.isNullOrBlank()) return null
        if (rawText.length > MAX_CLIPBOARD_CHARS) return null
        if (timestampMs > 0L && nowMs - timestampMs > maxAgeMs) return null

        val signature = computeSignature(rawText, timestampMs)
        if (signature == lastConsumedSignature || signature == lastDismissedSignature) return null

        val preview = buildPreview(rawText, isSensitive)
        return ClipboardSuggestion(
            preview = preview,
            fullText = rawText,
            isSensitive = isSensitive,
            signature = signature,
        )
    }

    /** 记录已粘贴，后续相同签名不再重复弹出。 */
    fun markConsumed(signature: String) {
        lastConsumedSignature = signature
    }

    /** 记录用户手动关闭或超时消失，后续相同签名不再重复弹出。 */
    fun markDismissed(signature: String) {
        lastDismissedSignature = signature
    }

    /** O(1) 签名：基于时间戳、长度与首尾各定长片段哈希，避免对大文本做整段 hashCode。 */
    private fun computeSignature(rawText: String, timestampMs: Long): String {
        val len = rawText.length
        val headEnd = minOf(len, SIGNATURE_EDGE_CHARS)
        var headHash = 0
        for (i in 0 until headEnd) {
            headHash = 31 * headHash + rawText[i].code
        }
        val tailStart = maxOf(0, len - SIGNATURE_EDGE_CHARS)
        var tailHash = 0
        for (i in tailStart until len) {
            tailHash = 31 * tailHash + rawText[i].code
        }
        return "$timestampMs:$len:$headHash:$tailHash"
    }

    private fun buildPreview(rawText: String, isSensitive: Boolean): String {
        if (isSensitive) return SENSITIVE_PREVIEW
        val limit = maxPreviewChars.coerceAtLeast(0)
        val sb = StringBuilder(minOf(rawText.length, limit))
        var pendingSpace = false
        var truncated = false
        for (i in 0 until rawText.length) {
            val ch = rawText[i]
            if (ch.isWhitespace()) {
                if (sb.isNotEmpty()) pendingSpace = true
            } else {
                if (pendingSpace) {
                    if (sb.length >= limit) {
                        truncated = true
                        break
                    }
                    sb.append(' ')
                    pendingSpace = false
                }
                if (sb.length >= limit) {
                    truncated = true
                    break
                }
                sb.append(ch)
            }
        }
        if (!truncated) return sb.toString()
        if (sb.isNotEmpty() && Character.isHighSurrogate(sb[sb.length - 1])) {
            sb.deleteCharAt(sb.length - 1)
        }
        sb.append('…')
        return sb.toString()
    }

    companion object {
        const val DEFAULT_MAX_AGE_MS = 60_000L
        const val DEFAULT_MAX_PREVIEW_CHARS = 28
        const val MAX_CLIPBOARD_CHARS = 32_768
        private const val SIGNATURE_EDGE_CHARS = 64
        const val SENSITIVE_PREVIEW = "••••"
    }
}
