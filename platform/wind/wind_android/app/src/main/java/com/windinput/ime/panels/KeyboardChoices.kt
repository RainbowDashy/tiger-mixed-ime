package com.windinput.ime.panels

import com.windinput.ime.core.SchemaEntry

/**
 * 「键盘选择」面板的格子列表（纯逻辑，不碰 View，JVM 单测覆盖）。
 *
 * 每个启用的方案一格（方框字徽章 + 标签），英文方案排在中文方案之后；
 * 再加「英文直输」（字母直出、无候选）与最后的「键盘管理」。
 */
object KeyboardChoices {

    const val ENGLISH_SCHEMA_ID = "english"

    sealed class Action {
        /** 切到第 [index] 个方案（[SchemaEntry.index]） */
        data class Schema(val index: Int) : Action()

        /** 英文直输：走引擎的英文命令（字母直出、无候选），不按方案下标切 */
        data object English : Action()

        /** 打开设置里的「方案」页 */
        data object Manage : Action()
    }

    /**
     * @param badge 方框字徽章（null = 用矢量图标，只有「键盘管理」）
     * @param selected 当前所在的方案（高亮）
     */
    data class Choice(val badge: String?, val label: String, val selected: Boolean, val action: Action)

    const val DIRECT_ENGLISH_BADGE = "A"
    const val DIRECT_ENGLISH_LABEL = "英文直输"
    const val MANAGE_LABEL = "键盘管理"

    fun menuLabelOf(s: SchemaEntry): String = displayName(s.id, s.name)

    fun labelOf(id: String, name: String): String = when (typeOf(id)) {
        Type.PINYIN -> "全键盘拼音"
        Type.SHUANGPIN -> "双拼键盘"
        Type.ENGLISH -> displayName(id, name)
        Type.WUBI -> displayName(id, name) + "键盘"
        Type.OTHER -> displayName(id, name)
    }

    fun badgeOf(id: String, name: String): String = when (typeOf(id)) {
        Type.PINYIN -> "拼"
        Type.SHUANGPIN -> "双"
        Type.ENGLISH -> "英"
        Type.WUBI, Type.OTHER -> displayName(id, name).take(1)
    }

    /**
     * 格子列表：中文方案按方案列表的顺序 → 英文方案 → 英文直输 → 键盘管理。
     */
    fun build(
        schemas: List<SchemaEntry>,
        chineseMode: Boolean,
    ): List<Choice> {
        val out = mutableListOf<Choice>()
        val ordered = schemas.filter { it.id != ENGLISH_SCHEMA_ID } + schemas.filter { it.id == ENGLISH_SCHEMA_ID }
        for (s in ordered) {
            val selected = chineseMode && s.active
            out += Choice(badgeOf(s.id, s.name), labelOf(s.id, s.name), selected, Action.Schema(s.index))
        }
        out += Choice(DIRECT_ENGLISH_BADGE, DIRECT_ENGLISH_LABEL, !chineseMode, Action.English)
        out += Choice(null, MANAGE_LABEL, false, Action.Manage)
        return out
    }

    private enum class Type { PINYIN, SHUANGPIN, ENGLISH, WUBI, OTHER }

    private fun typeOf(id: String): Type = when {
        id == "pinyin" -> Type.PINYIN
        id == "shuangpin" -> Type.SHUANGPIN
        id == ENGLISH_SCHEMA_ID -> Type.ENGLISH
        id.startsWith("wubi") -> Type.WUBI
        else -> Type.OTHER
    }

    private fun displayName(id: String, name: String) = name.ifEmpty { id }
}
