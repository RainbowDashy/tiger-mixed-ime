package com.windinput.ime.keyboard

import android.content.Context
import android.content.res.Configuration

/**
 * 键盘域调色板：所有自绘视图与面板的颜色只从这里取。
 *
 * 内置浅 / 深两套语义配色，按设置项 `ui.android.theme`（`light` / `dark` / 跟随系统）切换。
 */
data class Palette(
    val background: Int,
    val surface: Int,
    val key: Int,
    val keySpecial: Int,
    val keyPressed: Int,
    val text: Int,
    val hint: Int,
    val accent: Int,
    val onAccent: Int,
    val accentSoft: Int,
    val accentText: Int,
    val preedit: Int,
    val separator: Int,
    val icon: Int,
    val border: Int,
    val keyText: Int = text,
    val keySpecialText: Int = text,
    val keyHint: Int = hint,
    val keyAccent: Int = accent,
    val keyBorder: Int = 0,
    val keyShadow: Int = 0,
    val barBackground: Int = background,
    val candidateText: Int = text,
    val candidateSelected: Int = accentText,
    val candidateComment: Int = hint,
    val popupBackground: Int = key,
    val popupBorder: Int = border,
    val popupText: Int = text,
    val popupSelected: Int = accentSoft,
    val popupShadow: Int = 0x29000000,
    val panelBackground: Int = surface,
) {
    companion object {
        val light = Palette(
            background = 0xFFE0E3E9.toInt(),
            surface = 0xFFE9ECF1.toInt(),
            key = 0xFFFFFFFF.toInt(),
            keySpecial = 0xFFC9CFD9.toInt(),
            keyPressed = 0xFFBAC2CF.toInt(),
            text = 0xFF1A1D24.toInt(),
            hint = 0xFF8A91A0.toInt(),
            accent = 0xFF2F6FEB.toInt(),
            onAccent = 0xFFFFFFFF.toInt(),
            accentSoft = 0x1A2F6FEB.toInt(),
            accentText = 0xFF2563EB.toInt(),
            preedit = 0xFF5A6072.toInt(),
            separator = 0xFFCBD0D9.toInt(),
            icon = 0xFF4A5163.toInt(),
            border = 0xFFE2E5EB.toInt(),
            popupBorder = 0xFFD1D6E0.toInt(),
            popupShadow = 0x29000000,
        )

        val dark = Palette(
            background = 0xFF12151C.toInt(),
            surface = 0xFF1B1F2A.toInt(),
            key = 0xFF2E3442.toInt(),
            keySpecial = 0xFF232833.toInt(),
            keyPressed = 0xFF444C5E.toInt(),
            text = 0xFFF2F3F7.toInt(),
            hint = 0xFF8F97A8.toInt(),
            accent = 0xFF3A74E2.toInt(),
            onAccent = 0xFFFFFFFF.toInt(),
            accentSoft = 0x3360A5FA.toInt(),
            accentText = 0xFF7AB0FF.toInt(),
            preedit = 0xFF9AA3B4.toInt(),
            separator = 0xFF2A3040.toInt(),
            icon = 0xFFB4BBC9.toInt(),
            border = 0xFF3A4152.toInt(),
            popupBackground = 0xFF3A4254.toInt(),
            popupBorder = 0xFF4D576E.toInt(),
            popupShadow = 0x73000000,
        )

        @Volatile
        private var applied: Palette? = null

        val current: Palette get() = applied ?: light

        fun apply(context: Context, mode: String): Palette =
            resolve(context, mode).also { applied = it }

        fun resolve(context: Context, mode: String): Palette = when (mode) {
            "light" -> light
            "dark" -> dark
            else -> {
                val uiMode = android.content.res.Resources.getSystem().configuration.uiMode
                    .takeIf { it and Configuration.UI_MODE_NIGHT_MASK != Configuration.UI_MODE_NIGHT_UNDEFINED }
                    ?: context.resources.configuration.uiMode
                val night = uiMode and Configuration.UI_MODE_NIGHT_MASK == Configuration.UI_MODE_NIGHT_YES
                if (night) dark else light
            }
        }
    }
}
