package com.tigerime.android.ui.theme

import android.content.Context
import android.content.res.Configuration
import android.graphics.Color
import android.os.Build
import androidx.core.content.ContextCompat
import androidx.core.graphics.ColorUtils

data class KeyboardPalette(
    val isDark: Boolean,
    val keyboardBg: Int, val barBg: Int, val barDivider: Int, val hairlineDivider: Int,
    val keyAlphaBg: Int, val keyAlphaPressedBg: Int,
    val keyFuncBg: Int, val keyFuncPressedBg: Int,
    val keyAccentBg: Int, val keyAccentPressedBg: Int, val keyAccentText: Int,
    val keyComposingEnterBg: Int, val keyComposingEnterText: Int,
    val keyElevationShadow: Int, val keyTopRingHighlight: Int,
    val textPrimary: Int, val textSecondary: Int, val textHint: Int, val textDisabled: Int,
    val accentPrimary: Int, val accentSoft: Int,
    val statusOkFg: Int, val statusOkBg: Int,
    val enCapsuleBg: Int, val enCapsuleText: Int,
    val pyCapsuleBg: Int, val pyCapsuleText: Int,
    val candidateTop1Bg: Int, val candidatePressedBg: Int,
    val popupBg: Int, val popupBorder: Int, val popupShadow: Int,
)

object KeyboardTheme {
    fun isSystemDark(context: Context): Boolean =
        (context.resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) == Configuration.UI_MODE_NIGHT_YES

    fun supportsDynamicColor(): Boolean = Build.VERSION.SDK_INT >= Build.VERSION_CODES.S

    fun resolve(context: Context, themeMode: String): KeyboardPalette {
        val sysDark = isSystemDark(context)
        return when (themeMode) {
            "light" -> LIGHT
            "dark" -> DARK
            "oled" -> OLED_BLACK
            "dynamic" -> if (supportsDynamicColor()) resolveDynamic(context, sysDark) else if (sysDark) DARK else LIGHT
            else -> if (sysDark) DARK else LIGHT
        }
    }

    private fun hex(s: String): Int = Color.parseColor(s)

    val LIGHT = KeyboardPalette(
        isDark = false,
        keyboardBg = hex("#E7E9EF"), barBg = hex("#F1F3F7"), barDivider = hex("#14000000"), hairlineDivider = hex("#12000000"),
        keyAlphaBg = hex("#FFFFFF"), keyAlphaPressedBg = hex("#DCE0E9"),
        keyFuncBg = hex("#D5DAE4"), keyFuncPressedBg = hex("#C2C8D6"),
        keyAccentBg = hex("#C96A0A"), keyAccentPressedBg = hex("#A85706"), keyAccentText = hex("#FFFFFF"),
        keyComposingEnterBg = hex("#DCE0E9"), keyComposingEnterText = hex("#3E424D"),
        keyElevationShadow = hex("#22000000"), keyTopRingHighlight = hex("#00000000"),
        textPrimary = hex("#17191E"), textSecondary = hex("#4D525E"), textHint = hex("#6B7180"), textDisabled = hex("#9AA0AE"),
        accentPrimary = hex("#B85F06"), accentSoft = hex("#1FC96A0A"),
        statusOkFg = hex("#0D7A52"), statusOkBg = hex("#1C0D7A52"),
        enCapsuleBg = hex("#1C0369A1"), enCapsuleText = hex("#0369A1"),
        pyCapsuleBg = hex("#22C96A0A"), pyCapsuleText = hex("#9A4E04"),
        candidateTop1Bg = hex("#1EC96A0A"), candidatePressedBg = hex("#14000000"),
        popupBg = hex("#FFFFFF"), popupBorder = hex("#17000000"), popupShadow = hex("#2E000000"),
    )

    val DARK = KeyboardPalette(
        isDark = true,
        keyboardBg = hex("#15171C"), barBg = hex("#1B1E24"), barDivider = hex("#282C35"), hairlineDivider = hex("#262A33"),
        keyAlphaBg = hex("#2A2E37"), keyAlphaPressedBg = hex("#3B404C"),
        keyFuncBg = hex("#20232B"), keyFuncPressedBg = hex("#313641"),
        keyAccentBg = hex("#DF9230"), keyAccentPressedBg = hex("#C57D20"), keyAccentText = hex("#15171C"),
        keyComposingEnterBg = hex("#2F343F"), keyComposingEnterText = hex("#D5D8E0"),
        keyElevationShadow = hex("#00000000"), keyTopRingHighlight = hex("#14FFFFFF"),
        textPrimary = hex("#F1F3F7"), textSecondary = hex("#A4AAB8"), textHint = hex("#7D8494"), textDisabled = hex("#525866"),
        accentPrimary = hex("#ECA548"), accentSoft = hex("#29DF9230"),
        statusOkFg = hex("#47C998"), statusOkBg = hex("#2447C998"),
        enCapsuleBg = hex("#2638BDF8"), enCapsuleText = hex("#87D5FA"),
        pyCapsuleBg = hex("#29DF9230"), pyCapsuleText = hex("#F4BE6F"),
        candidateTop1Bg = hex("#28DF9230"), candidatePressedBg = hex("#1AFFFFFF"),
        popupBg = hex("#343944"), popupBorder = hex("#1FFFFFFF"), popupShadow = hex("#66000000"),
    )

    val OLED_BLACK = DARK.copy(
        keyboardBg = hex("#000000"), barBg = hex("#08090C"), barDivider = hex("#1C1F26"), hairlineDivider = hex("#1B1E24"),
        keyAlphaBg = hex("#1A1D23"), keyAlphaPressedBg = hex("#2C313B"),
        keyFuncBg = hex("#111318"), keyFuncPressedBg = hex("#232730"),
        keyTopRingHighlight = hex("#17FFFFFF"), popupBg = hex("#242830"),
    )

    private fun resolveDynamic(context: Context, isDark: Boolean): KeyboardPalette {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S) return if (isDark) DARK else LIGHT
        val c = { resId: Int -> ContextCompat.getColor(context, resId) }
        return if (!isDark) {
            val accent = c(android.R.color.system_accent1_600)
            val tertiary = c(android.R.color.system_accent3_700)
            LIGHT.copy(
                keyboardBg = c(android.R.color.system_neutral1_100), barBg = c(android.R.color.system_neutral1_50),
                keyAlphaBg = c(android.R.color.system_neutral1_0), keyAlphaPressedBg = c(android.R.color.system_neutral1_200),
                keyFuncBg = ColorUtils.blendARGB(c(android.R.color.system_neutral1_200), c(android.R.color.system_accent2_100), 0.35f),
                keyFuncPressedBg = c(android.R.color.system_neutral1_300),
                keyAccentBg = accent, keyAccentPressedBg = c(android.R.color.system_accent1_700), keyAccentText = Color.WHITE,
                keyComposingEnterBg = c(android.R.color.system_accent2_100), keyComposingEnterText = c(android.R.color.system_neutral1_800),
                textPrimary = c(android.R.color.system_neutral1_900), textSecondary = c(android.R.color.system_neutral2_700),
                textHint = c(android.R.color.system_neutral2_500), textDisabled = c(android.R.color.system_neutral2_300),
                accentPrimary = accent, accentSoft = ColorUtils.setAlphaComponent(accent, 0x22),
                enCapsuleBg = ColorUtils.setAlphaComponent(tertiary, 0x20), enCapsuleText = tertiary,
                pyCapsuleBg = ColorUtils.setAlphaComponent(accent, 0x24), pyCapsuleText = c(android.R.color.system_accent1_800),
                candidateTop1Bg = ColorUtils.setAlphaComponent(c(android.R.color.system_accent1_100), 0xCC),
                popupBg = c(android.R.color.system_neutral1_0),
            )
        } else {
            val accent = c(android.R.color.system_accent1_300)
            val tertiary = c(android.R.color.system_accent3_200)
            DARK.copy(
                keyboardBg = c(android.R.color.system_neutral1_900),
                barBg = ColorUtils.blendARGB(c(android.R.color.system_neutral1_900), c(android.R.color.system_neutral1_800), 0.55f),
                barDivider = c(android.R.color.system_neutral1_800), hairlineDivider = c(android.R.color.system_neutral1_800),
                keyAlphaBg = c(android.R.color.system_neutral1_800), keyAlphaPressedBg = c(android.R.color.system_neutral1_700),
                keyFuncBg = ColorUtils.blendARGB(c(android.R.color.system_neutral1_900), c(android.R.color.system_neutral2_800), 0.65f),
                keyFuncPressedBg = c(android.R.color.system_neutral2_700),
                keyAccentBg = accent, keyAccentPressedBg = c(android.R.color.system_accent1_400), keyAccentText = c(android.R.color.system_accent1_900),
                keyComposingEnterBg = c(android.R.color.system_neutral2_800), keyComposingEnterText = c(android.R.color.system_neutral1_100),
                textPrimary = c(android.R.color.system_neutral1_50), textSecondary = c(android.R.color.system_neutral2_200),
                textHint = c(android.R.color.system_neutral2_400), textDisabled = c(android.R.color.system_neutral2_600),
                accentPrimary = c(android.R.color.system_accent1_200), accentSoft = ColorUtils.setAlphaComponent(accent, 0x2A),
                enCapsuleBg = ColorUtils.setAlphaComponent(tertiary, 0x26), enCapsuleText = tertiary,
                pyCapsuleBg = ColorUtils.setAlphaComponent(accent, 0x2A), pyCapsuleText = c(android.R.color.system_accent1_200),
                candidateTop1Bg = ColorUtils.setAlphaComponent(accent, 0x28),
                popupBg = c(android.R.color.system_neutral1_700),
            )
        }
    }
}
