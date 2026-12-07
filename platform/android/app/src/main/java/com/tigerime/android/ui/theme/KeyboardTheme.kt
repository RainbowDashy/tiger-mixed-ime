package com.tigerime.android.ui.theme

import android.content.Context
import android.content.res.Configuration
import android.graphics.Color
import android.os.Build
import androidx.core.content.ContextCompat
import androidx.core.graphics.ColorUtils

data class KeyboardPalette(
    val isDark: Boolean,
    val isOled: Boolean,
    val keyboardBg: Int,
    val barBg: Int,
    val barDivider: Int,
    val hairlineDivider: Int,
    val keyAlphaBg: Int,
    val keyAlphaPressedBg: Int,
    val keyFuncBg: Int,
    val keyFuncPressedBg: Int,
    val keyAccentBg: Int,
    val keyAccentPressedBg: Int,
    val keyAccentText: Int,
    val keyComposingEnterBg: Int,
    val keyComposingEnterText: Int,
    val keyElevationShadow: Int,
    val keyTopRingHighlight: Int,
    val textPrimary: Int,
    val textSecondary: Int,
    val textHint: Int,
    val textDisabled: Int,
    val accentPrimary: Int,
    val accentSoft: Int,
    val statusOkFg: Int,
    val statusOkBg: Int,
    val enCapsuleBg: Int,
    val enCapsuleText: Int,
    val pyCapsuleBg: Int,
    val pyCapsuleText: Int,
    val candidateTop1Bg: Int,
    val candidatePressedBg: Int,
    val popupBg: Int,
    val popupBorder: Int,
    val popupShadow: Int,
)

object KeyboardTheme {

    fun isSystemDark(context: Context): Boolean {
        val nightMask = context.resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK
        return nightMask == Configuration.UI_MODE_NIGHT_YES
    }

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

    // Light Slate + Tiger Amber (OKLCH H≈255° cool-slate neutrals, H≈58° warm tiger amber)
    val LIGHT = KeyboardPalette(
        isDark = false,
        isOled = false,
        keyboardBg = Color.parseColor("#E7E9EF"),          // oklch(0.932 0.008 260)
        barBg = Color.parseColor("#F1F3F7"),               // oklch(0.962 0.006 260)
        barDivider = Color.parseColor("#14000000"),        // 8% alpha black — recedes naturally
        hairlineDivider = Color.parseColor("#12000000"),   // 7% alpha black hairline
        keyAlphaBg = Color.parseColor("#FFFFFF"),          // oklch(1.000 0 0)
        keyAlphaPressedBg = Color.parseColor("#DCE0E9"),   // oklch(0.902 0.011 260)
        keyFuncBg = Color.parseColor("#D5DAE4"),           // oklch(0.883 0.013 260)
        keyFuncPressedBg = Color.parseColor("#C2C8D6"),    // oklch(0.831 0.017 260)
        keyAccentBg = Color.parseColor("#C96A0A"),         // oklch(0.618 0.148 58) — unified H≈58°
        keyAccentPressedBg = Color.parseColor("#A85706"),  // oklch(0.542 0.132 58)
        keyAccentText = Color.parseColor("#FFFFFF"),
        keyComposingEnterBg = Color.parseColor("#DCE0E9"),
        keyComposingEnterText = Color.parseColor("#3E424D"),
        keyElevationShadow = Color.parseColor("#22000000"),
        keyTopRingHighlight = Color.parseColor("#00000000"),
        textPrimary = Color.parseColor("#17191E"),         // oklch(0.214 0.009 260) — >13:1 contrast
        textSecondary = Color.parseColor("#4D525E"),       // oklch(0.435 0.016 260) — >6.5:1 contrast
        textHint = Color.parseColor("#6B7180"),            // oklch(0.548 0.018 260) — AA compliant on keycap
        textDisabled = Color.parseColor("#9AA0AE"),        // dedicated muted token, never opacity
        accentPrimary = Color.parseColor("#B85F06"),       // oklch(0.578 0.141 58) — 4.6:1 on light bar
        accentSoft = Color.parseColor("#1FC96A0A"),
        statusOkFg = Color.parseColor("#0D7A52"),          // distinct jade confirmation hue (H≈162°)
        statusOkBg = Color.parseColor("#1C0D7A52"),
        enCapsuleBg = Color.parseColor("#1C0369A1"),
        enCapsuleText = Color.parseColor("#0369A1"),
        pyCapsuleBg = Color.parseColor("#22C96A0A"),
        pyCapsuleText = Color.parseColor("#9A4E04"),
        candidateTop1Bg = Color.parseColor("#1EC96A0A"),
        candidatePressedBg = Color.parseColor("#14000000"),
        popupBg = Color.parseColor("#FFFFFF"),
        popupBorder = Color.parseColor("#17000000"),       // 9% alpha border + ambient shadow
        popupShadow = Color.parseColor("#2E000000"),
    )

    // Dark Graphite + Desaturated Amber (layered dark surfaces; top keys lightest; solid borders)
    val DARK = KeyboardPalette(
        isDark = true,
        isOled = false,
        keyboardBg = Color.parseColor("#15171C"),          // oklch(0.205 0.009 262)
        barBg = Color.parseColor("#1B1E24"),               // oklch(0.236 0.010 262)
        barDivider = Color.parseColor("#282C35"),          // solid quiet dark border (no white glow)
        hairlineDivider = Color.parseColor("#262A33"),
        keyAlphaBg = Color.parseColor("#2A2E37"),          // oklch(0.302 0.013 262)
        keyAlphaPressedBg = Color.parseColor("#3B404C"),   // oklch(0.372 0.016 262)
        keyFuncBg = Color.parseColor("#20232B"),           // oklch(0.256 0.011 262)
        keyFuncPressedBg = Color.parseColor("#313641"),
        keyAccentBg = Color.parseColor("#DF9230"),         // oklch(0.728 0.136 62) — desaturated 22%
        keyAccentPressedBg = Color.parseColor("#C57D20"),
        keyAccentText = Color.parseColor("#15171C"),
        keyComposingEnterBg = Color.parseColor("#2F343F"),
        keyComposingEnterText = Color.parseColor("#D5D8E0"),
        keyElevationShadow = Color.parseColor("#00000000"), // dark mode flattens shadows to subtle ring
        keyTopRingHighlight = Color.parseColor("#14FFFFFF"), // 8% white top edge ring
        textPrimary = Color.parseColor("#F1F3F7"),         // oklch(0.962 0.006 262)
        textSecondary = Color.parseColor("#A4AAB8"),       // oklch(0.738 0.016 262)
        textHint = Color.parseColor("#7D8494"),            // oklch(0.612 0.019 262)
        textDisabled = Color.parseColor("#525866"),
        accentPrimary = Color.parseColor("#ECA548"),       // oklch(0.778 0.128 64)
        accentSoft = Color.parseColor("#29DF9230"),
        statusOkFg = Color.parseColor("#47C998"),
        statusOkBg = Color.parseColor("#2447C998"),
        enCapsuleBg = Color.parseColor("#2638BDF8"),
        enCapsuleText = Color.parseColor("#87D5FA"),
        pyCapsuleBg = Color.parseColor("#29DF9230"),
        pyCapsuleText = Color.parseColor("#F4BE6F"),
        candidateTop1Bg = Color.parseColor("#28DF9230"),
        candidatePressedBg = Color.parseColor("#1AFFFFFF"),
        popupBg = Color.parseColor("#343944"),
        popupBorder = Color.parseColor("#1FFFFFFF"),       // 12% white ring
        popupShadow = Color.parseColor("#66000000"),
    )

    // Pure OLED Black — zero backlight bleed on AMOLED screens, crisp subtle key rings
    val OLED_BLACK = DARK.copy(
        isOled = true,
        keyboardBg = Color.parseColor("#000000"),
        barBg = Color.parseColor("#08090C"),
        barDivider = Color.parseColor("#1C1F26"),
        hairlineDivider = Color.parseColor("#1B1E24"),
        keyAlphaBg = Color.parseColor("#1A1D23"),
        keyAlphaPressedBg = Color.parseColor("#2C313B"),
        keyFuncBg = Color.parseColor("#111318"),
        keyFuncPressedBg = Color.parseColor("#232730"),
        keyTopRingHighlight = Color.parseColor("#17FFFFFF"),
        popupBg = Color.parseColor("#242830"),
    )

    private fun resolveDynamic(context: Context, isDark: Boolean): KeyboardPalette {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S) {
            return if (isDark) DARK else LIGHT
        }
        val c = { resId: Int -> ContextCompat.getColor(context, resId) }
        return if (!isDark) {
            val accent = c(android.R.color.system_accent1_600)
            val accentPressed = c(android.R.color.system_accent1_700)
            val accentContainer = c(android.R.color.system_accent1_100)
            val onAccentContainer = c(android.R.color.system_accent1_800)
            val tertiary = c(android.R.color.system_accent3_700)
            LIGHT.copy(
                keyboardBg = c(android.R.color.system_neutral1_100),
                barBg = c(android.R.color.system_neutral1_50),
                keyAlphaBg = c(android.R.color.system_neutral1_0),
                keyAlphaPressedBg = c(android.R.color.system_neutral1_200),
                keyFuncBg = ColorUtils.blendARGB(
                    c(android.R.color.system_neutral1_200),
                    c(android.R.color.system_accent2_100),
                    0.35f,
                ),
                keyFuncPressedBg = c(android.R.color.system_neutral1_300),
                keyAccentBg = accent,
                keyAccentPressedBg = accentPressed,
                keyAccentText = Color.WHITE,
                keyComposingEnterBg = c(android.R.color.system_accent2_100),
                keyComposingEnterText = c(android.R.color.system_neutral1_800),
                textPrimary = c(android.R.color.system_neutral1_900),
                textSecondary = c(android.R.color.system_neutral2_700),
                textHint = c(android.R.color.system_neutral2_500),
                textDisabled = c(android.R.color.system_neutral2_300),
                accentPrimary = accent,
                accentSoft = ColorUtils.setAlphaComponent(accent, 0x22),
                enCapsuleBg = ColorUtils.setAlphaComponent(tertiary, 0x20),
                enCapsuleText = tertiary,
                pyCapsuleBg = ColorUtils.setAlphaComponent(accent, 0x24),
                pyCapsuleText = onAccentContainer,
                candidateTop1Bg = ColorUtils.setAlphaComponent(accentContainer, 0xCC),
                popupBg = c(android.R.color.system_neutral1_0),
            )
        } else {
            val accent = c(android.R.color.system_accent1_300)
            val accentPressed = c(android.R.color.system_accent1_400)
            val onAccent = c(android.R.color.system_accent1_900)
            val tertiary = c(android.R.color.system_accent3_200)
            DARK.copy(
                keyboardBg = c(android.R.color.system_neutral1_900),
                barBg = ColorUtils.blendARGB(
                    c(android.R.color.system_neutral1_900),
                    c(android.R.color.system_neutral1_800),
                    0.55f,
                ),
                barDivider = c(android.R.color.system_neutral1_800),
                hairlineDivider = c(android.R.color.system_neutral1_800),
                keyAlphaBg = c(android.R.color.system_neutral1_800),
                keyAlphaPressedBg = c(android.R.color.system_neutral1_700),
                keyFuncBg = ColorUtils.blendARGB(
                    c(android.R.color.system_neutral1_900),
                    c(android.R.color.system_neutral2_800),
                    0.65f,
                ),
                keyFuncPressedBg = c(android.R.color.system_neutral2_700),
                keyAccentBg = accent,
                keyAccentPressedBg = accentPressed,
                keyAccentText = onAccent,
                keyComposingEnterBg = c(android.R.color.system_neutral2_800),
                keyComposingEnterText = c(android.R.color.system_neutral1_100),
                textPrimary = c(android.R.color.system_neutral1_50),
                textSecondary = c(android.R.color.system_neutral2_200),
                textHint = c(android.R.color.system_neutral2_400),
                textDisabled = c(android.R.color.system_neutral2_600),
                accentPrimary = c(android.R.color.system_accent1_200),
                accentSoft = ColorUtils.setAlphaComponent(accent, 0x2A),
                enCapsuleBg = ColorUtils.setAlphaComponent(tertiary, 0x26),
                enCapsuleText = tertiary,
                pyCapsuleBg = ColorUtils.setAlphaComponent(accent, 0x2A),
                pyCapsuleText = c(android.R.color.system_accent1_200),
                candidateTop1Bg = ColorUtils.setAlphaComponent(accent, 0x28),
                popupBg = c(android.R.color.system_neutral1_700),
            )
        }
    }
}
