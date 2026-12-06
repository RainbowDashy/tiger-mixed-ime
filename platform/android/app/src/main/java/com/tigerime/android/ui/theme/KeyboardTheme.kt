package com.tigerime.android.ui.theme

import android.content.Context
import android.content.res.Configuration
import android.graphics.Color

data class KeyboardPalette(
    val isDark: Boolean,
    val keyboardBg: Int,
    val barBg: Int,
    val barDivider: Int,
    val keyAlphaBg: Int,
    val keyAlphaPressedBg: Int,
    val keyFuncBg: Int,
    val keyFuncPressedBg: Int,
    val keyAccentBg: Int,
    val keyAccentPressedBg: Int,
    val keyAccentText: Int,
    val keyShadow: Int,
    val textPrimary: Int,
    val textSecondary: Int,
    val textHint: Int,
    val accentAmber: Int,
    val accentAmberSoft: Int,
    val enCapsuleBg: Int,
    val enCapsuleText: Int,
    val pyCapsuleBg: Int,
    val pyCapsuleText: Int,
    val candidateTop1Bg: Int,
    val popupBg: Int,
    val popupBorder: Int,
)

object KeyboardTheme {
    fun resolve(context: Context, themeMode: String): KeyboardPalette {
        val nightMask = context.resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK
        val isDark = when (themeMode) {
            "dark" -> true
            "light" -> false
            else -> nightMask == Configuration.UI_MODE_NIGHT_YES
        }
        return if (isDark) DARK else LIGHT
    }

    private val DARK = KeyboardPalette(
        isDark = true,
        keyboardBg = Color.parseColor("#141518"),
        barBg = Color.parseColor("#1B1C20"),
        barDivider = Color.parseColor("#2A2C32"),
        keyAlphaBg = Color.parseColor("#2B2D33"),
        keyAlphaPressedBg = Color.parseColor("#3E414A"),
        keyFuncBg = Color.parseColor("#202227"),
        keyFuncPressedBg = Color.parseColor("#32353D"),
        keyAccentBg = Color.parseColor("#F59E0B"),
        keyAccentPressedBg = Color.parseColor("#D97706"),
        keyAccentText = Color.parseColor("#141518"),
        keyShadow = Color.parseColor("#66000000"),
        textPrimary = Color.parseColor("#F4F4F6"),
        textSecondary = Color.parseColor("#A1A5B0"),
        textHint = Color.parseColor("#767A85"),
        accentAmber = Color.parseColor("#FBBF24"),
        accentAmberSoft = Color.parseColor("#33F59E0B"),
        enCapsuleBg = Color.parseColor("#2638BDF8"),
        enCapsuleText = Color.parseColor("#7DD3FC"),
        pyCapsuleBg = Color.parseColor("#2EF59E0B"),
        pyCapsuleText = Color.parseColor("#FCD34D"),
        candidateTop1Bg = Color.parseColor("#2CF59E0B"),
        popupBg = Color.parseColor("#353841"),
        popupBorder = Color.parseColor("#4B4F5C"),
    )

    private val LIGHT = KeyboardPalette(
        isDark = false,
        keyboardBg = Color.parseColor("#E6E8EC"),
        barBg = Color.parseColor("#F2F3F6"),
        barDivider = Color.parseColor("#D8DCE3"),
        keyAlphaBg = Color.parseColor("#FFFFFF"),
        keyAlphaPressedBg = Color.parseColor("#D9DDE5"),
        keyFuncBg = Color.parseColor("#D5D9E1"),
        keyFuncPressedBg = Color.parseColor("#BFC5D0"),
        keyAccentBg = Color.parseColor("#EA580C"),
        keyAccentPressedBg = Color.parseColor("#C2410C"),
        keyAccentText = Color.parseColor("#FFFFFF"),
        keyShadow = Color.parseColor("#24000000"),
        textPrimary = Color.parseColor("#18181B"),
        textSecondary = Color.parseColor("#52525B"),
        textHint = Color.parseColor("#7E828E"),
        accentAmber = Color.parseColor("#D97706"),
        accentAmberSoft = Color.parseColor("#22D97706"),
        enCapsuleBg = Color.parseColor("#200284C7"),
        enCapsuleText = Color.parseColor("#0369A1"),
        pyCapsuleBg = Color.parseColor("#24D97706"),
        pyCapsuleText = Color.parseColor("#B45309"),
        candidateTop1Bg = Color.parseColor("#22EA580C"),
        popupBg = Color.parseColor("#FFFFFF"),
        popupBorder = Color.parseColor("#CBD0DA"),
    )
}
