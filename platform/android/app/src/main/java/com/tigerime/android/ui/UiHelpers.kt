package com.tigerime.android.ui

import android.content.Context
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.Drawable
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.StateListDrawable
import android.os.Build
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.view.HapticFeedbackConstants
import android.view.View
import android.view.Window
import androidx.appcompat.app.AppCompatActivity
import androidx.core.graphics.ColorUtils
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import kotlin.math.max
import kotlin.math.roundToInt

val mediumSans: Typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)

fun Context.dp(v: Float): Int = (v * resources.displayMetrics.density + 0.5f).toInt()
fun View.dp(v: Float): Int = (v * resources.displayMetrics.density + 0.5f).toInt()
fun Context.hairlinePx(): Int = max(1, (0.5f * resources.displayMetrics.density).roundToInt())

fun roundedBox(
    fill: Int,
    radiusPx: Int,
    strokeColor: Int = Color.TRANSPARENT,
    strokePx: Int = 1,
): GradientDrawable = GradientDrawable().apply {
    shape = GradientDrawable.RECTANGLE
    cornerRadius = radiusPx.toFloat()
    setColor(fill)
    if (strokeColor != Color.TRANSPARENT && strokeColor != 0) setStroke(max(1, strokePx), strokeColor)
}

fun pressableBox(
    fill: Int,
    pressedOverlayOrFill: Int,
    radiusPx: Int,
    strokeColor: Int = Color.TRANSPARENT,
    strokePx: Int = 1,
    overlayPressed: Boolean = false,
): Drawable {
    val pressedFill = if (!overlayPressed || fill == Color.TRANSPARENT) pressedOverlayOrFill
    else ColorUtils.compositeColors(pressedOverlayOrFill, fill)
    return StateListDrawable().apply {
        addState(intArrayOf(android.R.attr.state_pressed), roundedBox(pressedFill, radiusPx, strokeColor, strokePx))
        addState(intArrayOf(), roundedBox(fill, radiusPx, strokeColor, strokePx))
    }
}

fun resolveVibrator(context: Context): Vibrator? =
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) context.getSystemService(VibratorManager::class.java)?.defaultVibrator
    else @Suppress("DEPRECATION") context.getSystemService(Vibrator::class.java)

fun performImeHaptic(view: View, strength: Int, tick: Boolean = false, vibrator: Vibrator? = null) {
    if (strength <= 0) return
    val vib = vibrator ?: resolveVibrator(view.context)
    val canPredef = Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q && vib?.hasVibrator() == true
    val effect = when {
        tick -> if (strength == 2) -1 else VibrationEffect.EFFECT_TICK
        strength == 1 -> VibrationEffect.EFFECT_TICK
        strength == 3 -> VibrationEffect.EFFECT_CLICK
        else -> -1
    }
    if (effect != -1 && canPredef) {
        vib!!.vibrate(VibrationEffect.createPredefined(effect))
    } else {
        val fb = if (tick || strength == 1) HapticFeedbackConstants.CLOCK_TICK else HapticFeedbackConstants.KEYBOARD_TAP
        view.performHapticFeedback(fb, HapticFeedbackConstants.FLAG_IGNORE_VIEW_SETTING)
    }
}

fun Window.configureSystemBars(isDark: Boolean, includeStatusBar: Boolean = true, anchor: View = decorView) {
    WindowCompat.setDecorFitsSystemWindows(this, false)
    if (includeStatusBar) @Suppress("DEPRECATION") { statusBarColor = Color.TRANSPARENT }
    @Suppress("DEPRECATION") { navigationBarColor = Color.TRANSPARENT }
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) isNavigationBarContrastEnforced = false
    WindowCompat.getInsetsController(this, anchor).apply {
        if (includeStatusBar) isAppearanceLightStatusBars = !isDark
        isAppearanceLightNavigationBars = !isDark
    }
}

fun AppCompatActivity.configureEdgeToEdgeBars(isDark: Boolean) = window.configureSystemBars(isDark)

fun View.applySystemAndImeInsets(padLeft: Int = 0, padTop: Int = 0, padRight: Int = 0, padBottom: Int = 0) {
    ViewCompat.setOnApplyWindowInsetsListener(this) { view, insets ->
        val b = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.ime())
        view.setPadding(b.left + padLeft, b.top + padTop, b.right + padRight, b.bottom + padBottom)
        insets
    }
}
