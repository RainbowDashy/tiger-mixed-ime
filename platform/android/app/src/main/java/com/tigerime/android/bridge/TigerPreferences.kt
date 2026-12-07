package com.tigerime.android.bridge

import android.content.Context
import android.content.SharedPreferences

class TigerPreferences(context: Context) {
    private val prefs: SharedPreferences = context
        .createDeviceProtectedStorageContext()
        .getSharedPreferences("tiger_ui_prefs", Context.MODE_PRIVATE)

    private fun getInt(key: String, def: Int, min: Int, max: Int): Int = prefs.getInt(key, def).coerceIn(min, max)
    private fun putInt(key: String, v: Int, min: Int, max: Int) = prefs.edit().putInt(key, v.coerceIn(min, max)).apply()
    private fun putBool(key: String, v: Boolean) = prefs.edit().putBoolean(key, v).apply()

    var hapticStrength: Int
        get() = getInt("haptic_strength", 2, 0, 3)
        set(v) = putInt("haptic_strength", v, 0, 3)

    var keyPopupEnabled: Boolean
        get() = prefs.getBoolean("key_popup_enabled", true)
        set(v) = putBool("key_popup_enabled", v)

    var soundOnKeypress: Boolean
        get() = prefs.getBoolean("sound_on_keypress", false)
        set(v) = putBool("sound_on_keypress", v)

    var showNumberRow: Boolean
        get() = prefs.getBoolean("show_number_row", false)
        set(v) = putBool("show_number_row", v)

    var keyboardHeightDp: Int
        get() = getInt("keyboard_height_dp", 224, 185, 300)
        set(v) = putInt("keyboard_height_dp", v, 185, 300)

    var bottomOffsetDp: Int
        get() = getInt("bottom_offset_dp", 4, 0, 36)
        set(v) = putInt("bottom_offset_dp", v, 0, 36)

    var longPressDelayMs: Int
        get() = getInt("long_press_delay_ms", 260, 180, 480)
        set(v) = putInt("long_press_delay_ms", v, 180, 480)

    var oneHandedMode: String
        get() = prefs.getString("one_handed_mode", "off") ?: "off"
        set(v) = prefs.edit().putString("one_handed_mode", if (v == "left" || v == "right") v else "off").apply()

    var inlineComposingText: Boolean
        get() = prefs.getBoolean("inline_composing_text", false)
        set(v) = putBool("inline_composing_text", v)

    var themeMode: String
        get() = prefs.getString("theme_mode", "system") ?: "system"
        set(v) = prefs.edit().putString("theme_mode", v).apply()

    var mobileDefaultsInitialized: Boolean
        get() = prefs.getBoolean("mobile_defaults_v1", false)
        set(v) = putBool("mobile_defaults_v1", v)
}
