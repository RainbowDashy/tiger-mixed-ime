package com.tigerime.android.bridge

import android.content.Context
import android.content.SharedPreferences

class TigerPreferences(context: Context) {
    private val prefs: SharedPreferences = context
        .createDeviceProtectedStorageContext()
        .getSharedPreferences("tiger_ui_prefs", Context.MODE_PRIVATE)

    var hapticEnabled: Boolean
        get() = prefs.getBoolean("haptic_enabled", true)
        set(value) = prefs.edit().putBoolean("haptic_enabled", value).apply()

    var keyPopupEnabled: Boolean
        get() = prefs.getBoolean("key_popup_enabled", true)
        set(value) = prefs.edit().putBoolean("key_popup_enabled", value).apply()

    var soundOnKeypress: Boolean
        get() = prefs.getBoolean("sound_on_keypress", false)
        set(value) = prefs.edit().putBoolean("sound_on_keypress", value).apply()

    var keyboardHeightDp: Int
        get() = prefs.getInt("keyboard_height_dp", 226).coerceIn(185, 290)
        set(value) = prefs.edit().putInt("keyboard_height_dp", value.coerceIn(185, 290)).apply()

    var inlineComposingText: Boolean
        get() = prefs.getBoolean("inline_composing_text", false)
        set(value) = prefs.edit().putBoolean("inline_composing_text", value).apply()

    var themeMode: String
        get() = prefs.getString("theme_mode", "system") ?: "system"
        set(value) = prefs.edit().putString("theme_mode", value).apply()

    var mobileDefaultsInitialized: Boolean
        get() = prefs.getBoolean("mobile_defaults_v1", false)
        set(value) = prefs.edit().putBoolean("mobile_defaults_v1", value).apply()
}
