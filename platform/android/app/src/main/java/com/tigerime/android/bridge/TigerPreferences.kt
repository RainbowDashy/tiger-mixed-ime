package com.tigerime.android.bridge

import android.content.Context
import android.content.SharedPreferences

class TigerPreferences(context: Context) {
    private val prefs: SharedPreferences = context
        .createDeviceProtectedStorageContext()
        .getSharedPreferences("tiger_ui_prefs", Context.MODE_PRIVATE)

    /** `0` = off, `1` = light tick, `2` = system keyboard tap, `3` = crisp click. */
    var hapticStrength: Int
        get() {
            if (prefs.contains("haptic_strength")) {
                return prefs.getInt("haptic_strength", 2).coerceIn(0, 3)
            }
            val legacy = prefs.getBoolean("haptic_enabled", true)
            return if (legacy) 2 else 0
        }
        set(value) {
            val clamped = value.coerceIn(0, 3)
            prefs.edit()
                .putInt("haptic_strength", clamped)
                .putBoolean("haptic_enabled", clamped > 0)
                .apply()
        }

    var hapticEnabled: Boolean
        get() = hapticStrength > 0
        set(value) {
            if (value && hapticStrength == 0) {
                hapticStrength = 2
            } else if (!value) {
                hapticStrength = 0
            }
        }

    var keyPopupEnabled: Boolean
        get() = prefs.getBoolean("key_popup_enabled", true)
        set(value) = prefs.edit().putBoolean("key_popup_enabled", value).apply()

    var soundOnKeypress: Boolean
        get() = prefs.getBoolean("sound_on_keypress", false)
        set(value) = prefs.edit().putBoolean("sound_on_keypress", value).apply()

    var showNumberRow: Boolean
        get() = prefs.getBoolean("show_number_row", false)
        set(value) = prefs.edit().putBoolean("show_number_row", value).apply()

    var keyboardHeightDp: Int
        get() = prefs.getInt("keyboard_height_dp", 224).coerceIn(185, 300)
        set(value) = prefs.edit().putInt("keyboard_height_dp", value.coerceIn(185, 300)).apply()

    var bottomOffsetDp: Int
        get() = prefs.getInt("bottom_offset_dp", 4).coerceIn(0, 36)
        set(value) = prefs.edit().putInt("bottom_offset_dp", value.coerceIn(0, 36)).apply()

    var longPressDelayMs: Int
        get() = prefs.getInt("long_press_delay_ms", 260).coerceIn(180, 480)
        set(value) = prefs.edit().putInt("long_press_delay_ms", value.coerceIn(180, 480)).apply()

    /** `"off"` | `"left"` | `"right"` */
    var oneHandedMode: String
        get() = prefs.getString("one_handed_mode", "off") ?: "off"
        set(value) {
            val normalized = if (value == "left" || value == "right") value else "off"
            prefs.edit().putString("one_handed_mode", normalized).apply()
        }

    var inlineComposingText: Boolean
        get() = prefs.getBoolean("inline_composing_text", false)
        set(value) = prefs.edit().putBoolean("inline_composing_text", value).apply()

    /** `"system"` | `"dynamic"` | `"light"` | `"dark"` | `"oled"` */
    var themeMode: String
        get() = prefs.getString("theme_mode", "system") ?: "system"
        set(value) = prefs.edit().putString("theme_mode", value).apply()

    var mobileDefaultsInitialized: Boolean
        get() = prefs.getBoolean("mobile_defaults_v1", false)
        set(value) = prefs.edit().putBoolean("mobile_defaults_v1", value).apply()
}
