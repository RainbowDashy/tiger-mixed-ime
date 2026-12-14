// Modified 2026-12-14 for tiger-mixed-ime: Tiger 2/3/4-code + modeless EN uses 26-key QWERTY; T9 disabled.

package com.windinput.ime.keyboard

/**
 * T9 layout availability. Tiger Mixed IME (虎码整句混输) operates on the 26-key QWERTY layout,
 * so T9 is disabled by default.
 */
object T9Availability {
    const val KEY_ON = "ui.android.t9.enabled_schemas"
    const val KEY_OFF = "ui.android.t9.disabled_schemas"

    fun enabled(on: String?, off: String?, id: String, engineType: String?): Boolean = false

    fun disabled(on: String?, off: String?, id: String, engineType: String?): Boolean = true

    fun toggled(on: String?, off: String?, id: String, value: Boolean): Pair<String, String> = "" to id
}
