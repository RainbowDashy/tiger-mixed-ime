package com.tigerime.android.ui.keyboard

import android.graphics.RectF

enum class KeyboardLayer { QWERTY, SYMBOLS_1, SYMBOLS_2, NUMPAD }
enum class ShiftState { OFF, SINGLE, CAPS_LOCK }
enum class EnterIconKind { RETURN, SEARCH, SEND, GO, NEXT, DONE }

sealed interface KeyRole {
    data class Text(
        val primary: String,
        val flickUp: String? = null,
        val subHint: String? = null,
        val isFunctionTone: Boolean = false,
        val longPressOptions: List<String> = emptyList(),
    ) : KeyRole

    data object Shift : KeyRole
    data object Backspace : KeyRole
    data object Space : KeyRole
    data object Enter : KeyRole
    data class SwitchLayer(val target: KeyboardLayer, val label: String) : KeyRole
}

data class KeySpec(val role: KeyRole, val weight: Float = 1.0f)
data class ComputedKey(val spec: KeySpec, val bounds: RectF, val hitBounds: RectF)

object KeyboardLayouts {
    fun rowsFor(layer: KeyboardLayer, showNumberRow: Boolean = false): List<List<KeySpec>> = when (layer) {
        KeyboardLayer.QWERTY -> if (showNumberRow) QWERTY_5_ROWS else QWERTY_4_ROWS
        KeyboardLayer.SYMBOLS_1 -> SYMBOLS_1_ROWS
        KeyboardLayer.SYMBOLS_2 -> SYMBOLS_2_ROWS
        KeyboardLayer.NUMPAD -> NUMPAD_ROWS
    }

    private fun alpha(ch: Char, flick: String? = null): KeySpec =
        KeySpec(KeyRole.Text(primary = ch.toString(), flickUp = flick, subHint = flick))

    private fun sym(
        primary: String,
        flick: String? = null,
        weight: Float = 1.0f,
        funcTone: Boolean = false,
        longPressOptions: List<String> = emptyList(),
    ): KeySpec = KeySpec(
        KeyRole.Text(primary, flick, flick, funcTone, longPressOptions),
        weight,
    )

    private val NUMBER_TOP_ROW = listOf(
        sym("1", "!"), sym("2", "@"), sym("3", "#"), sym("4", "$"), sym("5", "%"),
        sym("6", "^"), sym("7", "&"), sym("8", "*"), sym("9", "("), sym("0", ")"),
    )

    private val QWERTY_HOME_ROW = listOf(
        alpha('a', "`"), alpha('s', "~"), alpha('d', "-"), alpha('f', "_"), alpha('g', ":"),
        alpha('h', "\""), alpha('j', "("), alpha('k', ")"), alpha('l', "/"),
    )

    private val QWERTY_THIRD_ROW = listOf(
        KeySpec(KeyRole.Shift, 1.45f),
        alpha('z', "@"), alpha('x', "#"), alpha('c', "¥"), alpha('v', "="),
        alpha('b', "+"), alpha('n', "？"), alpha('m', "！"),
        KeySpec(KeyRole.Backspace, 1.45f),
    )

    private val QWERTY_BOTTOM_ROW = listOf(
        KeySpec(KeyRole.SwitchLayer(KeyboardLayer.SYMBOLS_1, "?123"), 1.28f),
        sym(",", "？", 0.88f, true, listOf("，", ",", "？", "、", "；", "…")),
        sym(";", "`", 1.00f, true, listOf("`", "；", ";", "：")),
        KeySpec(KeyRole.Space, 3.36f),
        sym("'", "\"", 1.00f, true, listOf("\"", "“”", "‘’", "'")),
        sym(".", "！", 0.88f, true, listOf("。", ".", "！", "：", "/", "@")),
        KeySpec(KeyRole.Enter, 1.60f),
    )

    private val QWERTY_4_ROWS = listOf(
        listOf(
            alpha('q', "1"), alpha('w', "2"), alpha('e', "3"), alpha('r', "4"), alpha('t', "5"),
            alpha('y', "6"), alpha('u', "7"), alpha('i', "8"), alpha('o', "9"), alpha('p', "0"),
        ),
        QWERTY_HOME_ROW,
        QWERTY_THIRD_ROW,
        QWERTY_BOTTOM_ROW,
    )

    private val QWERTY_5_ROWS = listOf(
        NUMBER_TOP_ROW,
        "qwertyuiop".map { alpha(it) },
        QWERTY_HOME_ROW,
        QWERTY_THIRD_ROW,
        QWERTY_BOTTOM_ROW,
    )

    private val SYMBOLS_1_ROWS = listOf(
        listOf("1", "2", "3", "4", "5", "6", "7", "8", "9", "0").map { sym(it) },
        listOf("@", "#", "$", "%", "&", "-", "_", "+", "(", ")").map { sym(it) },
        listOf(
            KeySpec(KeyRole.SwitchLayer(KeyboardLayer.SYMBOLS_2, "=/<"), 1.45f),
            sym("*"), sym("\""), sym("'"), sym(":"), sym(";"), sym("!"), sym("?"),
            KeySpec(KeyRole.Backspace, 1.45f),
        ),
        listOf(
            KeySpec(KeyRole.SwitchLayer(KeyboardLayer.QWERTY, "ABC"), 1.35f),
            sym(",", weight = 0.95f, funcTone = true),
            sym("`", weight = 0.95f, funcTone = true),
            KeySpec(KeyRole.Space, 3.35f),
            sym("/", weight = 0.95f, funcTone = true),
            sym(".", weight = 0.95f, funcTone = true),
            KeySpec(KeyRole.Enter, 1.50f),
        ),
    )

    private val SYMBOLS_2_ROWS = listOf(
        listOf("~", "`", "|", "\\", "^", "=", "{", "}", "[", "]").map { sym(it) },
        listOf("<", ">", "【", "】", "《", "》", "「", "」", "（", "）").map { sym(it) },
        listOf(
            KeySpec(KeyRole.SwitchLayer(KeyboardLayer.SYMBOLS_1, "123"), 1.45f),
            sym("¥"), sym("€"), sym("·"), sym("—"), sym("…"), sym("、"), sym("°"),
            KeySpec(KeyRole.Backspace, 1.45f),
        ),
        listOf(
            KeySpec(KeyRole.SwitchLayer(KeyboardLayer.QWERTY, "ABC"), 1.35f),
            sym("，", weight = 0.95f, funcTone = true),
            sym("；", weight = 0.95f, funcTone = true),
            KeySpec(KeyRole.Space, 3.35f),
            sym("：", weight = 0.95f, funcTone = true),
            sym("。", weight = 0.95f, funcTone = true),
            KeySpec(KeyRole.Enter, 1.50f),
        ),
    )

    private val NUMPAD_ROWS = listOf(
        listOf(sym("1"), sym("2"), sym("3"), sym("-", weight = 0.85f, funcTone = true)),
        listOf(sym("4"), sym("5"), sym("6"), KeySpec(KeyRole.Space, 0.85f)),
        listOf(sym("7"), sym("8"), sym("9"), KeySpec(KeyRole.Backspace, 0.85f)),
        listOf(
            KeySpec(KeyRole.SwitchLayer(KeyboardLayer.QWERTY, "ABC")),
            sym("0"),
            sym(".", ",", funcTone = true),
            KeySpec(KeyRole.Enter, 0.85f),
        ),
    )
}
