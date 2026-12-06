package com.tigerime.android.ui.keyboard

import android.graphics.RectF

enum class KeyboardLayer {
    QWERTY,
    SYMBOLS_1,
    SYMBOLS_2,
    NUMPAD,
}

enum class ShiftState {
    OFF,
    SINGLE,
    CAPS_LOCK,
}

sealed interface KeyRole {
    data class Text(
        val primary: String,
        val flickUp: String? = null,
        val subHint: String? = null,
        val isFunctionTone: Boolean = false,
    ) : KeyRole

    data object Shift : KeyRole
    data object Backspace : KeyRole
    data object Space : KeyRole
    data object Enter : KeyRole
    data class SwitchLayer(val target: KeyboardLayer, val label: String) : KeyRole
}

data class KeySpec(
    val role: KeyRole,
    val weight: Float = 1.0f,
)

data class ComputedKey(
    val spec: KeySpec,
    val bounds: RectF,
    val hitBounds: RectF,
)

object KeyboardLayouts {

    fun rowsFor(layer: KeyboardLayer): List<List<KeySpec>> = when (layer) {
        KeyboardLayer.QWERTY -> QWERTY_ROWS
        KeyboardLayer.SYMBOLS_1 -> SYMBOLS_1_ROWS
        KeyboardLayer.SYMBOLS_2 -> SYMBOLS_2_ROWS
        KeyboardLayer.NUMPAD -> NUMPAD_ROWS
    }

    private fun alpha(ch: Char, flick: String? = null): KeySpec =
        KeySpec(KeyRole.Text(primary = ch.toString(), flickUp = flick, subHint = flick), weight = 1.0f)

    private fun sym(primary: String, flick: String? = null, weight: Float = 1.0f, funcTone: Boolean = false): KeySpec =
        KeySpec(
            KeyRole.Text(primary = primary, flickUp = flick, subHint = flick, isFunctionTone = funcTone),
            weight = weight,
        )

    private val QWERTY_ROWS: List<List<KeySpec>> = listOf(
        listOf(
            alpha('q', "1"),
            alpha('w', "2"),
            alpha('e', "3"),
            alpha('r', "4"),
            alpha('t', "5"),
            alpha('y', "6"),
            alpha('u', "7"),
            alpha('i', "8"),
            alpha('o', "9"),
            alpha('p', "0"),
        ),
        listOf(
            alpha('a', "`"),
            alpha('s', "~"),
            alpha('d', "-"),
            alpha('f', "_"),
            alpha('g', ":"),
            alpha('h', "\""),
            alpha('j', "("),
            alpha('k', ")"),
            alpha('l', "/"),
        ),
        listOf(
            KeySpec(KeyRole.Shift, weight = 1.45f),
            alpha('z', "@"),
            alpha('x', "#"),
            alpha('c', "¥"),
            alpha('v', "="),
            alpha('b', "+"),
            alpha('n', "？"),
            alpha('m', "！"),
            KeySpec(KeyRole.Backspace, weight = 1.45f),
        ),
        // Dedicated Scheme-A thumb keys flanking Space: `;` (选重锁/快符) and `'` (英文胶囊/闭合)
        listOf(
            KeySpec(KeyRole.SwitchLayer(KeyboardLayer.SYMBOLS_1, "123"), weight = 1.25f),
            sym(",", "？", weight = 0.88f, funcTone = true),
            KeySpec(
                KeyRole.Text(primary = ";", flickUp = "`", subHint = "锁/`", isFunctionTone = true),
                weight = 1.02f,
            ),
            KeySpec(KeyRole.Space, weight = 3.40f),
            KeySpec(
                KeyRole.Text(primary = "'", flickUp = "\"", subHint = "英/\"", isFunctionTone = true),
                weight = 1.02f,
            ),
            sym(".", "！", weight = 0.88f, funcTone = true),
            KeySpec(KeyRole.Enter, weight = 1.55f),
        ),
    )

    private val SYMBOLS_1_ROWS: List<List<KeySpec>> = listOf(
        listOf("1", "2", "3", "4", "5", "6", "7", "8", "9", "0").map { sym(it) },
        listOf("@", "#", "$", "%", "&", "-", "_", "+", "(", ")").map { sym(it) },
        listOf(
            KeySpec(KeyRole.SwitchLayer(KeyboardLayer.SYMBOLS_2, "=/<"), weight = 1.45f),
            sym("*"),
            sym("\""),
            sym("'"),
            sym(":"),
            sym(";"),
            sym("!"),
            sym("?"),
            KeySpec(KeyRole.Backspace, weight = 1.45f),
        ),
        listOf(
            KeySpec(KeyRole.SwitchLayer(KeyboardLayer.QWERTY, "ABC"), weight = 1.35f),
            sym(",", weight = 0.95f, funcTone = true),
            sym("`", "拼", weight = 0.95f, funcTone = true),
            KeySpec(KeyRole.Space, weight = 3.35f),
            sym("/", weight = 0.95f, funcTone = true),
            sym(".", weight = 0.95f, funcTone = true),
            KeySpec(KeyRole.Enter, weight = 1.50f),
        ),
    )

    private val SYMBOLS_2_ROWS: List<List<KeySpec>> = listOf(
        listOf("~", "`", "|", "\\", "^", "=", "{", "}", "[", "]").map { sym(it) },
        listOf("<", ">", "【", "】", "《", "》", "「", "」", "（", "）").map { sym(it) },
        listOf(
            KeySpec(KeyRole.SwitchLayer(KeyboardLayer.SYMBOLS_1, "123"), weight = 1.45f),
            sym("¥"),
            sym("€"),
            sym("·"),
            sym("—"),
            sym("…"),
            sym("、"),
            sym("°"),
            KeySpec(KeyRole.Backspace, weight = 1.45f),
        ),
        listOf(
            KeySpec(KeyRole.SwitchLayer(KeyboardLayer.QWERTY, "ABC"), weight = 1.35f),
            sym("，", weight = 0.95f, funcTone = true),
            sym("；", weight = 0.95f, funcTone = true),
            KeySpec(KeyRole.Space, weight = 3.35f),
            sym("：", weight = 0.95f, funcTone = true),
            sym("。", weight = 0.95f, funcTone = true),
            KeySpec(KeyRole.Enter, weight = 1.50f),
        ),
    )

    private val NUMPAD_ROWS: List<List<KeySpec>> = listOf(
        listOf(
            sym("1", weight = 1f),
            sym("2", weight = 1f),
            sym("3", weight = 1f),
            sym("-", weight = 0.85f, funcTone = true),
        ),
        listOf(
            sym("4", weight = 1f),
            sym("5", weight = 1f),
            sym("6", weight = 1f),
            KeySpec(KeyRole.Space, weight = 0.85f),
        ),
        listOf(
            sym("7", weight = 1f),
            sym("8", weight = 1f),
            sym("9", weight = 1f),
            KeySpec(KeyRole.Backspace, weight = 0.85f),
        ),
        listOf(
            KeySpec(KeyRole.SwitchLayer(KeyboardLayer.QWERTY, "ABC"), weight = 1f),
            sym("0", weight = 1f),
            sym(".", ",", weight = 1f, funcTone = true),
            KeySpec(KeyRole.Enter, weight = 0.85f),
        ),
    )
}
