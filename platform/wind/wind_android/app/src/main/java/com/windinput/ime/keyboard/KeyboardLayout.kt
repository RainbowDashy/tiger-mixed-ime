package com.windinput.ime.keyboard

/**
 * 键位模型与内置 qwerty / symbols / number / hex 布局。
 */
sealed interface KeyAction {
    /** 字符键：小写形态，Shift 态由视图层换算 */
    data class Text(val char: Char) : KeyAction
    data object Backspace : KeyAction
    data object Enter : KeyAction
    data object Space : KeyAction
    data object Shift : KeyAction
    data object SwitchSymbols : KeyAction

    /**
     * 中英切换（底栏，回车左侧）。
     * 点击 = 在中文方案与英文方案之间切换；长按 = 方案切换菜单。
     */
    data object SwitchLang : KeyAction

    /**
     * 一键切换中文方案（Hex 5·5 `R5C3`：虎码 ⇄ 魔虎自然码）。
     */
    data object SwitchScheme : KeyAction

    /**
     * 原样上屏，**不经引擎**。用于九宫格数字键盘和 123 层的半角句点。
     */
    data class Commit(val text: String) : KeyAction

    /** 打开分类符号页（123 层、数字键盘的「符号」键） */
    data object SymbolPage : KeyAction

    /** 切到九宫格数字键盘（123 层的「1234」键） */
    data object NumberPad : KeyAction

    /** 句中改字：触发/按词块向前跳（外接键盘 `Tab` 与触屏「改字」芯片共用） */
    data object Tab : KeyAction

    /** 句中改字：按词块向后跳 / 常规态向前翻页（外接键盘 `Shift+Tab`） */
    data object ShiftTab : KeyAction

    /** 句中改字：焦点左移（外接键盘 `←`） */
    data object Left : KeyAction

    /** 句中改字：焦点右移或确认辅码/草稿（外接键盘 `→`） */
    data object Right : KeyAction

    /** 句中改字：按词块左跳（外接键盘 `Shift+←`） */
    data object ShiftLeft : KeyAction

    /** 句中改字：按词块右跳（外接键盘 `Shift+→`） */
    data object ShiftRight : KeyAction

    /** 单步退出句中改字 / 撤销刚自动钉死的 4 码 / 清空预编辑（外接键盘 `Esc`） */
    data object Escape : KeyAction

    /** 占位空白：不绘制、不响应。 */
    data object Spacer : KeyAction
}

data class KeyDef(
    val label: String,
    val action: KeyAction,
    /** 相对宽度权重，同一行内按权重分配 */
    val widthWeight: Float = 1f,
    /** 特殊键（功能键）用不同底色 */
    val isSpecial: Boolean = false,
    /** 上滑输出的副字符（右上角小字提示） */
    val swipeUp: Char? = null,
    /** 长按气泡字符集（每字符一项，横移选择）；空 = 无气泡 */
    val longPress: String = "",
    /** [longPress] 气泡初始高亮第几项（长按不动抬手即出它）；字母键另有规则，见 [popupInitialIndex] */
    val longPressInitial: Int = 0,
    /** 英文模式下改输出的字符（`，。`合一键：中文点按是逗号，英文是句点）；null = 同 [action] */
    val enText: Char? = null,
    /** 英文模式下的上滑字符；null = 同 [swipeUp] */
    val enSwipeUp: Char? = null,
    /** 纵向占几行（数字键盘的「换行」占两行）；下面那一行同一位置要放等宽的占位空白 */
    val rowSpan: Int = 1,
    /** 强调色键面（123 层、数字键盘左下角的返回键） */
    val isAccent: Boolean = false,
    /** 稳定 id，规则见 [LayoutIds] */
    val id: String = "",
    /** 功能键上滑动作（Hex 5·5：`caps_lock` / `symbol_page` / `symbol_layer` / `amend_jump`） */
    val upFunc: String? = null,
    /** 多字符长按候选项（如 `.com`、`@gmail.com`）；非空时优先于逐字符的 [longPress] */
    val longPressItems: List<String> = emptyList(),
) {
    /** 按当前模式取点按输出的字符；非字符键为 null */
    fun textFor(english: Boolean): Char? =
        if (english && enText != null) enText else (action as? KeyAction.Text)?.char

    /** 按当前模式取上滑字符 */
    fun swipeFor(english: Boolean): Char? = if (english && enSwipeUp != null) enSwipeUp else swipeUp

    /** 小写字母键（含首行）：长按气泡是 [大写 | 符号 | 小写]，符号取当前模式的上滑字符 */
    private fun isLetterPopupKey(): Boolean =
        longPress.isEmpty() && longPressItems.isEmpty() && (action as? KeyAction.Text)?.char in 'a'..'z'

    /**
     * 长按气泡字符集（每字符一项）。字母键是「大写、符号、小写」，没有上滑字符时退回「小写、大写」的旧样式；
     * 其余键用布局里的 [longPress]。
     */
    fun popupChars(english: Boolean): String {
        if (!isLetterPopupKey()) return longPress
        val c = (action as KeyAction.Text).char
        val sym = swipeFor(english) ?: return "$c${c.uppercaseChar()}"
        return "${c.uppercaseChar()}$sym$c"
    }

    /** 气泡初始高亮项：字母键带符号时是中间的符号（长按不动抬手即出符号），其余按 [longPressInitial] */
    fun popupInitialIndex(english: Boolean): Int = when {
        isLetterPopupKey() -> if (swipeFor(english) != null) 1 else 0
        else -> longPressInitial
    }
}

enum class KeyboardLayer { LETTERS, SYMBOLS, NUMBER }

/**
 * 键盘尺寸（dp）：横竖屏由 Service 按配置注入（twinInt 模式，
 * 见 docs/android-ime-features.md §10 建议 3）。面板高度随之联动。
 */
object KeyboardDimens {
    var rowHeightDp: Int = 60

    /**
     * 第一排键上方额外的留白（dp）。条区与键盘共用底色后，第一排键本身在行内就下移了
     * 半个行距（行高 60 − 键高 51 的一半 = 4.5dp），已经不贴条区；实测对照微信、豆包，
     * 再垫 3dp 就比它们高出约 8px，故取 0。保留常量是因为面板（符号、快捷功能）
     * 都按它算整体高度，日后想调只改这一处，切换时窗口不跳。
     */
    const val PAD_TOP_DP = 0f

    /** 手势起算距离（dp）：滑过它才算「开始滑」（空格移光标、上滑副字符、退格手势共用） */
    const val SWIPE_ACTIVATE_DP = 16f

    /** 上滑「选中」阈值（dp）：副字符 / 退格气泡的选项都过了它才生效 */
    const val SWIPE_THRESHOLD_DP = 40f

    /** 空格移光标 / 退格扩选的步进距离（dp） */
    const val CURSOR_STEP_DP = 12f

    /** 键与键横向间隙的一半（dp）：两键之间共 5.4dp */
    const val KEY_GAP_DP = 2.7f

    /** 键区离视图左右边缘的留白（dp） */
    const val EDGE_PAD_DP = 3.4f

    /** 键帽圆角（dp）；实际绘制再按键帽高度钳到半高以内，见 [keyRadiusPx] */
    const val KEY_RADIUS_DP = 8f

    /** 键帽高度（dp）：行高减它 = 行间距（默认 60 − 51 = 9dp） */
    const val KEY_HEIGHT_DP = 51f

    /** 键与键纵向间隙的一半（px） */
    fun keyGapVPx(density: Float): Float {
        val min = 2 * density
        return (rowHeightPx(density) - KEY_HEIGHT_DP * density).coerceAtLeast(min) / 2
    }

    /** 键帽圆角（px），钳到键帽半高以内 */
    fun keyRadiusPx(density: Float): Float {
        val keyHeight = rowHeightPx(density) - 2 * keyGapVPx(density)
        return (KEY_RADIUS_DP * density).coerceIn(0f, keyHeight / 2)
    }

    /** 条区编码行高度（dp）；横屏收矮，见 [BarView] */
    var barPreeditDp: Float = 19f

    /** 条区候选行高度（dp） */
    var barMainRowDp: Float = 38f

    // ── 像素高度：取整规则只在这里写一份 ──
    // 键盘、条区、面板（符号、快捷功能…）各自 dp→px 时取整方式不同，整体高度就会差几个像素，
    // 展开面板时窗口轻微跳变。三方都走这三个函数，面板高度 = 条区 + 键盘，恒等于键盘态的整体高度。

    /** 一行的像素高度（先取整，再乘行数：与 KeyboardView 逐行布局一致） */
    fun rowHeightPx(density: Float): Int = (rowHeightDp * density).toInt()

    /** 键盘 [rows] 行的像素高度 */
    fun keyboardHeightPx(density: Float, rows: Int): Int =
        (PAD_TOP_DP * density + rowHeightPx(density) * rows).toInt()

    /** 条区的像素高度 */
    fun barHeightPx(density: Float): Int = ((barPreeditDp + barMainRowDp) * density).toInt()
}

object KeyboardLayouts {

    /**
     * 字符键批量展开。字母键的长按气泡由 [KeyDef.popupChars] 生成「大写 | 符号 | 小写」，
     * 这里只给非字母键挂上滑字符兼长按。[enSwipes] 位置对齐，空格 = 英文模式同中文。
     */
    private fun charKeys(chars: String, swipes: String = "", enSwipes: String = ""): List<KeyDef> =
        chars.mapIndexed { i, c ->
            val swipe = swipes.getOrNull(i)
            KeyDef(
                c.toString(),
                KeyAction.Text(c),
                swipeUp = swipe,
                enSwipeUp = enSwipes.getOrNull(i)?.takeIf { it != ' ' },
                longPress = if (c.isLetter()) "" else swipe?.toString() ?: "",
            )
        }

    private val halfSpacer = KeyDef("", KeyAction.Spacer, widthWeight = 0.5f)

    /**
     * 字母层底栏，按豆包默认布局（真机截图，docs/android-ime-features.md §14.12）：
     * 符号 · 123 · 逗号 · 空格 · 句号 · 中英 · 回车，宽度按实测比例，总权重 10 与字母行对齐。
     * 逗号、句号各占一键：中文里最常用的两个标点，不该藏在合一键的上滑里。
     * **标点一律写 ASCII**（中英形态由 [Punct] 按模式派生，见该文件说明）。
     */
    private val lettersBottomRow: List<KeyDef> = listOf(
        KeyDef("符号", KeyAction.SymbolPage, widthWeight = 1.35f, isSpecial = true),
        KeyDef("123", KeyAction.SwitchSymbols, widthWeight = 1.15f, isSpecial = true),
        KeyDef(",", KeyAction.Text(','), longPress = ",;:\"'\\"),
        KeyDef("空格", KeyAction.Space, widthWeight = 2.95f, upFunc = "amend_jump"),
        KeyDef(".", KeyAction.Text('.'), longPress = ".?!^"),
        KeyDef("中英", KeyAction.SwitchLang, widthWeight = 1.15f, isSpecial = true),
        KeyDef("换行", KeyAction.Enter, widthWeight = 1.4f, isSpecial = true),
    )

    /** 内置 qwerty 主布局（26 键，上滑/长按副字符） */
    val qwerty: List<List<KeyDef>> = LayoutIds.assign(listOf(
        charKeys("qwertyuiop", "1234567890"),
        listOf(halfSpacer) + charKeys("asdfghjkl", "~!@#%\"”*?", "     '&  ") + listOf(halfSpacer),
        buildList {
            add(KeyDef("⇧", KeyAction.Shift, widthWeight = 1.5f, isSpecial = true))
            addAll(charKeys("zxcvbnm", "()-_:;\\", "      /"))
            add(KeyDef("⌫", KeyAction.Backspace, widthWeight = 1.5f, isSpecial = true))
        },
        lettersBottomRow,
    ))

    /**
     * 123 层，按两家的形态（docs/android-ime-features.md §14.2）。标点一律写 ASCII，
     * 中文模式下显示「：（）…“」等中文形态。第 3 行最后一个是**半角句点**（原样上屏，
     * 打小数用）；英文模式下它改出分号，免得一行里两个句点。
     */
    val symbols: List<List<KeyDef>> = LayoutIds.assign(listOf(
        charKeys("1234567890"),
        buildList {
            addAll(charKeys("-/:~()"))
            add(KeyDef("^", KeyAction.Text('^'), enText = '_'))
            addAll(charKeys("@\"'"))
        },
        buildList {
            add(KeyDef("1234", KeyAction.NumberPad, widthWeight = 1.5f, isSpecial = true))
            add(KeyDef(".", KeyAction.Text('.')))
            add(KeyDef(",", KeyAction.Text(',')))
            add(KeyDef("\\", KeyAction.Text('\\'), enText = '\''))
            addAll(charKeys("?!"))
            add(KeyDef(".", KeyAction.Commit("."), enText = ';'))
            add(KeyDef("⌫", KeyAction.Backspace, widthWeight = 1.5f, isSpecial = true))
        },
        // 与字母层底行同宽对齐：「返回」正好落在字母层「123」那一格（哪里进、哪里回）；
        // 「1234」在左下，与数字键盘左下的「返回」同位
        listOf(
            KeyDef("符号", KeyAction.SymbolPage, widthWeight = 1.35f, isSpecial = true),
            KeyDef("返回", KeyAction.SwitchSymbols, widthWeight = 1.15f, isSpecial = true, isAccent = true),
            KeyDef("空格", KeyAction.Space, widthWeight = 6.1f),
            KeyDef("换行", KeyAction.Enter, widthWeight = 1.4f, isSpecial = true),
        ),
    ))

    private fun digit(c: Char) = KeyDef(c.toString(), KeyAction.Commit(c.toString()), widthWeight = 1.4f)
    private val sideSpacer = KeyDef("", KeyAction.Spacer)

    /**
     * 九宫格数字键盘（§14.4）。左列前三行是**占位空白**：那里由视图画可滚动的符号列
     * （见 KeyboardView.sideSymbols）；「换行」占两行，第 4 行同一位置是等宽占位。
     * 数字和句点都原样上屏，不经引擎。
     */
    val number: List<List<KeyDef>> = LayoutIds.assign(listOf(
        listOf(sideSpacer, digit('1'), digit('2'), digit('3'),
            KeyDef("⌫", KeyAction.Backspace, isSpecial = true)),
        listOf(sideSpacer, digit('4'), digit('5'), digit('6'),
            KeyDef("空格", KeyAction.Space, isSpecial = true)),
        listOf(sideSpacer, digit('7'), digit('8'), digit('9'),
            KeyDef("换行", KeyAction.Enter, isSpecial = true, rowSpan = 2)),
        listOf(
            KeyDef("符号", KeyAction.SymbolPage, isSpecial = true),
            KeyDef("返回", KeyAction.SwitchSymbols, widthWeight = 1.4f, isSpecial = true, isAccent = true),
            digit('0'),
            KeyDef(".", KeyAction.Commit("."), widthWeight = 1.4f),
            sideSpacer,
        ),
    ))

    /**
     * Hex 5·5（Typewise 风格竖屏六边形蜂巢布局，7 行 × 5 键）。
     * 偶数行偏移 0.0、奇数行偏移 0.5；带右侧独立退格键，支持全局左右滑动移动光标 / 句中改字。
     * 功能键滑动：`空格` 上滑跳疑点改字、`⇧` 上滑大写锁定、`中英` 上滑分类符号页、`123` 默认九宫格数字键盘、上滑全键盘数字 / 符号。
     */
    val hex: List<List<KeyDef>> = LayoutIds.assign(listOf(
        charKeys("qetuo", "13579"),
        charKeys("wryip", "24680"),
        charKeys("adgjl", "~@%='", "   & "),
        buildList {
            addAll(charKeys("sfhk", "`#\";"))
            add(KeyDef("空格", KeyAction.Space, upFunc = "amend_jump"))
        },
        buildList {
            addAll(charKeys("zcbm", "(-:\\"))
            add(KeyDef("⌫", KeyAction.Backspace, isSpecial = true))
        },
        buildList {
            addAll(charKeys("xvn", ")_/"))
            add(KeyDef("虎码", KeyAction.SwitchScheme, isSpecial = true))
            add(KeyDef("中英", KeyAction.SwitchLang, isSpecial = true, upFunc = "symbol_page"))
        },
        listOf(
            KeyDef("123", KeyAction.NumberPad, isSpecial = true, upFunc = "symbol_layer"),
            KeyDef("⇧", KeyAction.Shift, isSpecial = true, upFunc = "caps_lock"),
            KeyDef(",", KeyAction.Text(','), swipeUp = '?', longPress = ",<;:\"'\\"),
            KeyDef(".", KeyAction.Text('.'), swipeUp = '!', longPress = ".>?!^"),
            KeyDef("换行", KeyAction.Enter, isSpecial = true),
        ),
    ))

    private fun commitKey(text: String) = KeyDef(text, KeyAction.Commit(text))

    /**
     * Hex 5·5 等高数字键盘（7 行 × 5 键），与 [hex] 复用同一六边形网格、0px 高度跳动。
     * 所有数字与符号均以 [KeyAction.Commit] 原样上屏；控制键位置与 [hex] 对齐。
     */
    val hexNumber: List<List<KeyDef>> = LayoutIds.assign(listOf(
        listOf(commitKey("+"), commitKey("-"), commitKey("*"), commitKey("/"), commitKey("=")),
        listOf(commitKey("("), commitKey("1"), commitKey("2"), commitKey("3"), commitKey(")")),
        listOf(commitKey("#"), commitKey("4"), commitKey("5"), commitKey("6"), commitKey("%")),
        listOf(commitKey(":"), commitKey("7"), commitKey("8"), commitKey("9"),
            KeyDef("空格", KeyAction.Space, isSpecial = true)),
        listOf(commitKey("@"), commitKey("0"), commitKey("."), commitKey(","),
            KeyDef("⌫", KeyAction.Backspace, isSpecial = true)),
        listOf(commitKey("_"), commitKey(";"), commitKey("&"), commitKey("$"),
            KeyDef("符号", KeyAction.NumberPad, isSpecial = true, upFunc = "symbol_page")),
        listOf(
            KeyDef("返回", KeyAction.SwitchSymbols, isSpecial = true, isAccent = true),
            commitKey("¥"), commitKey("?"), commitKey("!"),
            KeyDef("换行", KeyAction.Enter, isSpecial = true),
        ),
    ))

    /**
     * Hex 5·5 等高符号层（7 行 × 5 键），与 [hex] / [hexNumber] 复用同一六边形网格、0px 高度跳动。
     * 标点一律使用 ASCII [KeyAction.Text]（经引擎与 [Punct.display] 联动中英形态）；
     * R4 符号键上滑补齐 `+` `*` `|` `` ` ``，确保全部 32 个 ASCII 标点均直达。
     */
    val hexSymbols: List<List<KeyDef>> = LayoutIds.assign(listOf(
        listOf(
            KeyDef("?", KeyAction.Text('?'), longPress = "?¿!"),
            KeyDef("!", KeyAction.Text('!'), longPress = "!¡?"),
            KeyDef(":", KeyAction.Text(':'), longPress = ":∶;"),
            KeyDef(";", KeyAction.Text(';'), longPress = ";·:"),
            KeyDef("\\", KeyAction.Text('\\'), longPress = "\\/|"),
        ),
        listOf(
            KeyDef("\"", KeyAction.Text('"'), longPress = "\"”„"),
            KeyDef("'", KeyAction.Text('\''), longPress = "'’′"),
            KeyDef("^", KeyAction.Text('^'), longPressItems = listOf("^", "……", "…")),
            KeyDef("_", KeyAction.Text('_'), longPressItems = listOf("_", "——", "—", "–")),
            KeyDef("~", KeyAction.Text('~'), longPress = "~≈"),
        ),
        listOf(
            KeyDef("(", KeyAction.Text('('), longPress = "(〈<"),
            KeyDef(")", KeyAction.Text(')'), longPress = ")〉>"),
            KeyDef("[", KeyAction.Text('['), longPress = "【〔〖["),
            KeyDef("]", KeyAction.Text(']'), longPress = "】〕〗]"),
            KeyDef("-", KeyAction.Text('-'), longPress = "-–−—"),
        ),
        listOf(
            KeyDef("<", KeyAction.Text('<')),
            KeyDef(">", KeyAction.Text('>')),
            KeyDef("{", KeyAction.Text('{')),
            KeyDef("}", KeyAction.Text('}')),
            KeyDef("空格", KeyAction.Space, isSpecial = true),
        ),
        listOf(
            KeyDef("@", KeyAction.Text('@'), swipeUp = '+'),
            KeyDef("#", KeyAction.Text('#'), swipeUp = '*'),
            KeyDef("/", KeyAction.Text('/'), swipeUp = '|'),
            KeyDef("=", KeyAction.Text('='), swipeUp = '`'),
            KeyDef("⌫", KeyAction.Backspace, isSpecial = true),
        ),
        listOf(
            KeyDef("$", KeyAction.Text('$')),
            KeyDef("%", KeyAction.Text('%')),
            KeyDef("&", KeyAction.Text('&')),
            KeyDef("中英", KeyAction.SwitchLang, isSpecial = true),
            KeyDef("更多", KeyAction.SymbolPage, isSpecial = true),
        ),
        listOf(
            KeyDef("返回", KeyAction.SwitchSymbols, isSpecial = true, isAccent = true),
            KeyDef("123", KeyAction.NumberPad, isSpecial = true),
            KeyDef(",", KeyAction.Text(','), swipeUp = '+'),
            KeyDef(".", KeyAction.Text('.'), swipeUp = '*'),
            KeyDef("换行", KeyAction.Enter, isSpecial = true),
        ),
    ))

    fun rows(layer: KeyboardLayer): List<List<KeyDef>> = when (layer) {
        KeyboardLayer.LETTERS -> qwerty
        KeyboardLayer.SYMBOLS -> symbols
        KeyboardLayer.NUMBER -> number
    }
}
