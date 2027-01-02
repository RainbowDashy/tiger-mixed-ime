// Modified 2026-12-29 for tiger-mixed-ime: streamlined declarative Miuix settings for Tiger Mixed IME.
package com.windinput.ime.settings

import android.content.Intent
import android.os.Bundle
import android.provider.Settings
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBars
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.windowInsetsBottomHeight
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.input.nestedscroll.nestedScroll
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import com.windinput.ime.WindInputApp
import com.windinput.ime.core.EngineCmd
import com.windinput.ime.core.ImeSession
import com.windinput.ime.core.SchemaEntry
import com.windinput.ime.core.UserConfig
import com.windinput.ime.keyboard.CandidateBarLayout
import com.windinput.ime.keyboard.InputRootView
import com.windinput.ime.keyboard.HexLrGesture
import com.windinput.ime.keyboard.KeyHaptics
import com.windinput.ime.keyboard.LayoutTweaks
import com.windinput.ime.keyboard.OneHandStrip
import com.windinput.ime.keyboard.TouchCentroidCalibrator
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import top.yukonga.miuix.kmp.basic.BasicComponent
import top.yukonga.miuix.kmp.basic.BasicComponentDefaults
import top.yukonga.miuix.kmp.basic.ButtonDefaults
import top.yukonga.miuix.kmp.basic.Card
import top.yukonga.miuix.kmp.basic.Icon
import top.yukonga.miuix.kmp.basic.IconButton
import top.yukonga.miuix.kmp.basic.MiuixScrollBehavior
import top.yukonga.miuix.kmp.basic.Scaffold
import top.yukonga.miuix.kmp.basic.Slider
import top.yukonga.miuix.kmp.basic.SmallTitle
import top.yukonga.miuix.kmp.basic.Text
import top.yukonga.miuix.kmp.basic.TextButton
import top.yukonga.miuix.kmp.basic.TopAppBar
import top.yukonga.miuix.kmp.icon.MiuixIcons
import top.yukonga.miuix.kmp.icon.extended.Back
import top.yukonga.miuix.kmp.preference.ArrowPreference
import top.yukonga.miuix.kmp.preference.RadioButtonLocation
import top.yukonga.miuix.kmp.preference.RadioButtonPreference
import top.yukonga.miuix.kmp.preference.SwitchPreference
import top.yukonga.miuix.kmp.preference.WindowDropdownPreference
import top.yukonga.miuix.kmp.theme.ColorSchemeMode
import top.yukonga.miuix.kmp.theme.MiuixTheme
import top.yukonga.miuix.kmp.theme.ThemeController
import top.yukonga.miuix.kmp.utils.overScrollVertical
import uniffi.wind_android.ConfigException
import uniffi.wind_android.ConfigValue
import kotlin.math.roundToInt

/**
 * 虎码整句输入法设置页（声明式 Miuix Compose）。
 *
 * 五个清晰一级页：输入方案、虎码引擎、键盘与手感、词库与短语、关于与重置。
 */
class SettingsActivity : ComponentActivity() {

    companion object {
        const val EXTRA_PAGE = "page"
        const val PAGE_SCHEMA = "schema"
        const val PAGE_ENGINE = "engine"
        const val PAGE_KEYBOARD = "keyboard"
        const val PAGE_DICT = "dict"
        const val PAGE_ABOUT = "about"
    }

    private val imeSetup = mutableStateOf(ImeSetup.ENABLE)
    private val refreshTick = mutableIntStateOf(0)

    private fun refreshImeSetup() {
        val imm = getSystemService(android.view.inputmethod.InputMethodManager::class.java)
        val enabled = imm?.enabledInputMethodList.orEmpty().any { it.packageName == packageName }
        val current = Settings.Secure.getString(contentResolver, Settings.Secure.DEFAULT_INPUT_METHOD)
            ?.startsWith("$packageName/") == true
        imeSetup.value = ImeSetup.of(enabled, current)
    }

    override fun onResume() {
        super.onResume()
        refreshImeSetup()
        refreshTick.intValue++
    }

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        if (hasFocus) {
            refreshImeSetup()
            refreshTick.intValue++
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        val dirs = (application as WindInputApp).dataDirs
        val userConfig = UserConfig(dirs.keyboardConfigFile)
        val versionName = runCatching {
            packageManager.getPackageInfo(packageName, 0).versionName
        }.getOrNull().orEmpty()
        val theme = ThemeController(ColorSchemeMode.System)

        setContent {
            MiuixTheme(controller = theme) {
                SettingsApp(
                    setup = imeSetup.value,
                    refreshTick = refreshTick.intValue,
                    userConfig = userConfig,
                    versionName = versionName,
                    initialPage = intent.getStringExtra(EXTRA_PAGE),
                    onEnableIme = { startActivity(Intent(Settings.ACTION_INPUT_METHOD_SETTINGS)) },
                    onSwitchIme = {
                        getSystemService(android.view.inputmethod.InputMethodManager::class.java)
                            ?.showInputMethodPicker()
                    },
                )
            }
        }
    }
}

/** 首页「开始使用」所处阶段 */
enum class ImeSetup {
    ENABLE,
    SWITCH,
    READY;

    companion object {
        fun of(enabled: Boolean, current: Boolean): ImeSetup = when {
            current -> READY
            enabled -> SWITCH
            else -> ENABLE
        }
    }
}

internal const val DICT_WORDS = "我的词条"
internal const val DICT_ADD = "添加词条"
internal const val DICT_PHRASES = "命令短语"
private const val SUB_PRIVACY = "隐私政策"

private data class Route(val page: String? = null, val sub: String? = null) {
    fun up(): Route = if (sub != null) copy(sub = null) else Route()
}

@Composable
private fun SettingsApp(
    setup: ImeSetup,
    refreshTick: Int,
    userConfig: UserConfig,
    versionName: String,
    initialPage: String?,
    onEnableIme: () -> Unit,
    onSwitchIme: () -> Unit,
) {
    val context = LocalContext.current
    remember { KeyHaptics.init(context) }

    var page by rememberSaveable { mutableStateOf(initialPage) }
    var sub by rememberSaveable { mutableStateOf<String?>(null) }
    val route = Route(page, sub)
    fun go(next: Route) {
        page = next.page
        sub = next.sub
    }

    var session by remember { mutableStateOf<ImeSession?>(null) }
    var schemas by remember { mutableStateOf<List<SchemaEntry>>(emptyList()) }
    var engineValues by remember { mutableStateOf<Map<String, Any>>(emptyMap()) }
    var kbValues by remember { mutableStateOf<Map<String, Any>>(userConfig.readAll()) }
    var localTick by remember { mutableIntStateOf(0) }
    val scope = rememberCoroutineScope()

    fun reloadAll() {
        kbValues = userConfig.readAll()
        localTick++
    }

    LaunchedEffect(refreshTick, localTick) {
        kbValues = userConfig.readAll()
        val (s, list, cfg) = withContext(Dispatchers.IO) {
            val s = CoreAccess.obtain(context)
            val core = CoreAccess.obtainCore(context)
            val list = runCatching { s?.schemas().orEmpty() }.getOrDefault(emptyList())
            val cfg = runCatching {
                core?.configSnapshot()?.let(ConfigSnapshot::flatten).orEmpty()
            }.getOrDefault(emptyMap())
            Triple(s, list, cfg)
        }
        session = s
        schemas = list
        engineValues = cfg
    }

    BackHandler(enabled = route.page != null) { go(route.up()) }

    val title = route.sub ?: when (route.page) {
        SettingsActivity.PAGE_SCHEMA -> "输入方案"
        SettingsActivity.PAGE_ENGINE -> "虎码引擎"
        SettingsActivity.PAGE_KEYBOARD -> "键盘与手感"
        SettingsActivity.PAGE_DICT -> "词库与短语"
        SettingsActivity.PAGE_ABOUT -> "关于与重置"
        else -> context.getString(com.windinput.ime.R.string.ime_name)
    }

    val scrollBehavior = MiuixScrollBehavior()
    Scaffold(
        topBar = {
            TopAppBar(
                title = title,
                scrollBehavior = scrollBehavior,
                navigationIcon = {
                    if (route.page != null) {
                        IconButton(onClick = { go(route.up()) }, modifier = Modifier.padding(start = 12.dp)) {
                            Icon(MiuixIcons.Back, contentDescription = "返回")
                        }
                    }
                },
            )
        },
    ) { padding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .overScrollVertical()
                .nestedScroll(scrollBehavior.nestedScrollConnection)
                .padding(top = padding.calculateTopPadding())
                .verticalScroll(rememberScrollState())
                .imePadding()
                .padding(horizontal = 12.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            when {
                route.page == null -> HomeScreen(
                    setup = setup,
                    activeSchemaName = schemas.firstOrNull { it.active }?.let { it.name.ifEmpty { it.id } },
                    versionName = versionName,
                    onEnableIme = onEnableIme,
                    onSwitchIme = onSwitchIme,
                    onOpenPage = { go(Route(it)) },
                )
                route.page == SettingsActivity.PAGE_SCHEMA -> SchemaPage(
                    schemas = schemas,
                    onSelectSchema = { entry ->
                        scope.launch {
                            withContext(Dispatchers.IO) {
                                session?.runCommand(EngineCmd.SelectSchema(entry.index))
                            }
                            reloadAll()
                        }
                    },
                )
                route.page == SettingsActivity.PAGE_ENGINE -> EnginePage(
                    values = engineValues,
                    onSet = { key, value ->
                        scope.launch {
                            val err = withContext(Dispatchers.IO) {
                                val core = CoreAccess.obtainCore(context) ?: return@withContext "输入法核心未就绪"
                                try {
                                    core.configSet(key, value)
                                    null
                                } catch (e: ConfigException) {
                                    (e as? ConfigException.Rejected)?.reason ?: e.toString()
                                } catch (e: Exception) {
                                    "设置失败：${e.message ?: e}"
                                }
                            }
                            if (err != null) Toast.makeText(context, err, Toast.LENGTH_SHORT).show()
                            reloadAll()
                        }
                    },
                )
                route.page == SettingsActivity.PAGE_KEYBOARD -> KeyboardPage(
                    values = kbValues,
                    onPut = { key, value ->
                        userConfig.put(key, value)
                        kbValues = userConfig.readAll()
                    },
                )
                route.page == SettingsActivity.PAGE_DICT && route.sub == null ->
                    DictOverview(session) { go(Route(SettingsActivity.PAGE_DICT, it)) }
                route.page == SettingsActivity.PAGE_DICT && route.sub == DICT_WORDS ->
                    DictWords(session)
                route.page == SettingsActivity.PAGE_DICT && route.sub == DICT_ADD ->
                    DictAdd(session)
                route.page == SettingsActivity.PAGE_DICT && route.sub == DICT_PHRASES ->
                    PhrasesSection()
                route.page == SettingsActivity.PAGE_ABOUT && route.sub == SUB_PRIVACY ->
                    PrivacySection()
                route.page == SettingsActivity.PAGE_ABOUT -> AboutPage(
                    versionName = versionName,
                    onOpenPrivacy = { go(Route(SettingsActivity.PAGE_ABOUT, SUB_PRIVACY)) },
                    onResetDone = ::reloadAll,
                )
            }
            Spacer(Modifier.windowInsetsBottomHeight(WindowInsets.navigationBars))
        }
    }
}

// ── 首页 ─────────────────────────────────────────────────────────

@Composable
private fun HomeScreen(
    setup: ImeSetup,
    activeSchemaName: String?,
    versionName: String,
    onEnableIme: () -> Unit,
    onSwitchIme: () -> Unit,
    onOpenPage: (String) -> Unit,
) {
    val imeName = LocalContext.current.getString(com.windinput.ime.R.string.ime_name)
    val enabled = setup != ImeSetup.ENABLE
    SectionTitle("开始使用")
    Card(modifier = Modifier.fillMaxWidth()) {
        NavRow(
            title = "启用输入法",
            summary = if (enabled) "已启用 ✓" else "下一步：在系统输入法列表里打开「$imeName」",
            icon = if (enabled) SettingsIcons.enabled else SettingsIcons.enable,
            highlight = !enabled,
            onClick = onEnableIme,
        )
        NavRow(
            title = "切换输入法",
            summary = when (setup) {
                ImeSetup.READY -> "当前正在使用${imeName} ✓"
                ImeSetup.SWITCH -> "下一步：在弹出的选择框里选「$imeName」"
                ImeSetup.ENABLE -> "启用后再切换"
            },
            icon = SettingsIcons.switchIme,
            highlight = setup == ImeSetup.SWITCH,
            onClick = onSwitchIme,
        )
    }

    SectionTitle("虎码引擎")
    Card(modifier = Modifier.fillMaxWidth()) {
        NavRow(
            title = "输入方案与词包",
            summary = activeSchemaName?.let { "当前方案：$it · 虎码 / 魔虎自然码 / 英文" } ?: "虎码整句 · 魔虎自然码 · 英文 · 扩展词包",
            icon = SettingsIcons.schema,
        ) { onOpenPage(SettingsActivity.PAGE_SCHEMA) }
        NavRow(
            title = "引擎与补码",
            summary = "简繁 · 智能标点 · 中英空格 · 习惯学习 · Smart Amend · 束宽",
            icon = SettingsIcons.engine,
        ) { onOpenPage(SettingsActivity.PAGE_ENGINE) }
        NavRow(
            title = "词库与短语",
            summary = "个人词条 · 命令短语 · .tigersync 备份与恢复",
            icon = SettingsIcons.dict,
        ) { onOpenPage(SettingsActivity.PAGE_DICT) }
    }

    SectionTitle("手机键盘")
    Card(modifier = Modifier.fillMaxWidth()) {
        NavRow(
            title = "键盘与手感",
            summary = "深浅色 · 蜂巢 5·5 · 键高 · 候选栏 · 单手 · 英文滑行 · 振动手势",
            icon = SettingsIcons.keyboard,
        ) { onOpenPage(SettingsActivity.PAGE_KEYBOARD) }
    }

    SectionTitle("其他")
    Card(modifier = Modifier.fillMaxWidth()) {
        NavRow(
            title = "关于与重置",
            summary = "版本 $versionName · 100% 离线 · 隐私 · 开源许可 · 恢复默认",
            icon = SettingsIcons.about,
        ) { onOpenPage(SettingsActivity.PAGE_ABOUT) }
    }
}

// ── 输入方案与词包 ────────────────────────────────────────────────

@Composable
private fun SchemaPage(
    schemas: List<SchemaEntry>,
    onSelectSchema: (SchemaEntry) -> Unit,
) {
    SectionTitle("切换输入方案")
    Card(modifier = Modifier.fillMaxWidth()) {
        if (schemas.isEmpty()) {
            NavRow("正在启动输入法核心…", null)
        } else {
            for (s in schemas) {
                val summary = when (s.id) {
                    "tiger" -> "虎码 2/3/4 码整句混输（默认）"
                    "mohu_zrm" -> "魔虎自然码双拼 + 虎码形码整句"
                    "english" -> "英文词库补全 + FUTO 离线滑行输入"
                    else -> null
                }
                RadioButtonPreference(
                    title = s.name.ifEmpty { s.id },
                    summary = summary,
                    selected = s.active,
                    onClick = { if (!s.active) onSelectSchema(s) },
                    radioButtonLocation = RadioButtonLocation.End,
                )
            }
        }
    }
    SchemaDictsSection("扩展词包（可选领域词库）", listOf("tiger", "mohu_zrm"))
}

// ── 虎码引擎设置 ─────────────────────────────────────────────────

@Composable
private fun EnginePage(
    values: Map<String, Any>,
    onSet: (String, ConfigValue) -> Unit,
) {
    if (values.isEmpty()) {
        SectionTitle("正在启动输入法核心…")
        return
    }
    fun bool(key: String, def: Boolean) = values[key] as? Boolean ?: def
    fun int(key: String, def: Int) = (values[key] as? Number)?.toInt() ?: def

    SectionTitle("输出与标点")
    Card(modifier = Modifier.fillMaxWidth()) {
        ToggleLine("简入繁出", "输出繁体中文字符", bool("tiger.traditional_output", false)) {
            onSet("tiger.traditional_output", ConfigValue.Bool(it))
        }
        ToggleLine("中文智能标点", "中文模式下自动转换全角标点与配对引号", bool("tiger.smart_punctuation", true)) {
            onSet("tiger.smart_punctuation", ConfigValue.Bool(it))
        }
        ToggleLine("中英混输自动空格", "中文与英文单词之间自动插入间隔空格", bool("tiger.pangu_spacing", true)) {
            onSet("tiger.pangu_spacing", ConfigValue.Bool(it))
        }
        ToggleLine("快捷符号直接上屏", "唯一匹配的快捷符号无需选词直接上屏", bool("tiger.quick_symbol_auto_commit", true)) {
            onSet("tiger.quick_symbol_auto_commit", ConfigValue.Bool(it))
        }
    }

    SectionTitle("智能整句与习惯学习")
    Card(modifier = Modifier.fillMaxWidth()) {
        ToggleLine("个人习惯学习", "记录主动选词与改错，随逻辑提交次数平滑衰减", bool("tiger.enable_user_learning", true)) {
            onSet("tiger.enable_user_learning", ConfigValue.Bool(it))
        }
        ToggleLine("快码短语", "单码 / 3 码 / 4 码精确匹配直出常用高频词", bool("tiger.enable_fast_phrases", true)) {
            onSet("tiger.enable_fast_phrases", ConfigValue.Bool(it))
        }
        ToggleLine("智能隔空补码（Smart Amend）", "句中低置信字位可一键补形码锁格重排", bool("tiger.enable_smart_amend", true)) {
            onSet("tiger.enable_smart_amend", ConfigValue.Bool(it))
        }
        ToggleLine("疑点虚线标注", "在预编辑栏给低置信字位画淡色下虚线提示", bool("tiger.enable_suspect_underline", true)) {
            onSet("tiger.enable_suspect_underline", ConfigValue.Bool(it))
        }
    }

    SectionTitle("解码参数")
    Card(modifier = Modifier.fillMaxWidth()) {
        SliderRow(
            title = "每页候选数",
            summary = "单页候选展示上限",
            value = int("tiger.page_size", 8),
            min = 4,
            max = 16,
            step = 1,
            unit = "条",
        ) { onSet("tiger.page_size", ConfigValue.Int(it.toLong())) }
        SliderRow(
            title = "解码束宽",
            summary = "更大束宽提升长句召回，略增耗时（默认 48）",
            value = int("tiger.beam_width", 48),
            min = 16,
            max = 96,
            step = 8,
        ) { onSet("tiger.beam_width", ConfigValue.Int(it.toLong())) }
    }
}

// ── 手机键盘设置 ─────────────────────────────────────────────────

@Composable
private fun KeyboardPage(
    values: Map<String, Any>,
    onPut: (String, Any) -> Unit,
) {
    val context = LocalContext.current
    val view = LocalView.current
    fun bool(key: String, def: Boolean) = values[key] as? Boolean ?: def
    fun int(key: String, def: Int) = (values[key] as? Number)?.toInt() ?: def
    fun str(key: String, def: String) = values[key] as? String ?: def

    SectionTitle("外观与布局")
    Card(modifier = Modifier.fillMaxWidth()) {
        DropdownRow(
            title = "深浅色主题",
            options = listOf("system" to "跟随系统", "light" to "浅色", "dark" to "深色"),
            value = str("ui.android.theme", "system"),
        ) { onPut("ui.android.theme", it) }
        ToggleLine("蜂巢 5·5 布局（Hex）", "竖屏启用六边形大键面布局，支持全局左右滑动移动光标 / 句中改字，空格上滑跳疑点", bool("ui.android.hex_layout", false)) {
            onPut("ui.android.hex_layout", it)
        }
        DropdownRow(
            title = "底行排法（26 键）",
            options = listOf(
                LayoutTweaks.BOTTOM_SPLIT to "标准（独立逗号与句号）",
                LayoutTweaks.BOTTOM_SYM to "合并逗句号",
                LayoutTweaks.BOTTOM_MERGE to "极简（合并符号与逗句号）",
            ),
            value = str("ui.android.bottom_row", LayoutTweaks.BOTTOM_SPLIT),
        ) { onPut("ui.android.bottom_row", it) }
        SliderRow("竖屏键行高", null, int("ui.android.row_height_portrait", 60), 44, 72, 2, "dp") {
            onPut("ui.android.row_height_portrait", it)
        }
        SliderRow("横屏键行高", null, int("ui.android.row_height_landscape", 44), 36, 56, 2, "dp") {
            onPut("ui.android.row_height_landscape", it)
        }
        SliderRow("底部额外留白", "适当垫高键盘，适配全面屏防误触", int("ui.android.keyboard_bottom_gap", 0), 0, 32, 2, "dp") {
            onPut("ui.android.keyboard_bottom_gap", it)
        }
        SliderRow("左右额外留白", null, int("ui.android.keyboard_side_gap", 0), 0, 24, 2, "dp") {
            onPut("ui.android.keyboard_side_gap", it)
        }
        DropdownRow(
            title = "底部手势条避让",
            options = listOf(
                InputRootView.AVOID_AUTO to "自动（推荐）",
                InputRootView.AVOID_GESTURE_NONE to "仅避三键导航栏",
                InputRootView.AVOID_GESTURE_FULL to "全避手势区",
                InputRootView.AVOID_NONE to "不避让",
            ),
            value = str("ui.android.nav_avoid", InputRootView.AVOID_AUTO),
        ) { onPut("ui.android.nav_avoid", it) }
    }

    SectionTitle("候选栏与预编辑")
    Card(modifier = Modifier.fillMaxWidth()) {
        DropdownRow(
            title = "候选栏排布",
            options = listOf(
                CandidateBarLayout.MODE_SMART to "智能（短词横排，长句竖排）",
                CandidateBarLayout.MODE_HORIZONTAL to "始终单行横排",
                CandidateBarLayout.MODE_VERTICAL to "始终双行竖排",
            ),
            value = str("ui.android.candidate_bar_mode", CandidateBarLayout.MODE_SMART),
        ) { onPut("ui.android.candidate_bar_mode", it) }
        SliderRow("候选字号", null, int("ui.android.candidate_text_sp", 21), 16, 28, 1, "sp") {
            onPut("ui.android.candidate_text_sp", it)
        }
        ToggleLine("候选编码注释", "候选词右侧显示提示编码", bool("ui.android.candidate_comment", true)) {
            onPut("ui.android.candidate_comment", it)
        }
        ToggleLine("候选分隔线", null, bool("ui.android.candidate_divider", true)) {
            onPut("ui.android.candidate_divider", it)
        }
        ToggleLine("显示翻页页码", null, bool("ui.android.candidate_page_no", false)) {
            onPut("ui.android.candidate_page_no", it)
        }
        ToggleLine("内联预编辑", "将输入编码同步写入输入框组合区", bool("ui.android.inline_preedit", false)) {
            onPut("ui.android.inline_preedit", it)
        }
        ToggleLine("工具栏图标圆底", null, bool("ui.android.toolbar_icon_chip", false)) {
            onPut("ui.android.toolbar_icon_chip", it)
        }
    }

    SectionTitle("单手模式")
    Card(modifier = Modifier.fillMaxWidth()) {
        DropdownRow(
            title = "单手模式",
            options = listOf(OneHandStrip.OFF to "关闭", OneHandStrip.LEFT to "靠左", OneHandStrip.RIGHT to "靠右"),
            value = str("ui.android.one_hand", OneHandStrip.OFF),
        ) { mode ->
            onPut("ui.android.one_hand", mode)
            if (mode != OneHandStrip.OFF) onPut("ui.android.one_hand_last", mode)
        }
        SliderRow("单手键盘宽度", "也可在单手侧栏上直接左右拖动调节", int("ui.android.one_hand_width", OneHandStrip.DEFAULT_WIDTH_PERCENT), 60, 90, 5, "%") {
            onPut("ui.android.one_hand_width", it)
        }
        ToggleLine(
            "单手侧边竖排候选",
            "单手时在侧边竖排展示候选，顶栏收窄为单行直点改字",
            bool(OneHandStrip.KEY_VERTICAL_CANDIDATES, true),
        ) {
            onPut(OneHandStrip.KEY_VERTICAL_CANDIDATES, it)
        }
    }

    SectionTitle("英文滑行（FUTO Swipe）与英文辅助")
    Card(modifier = Modifier.fillMaxWidth()) {
        val glideOn = bool("ui.android.glide_typing", true)
        ToggleLine("英文滑行输入", "英文模式下在字母键间连续滑动直接出词（支持 26 键与蜂巢）", glideOn) {
            onPut("ui.android.glide_typing", it)
        }
        ToggleLine("中文态直接英文滑行", "中文模式下无需切换，在字母键连续滑动直接输入英文", bool("ui.android.chinese_glide_typing", true), enabled = glideOn) {
            onPut("ui.android.chinese_glide_typing", it)
        }
        ToggleLine("显示滑行轨迹", null, bool("ui.android.glide_trail", true), enabled = glideOn) {
            onPut("ui.android.glide_trail", it)
        }
        ToggleLine("滑行实时预览", "拖动时在候选栏实时预览当前最佳词", bool("ui.android.glide_preview", true), enabled = glideOn) {
            onPut("ui.android.glide_preview", it)
        }
        ToggleLine("英文句首自动大写", null, bool("ui.android.auto_cap", true)) {
            onPut("ui.android.auto_cap", it)
        }
        ToggleLine("英文词后自动补空格", null, bool("ui.android.auto_space", true)) {
            onPut("ui.android.auto_space", it)
        }
    }

    SectionTitle("手势与按键反馈")
    Card(modifier = Modifier.fillMaxWidth()) {
        ToggleLine("字母键上滑角标", "在字母键顶部显示数字与副符号提示", bool("ui.android.show_swipe_hints", true)) {
            onPut("ui.android.show_swipe_hints", it)
        }
        ToggleLine("上滑输入副字符", null, bool("ui.android.gesture_swipe_symbols", true)) {
            onPut("ui.android.gesture_swipe_symbols", it)
        }
        val spaceCursorOn = bool("ui.android.gesture_space_cursor", true)
        val hexCursorOn = bool("ui.android.hex_layout", false) &&
            str(HexLrGesture.CONFIG_KEY, HexLrGesture.CURSOR.configValue) == HexLrGesture.CURSOR.configValue
        ToggleLine("空格横滑移光标", null, spaceCursorOn) {
            onPut("ui.android.gesture_space_cursor", it)
        }
        DropdownRow(
            title = "空格移光标灵敏度",
            options = listOf("fine" to "精细", "standard" to "标准", "fast" to "快速"),
            value = str("ui.android.cursor_sensitivity", "standard"),
            enabled = spaceCursorOn || hexCursorOn,
        ) { onPut("ui.android.cursor_sensitivity", it) }
        DropdownRow(
            title = "蜂巢左右直滑",
            options = listOf(
                HexLrGesture.CURSOR.configValue to "移动光标",
                HexLrGesture.DELETE_RESTORE.configValue to "左滑删字 / 右滑恢复",
                HexLrGesture.OFF.configValue to "关闭",
            ),
            value = str(HexLrGesture.CONFIG_KEY, HexLrGesture.CURSOR.configValue),
            summary = if (bool("ui.android.glide_typing", true) && bool("ui.android.chinese_glide_typing", true)) {
                "已开启中文态英文滑行，字母键优先滑行；关闭后生效"
            } else {
                null
            },
        ) { onPut(HexLrGesture.CONFIG_KEY, it) }
        ToggleLine(
            "蜂巢落点自校准",
            "按握姿微调字母键隐形中心，仅采纳未退格的点击",
            bool(TouchCentroidCalibrator.CONFIG_KEY, true),
        ) {
            onPut(TouchCentroidCalibrator.CONFIG_KEY, it)
        }
        ToggleLine("退格滑动手势", "左滑扩选删词、上滑删光标前 / 清空、下滑恢复刚删内容", bool("ui.android.gesture_backspace_select", true)) {
            onPut("ui.android.gesture_backspace_select", it)
        }
        DropdownRow(
            title = "长按空格动作",
            options = listOf("none" to "无", "switch_ime" to "切换输入法", "voice" to "语音输入"),
            value = str("ui.android.space_long_press", "none"),
        ) { onPut("ui.android.space_long_press", it) }
        SliderRow("长按判定时长", null, int("ui.android.long_press_delay", 300), 180, 600, 20, "ms") {
            onPut("ui.android.long_press_delay", it)
        }
        ToggleLine("按键预览气泡", null, bool("ui.android.key_preview", true)) {
            onPut("ui.android.key_preview", it)
        }
        ToggleLine("触屏分号进快捷输入", null, bool("ui.android.touch_quick_input", false)) {
            onPut("ui.android.touch_quick_input", it)
        }
        val hapticOn = bool("ui.android.haptic", true)
        ToggleLine("按键振动", null, hapticOn) {
            onPut("ui.android.haptic", it)
            KeyHaptics.preview(context, view)
        }
        val hapticStyle = str("ui.android.haptic_style", KeyHaptics.HapticStyle.CRISP.id)
        DropdownRow(
            title = "触感风格",
            options = listOf(
                KeyHaptics.HapticStyle.CRISP.id to "清脆",
                KeyHaptics.HapticStyle.SOFT.id to "柔和",
                KeyHaptics.HapticStyle.SYSTEM.id to "跟随系统",
            ),
            value = hapticStyle,
            enabled = hapticOn,
        ) {
            onPut("ui.android.haptic_style", it)
            KeyHaptics.preview(context, view)
        }
        SliderRow(
            "振动强度",
            null,
            int("ui.android.haptic_strength", KeyHaptics.DEFAULT_STRENGTH),
            5,
            100,
            5,
            "%",
            enabled = hapticOn && hapticStyle != KeyHaptics.HapticStyle.SYSTEM.id,
        ) {
            onPut("ui.android.haptic_strength", it)
            KeyHaptics.preview(context, view)
        }
        ToggleLine("按键音", "跟随系统触摸音量", bool("ui.android.sound", false)) {
            onPut("ui.android.sound", it)
        }
    }
}

// ── 关于与重置 ───────────────────────────────────────────────────

@Composable
private fun AboutPage(
    versionName: String,
    onOpenPrivacy: () -> Unit,
    onResetDone: () -> Unit,
) {
    var showLicenses by rememberSaveable { mutableStateOf(false) }
    Card(modifier = Modifier.fillMaxWidth()) {
        BasicComponent(
            title = "虎码整句输入法",
            summary = "Tiger Mixed IME · 版本 $versionName",
            startAction = { WindInputLogo(Modifier.padding(end = 14.dp).size(40.dp)) },
        )
        NavRow(SUB_PRIVACY, "100% 离线运行，无网络权限，数据只存本机", icon = SettingsIcons.privacy, onClick = onOpenPrivacy)
        NavRow("英文滑行技术", "英文滑行输入由 FUTO Swipe 技术驱动", icon = SettingsIcons.about)
        NavRow(
            if (showLicenses) "开源许可 ▴" else "开源许可 ▾",
            "GPL-3.0 / MPL-2.0 / FUTO-Model-Weights-1.0 等随包声明",
            icon = SettingsIcons.licenses,
        ) { showLicenses = !showLicenses }
    }
    if (showLicenses) LicensesSection()
    ResetSection(onResetDone)
}

// ── 共享基础行与对话框 ───────────────────────────────────────────

@Composable
internal fun SectionTitle(text: String) = SmallTitle(text)

@Composable
internal fun NavRow(
    title: String,
    summary: String?,
    icon: ImageVector? = null,
    highlight: Boolean = false,
    onClick: (() -> Unit)? = null,
) {
    val start: (@Composable () -> Unit)? = icon?.let {
        {
            Icon(
                imageVector = it,
                contentDescription = null,
                modifier = Modifier.padding(end = 14.dp).size(24.dp),
                tint = MiuixTheme.colorScheme.onBackground,
            )
        }
    }
    val summaryColor = if (highlight) {
        BasicComponentDefaults.summaryColor(color = MiuixTheme.colorScheme.primary)
    } else {
        BasicComponentDefaults.summaryColor()
    }
    if (onClick != null) {
        ArrowPreference(
            title = title,
            summary = summary?.ifEmpty { null },
            summaryColor = summaryColor,
            startAction = start,
            onClick = onClick,
        )
    } else {
        BasicComponent(
            title = title,
            summary = summary?.ifEmpty { null },
            summaryColor = summaryColor,
            startAction = start,
        )
    }
}

@Composable
internal fun ToggleLine(
    title: String,
    summary: String?,
    checked: Boolean,
    enabled: Boolean = true,
    onCheckedChange: (Boolean) -> Unit,
) {
    SwitchPreference(
        checked = checked,
        onCheckedChange = onCheckedChange,
        title = title,
        summary = summary,
        enabled = enabled,
    )
}

@Composable
private fun DropdownRow(
    title: String,
    options: List<Pair<String, String>>,
    value: String,
    summary: String? = null,
    enabled: Boolean = true,
    onValueChange: (String) -> Unit,
) {
    val labels = options.map { it.second }
    val index = options.indexOfFirst { it.first == value }.coerceAtLeast(0)
    WindowDropdownPreference(
        items = labels,
        selectedIndex = index,
        title = title,
        summary = summary,
        enabled = enabled,
        onSelectedIndexChange = { i -> options.getOrNull(i)?.let { onValueChange(it.first) } },
    )
}

@Composable
private fun SliderRow(
    title: String,
    summary: String?,
    value: Int,
    min: Int,
    max: Int,
    step: Int,
    unit: String? = null,
    enabled: Boolean = true,
    onValueChange: (Int) -> Unit,
) {
    var draft by remember(value) { mutableIntStateOf(value.coerceIn(min, max)) }
    Column(modifier = Modifier.fillMaxWidth().padding(16.dp).alpha(if (enabled) 1f else 0.4f)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Column(modifier = Modifier.weight(1f)) {
                Text(text = title, style = MiuixTheme.textStyles.headline1, fontWeight = FontWeight.Medium)
                if (!summary.isNullOrEmpty()) {
                    Text(
                        text = summary,
                        style = MiuixTheme.textStyles.body2,
                        color = MiuixTheme.colorScheme.onSurfaceVariantSummary,
                    )
                }
            }
            Text(text = if (unit != null) "$draft $unit" else draft.toString())
        }
        Slider(
            value = draft.toFloat(),
            onValueChange = { raw ->
                val s = step.coerceAtLeast(1)
                draft = (min + ((raw - min) / s).roundToInt() * s).coerceIn(min, max)
            },
            modifier = Modifier.fillMaxWidth().padding(top = 12.dp),
            enabled = enabled,
            valueRange = min.toFloat()..max.toFloat(),
            steps = ((max - min) / step.coerceAtLeast(1) - 1).coerceAtLeast(0),
            onValueChangeFinished = { if (draft != value) onValueChange(draft) },
        )
    }
}

@Composable
internal fun ConfirmDialog(
    title: String,
    text: String,
    confirmText: String,
    onConfirm: () -> Unit,
    onDismiss: () -> Unit,
    danger: Boolean = false,
) {
    Dialog(onDismissRequest = onDismiss) {
        Card(Modifier.padding(horizontal = 20.dp).fillMaxWidth()) {
            Column(Modifier.padding(20.dp)) {
                Text(title, fontSize = 18.sp, fontWeight = FontWeight.Bold)
                Spacer(Modifier.height(12.dp))
                Text(text)
                Spacer(Modifier.height(16.dp))
                DialogButtons {
                    TextButton(text = "取消", onClick = onDismiss)
                    TextButton(
                        text = confirmText,
                        onClick = onConfirm,
                        colors = if (danger) {
                            ButtonDefaults.textButtonColors(
                                color = MiuixTheme.colorScheme.error,
                                textColor = MiuixTheme.colorScheme.onError,
                            )
                        } else {
                            ButtonDefaults.textButtonColorsPrimary()
                        },
                    )
                }
            }
        }
    }
}

@Composable
private fun DialogButtons(content: @Composable RowScope.() -> Unit) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.End),
        content = content,
    )
}
