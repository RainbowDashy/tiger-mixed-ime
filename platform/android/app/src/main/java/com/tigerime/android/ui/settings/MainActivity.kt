package com.tigerime.android.ui.settings

import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.provider.OpenableColumns
import android.provider.Settings
import android.text.Editable
import android.text.TextWatcher
import android.util.TypedValue
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.View
import android.view.ViewGroup
import android.view.inputmethod.InputMethodManager
import android.widget.Button
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.HorizontalScrollView
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.SeekBar
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.widget.SwitchCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import com.tigerime.android.bridge.EngineRuntimeState
import com.tigerime.android.bridge.TigerEngineManager
import com.tigerime.android.bridge.TigerPreferences
import com.tigerime.android.ui.icons.TigerIcon
import com.tigerime.android.ui.icons.TigerIcons
import com.tigerime.android.ui.theme.KeyboardPalette
import com.tigerime.android.ui.theme.KeyboardTheme
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.text.NumberFormat
import kotlin.math.max
import kotlin.math.roundToInt

class MainActivity : AppCompatActivity() {

    private lateinit var prefs: TigerPreferences
    private lateinit var palette: KeyboardPalette

    private val mediumTypeface: Typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)

    private lateinit var rootScroll: ScrollView
    private lateinit var activationContainer: LinearLayout
    private lateinit var engineSummaryTv: TextView
    private lateinit var modelBadgesContainer: LinearLayout
    private lateinit var resetCustomModelsBtn: Button

    private val importModelLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri: Uri? ->
        if (uri != null) {
            importExternalModelFile(uri)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        WindowCompat.setDecorFitsSystemWindows(window, false)

        prefs = TigerPreferences(this)
        palette = KeyboardTheme.resolve(this, prefs.themeMode)
        TigerEngineManager.ensureLoadedAsync(this)

        rebuildScreen(preserveScrollY = 0)

        lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                TigerEngineManager.state.collectLatest { state ->
                    renderEngineState(state)
                }
            }
        }
    }

    override fun onResume() {
        super.onResume()
        refreshImeActivationStatus()
        refreshCustomModelsButton()
    }

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        if (hasFocus) {
            refreshImeActivationStatus()
        }
    }

    private fun dp(v: Float): Int = (v * resources.displayMetrics.density + 0.5f).toInt()
    private fun hairlinePx(): Int = max(1, (0.5f * resources.displayMetrics.density).roundToInt())

    private fun syncSystemBarsAppearance() {
        @Suppress("DEPRECATION")
        window.statusBarColor = Color.TRANSPARENT
        @Suppress("DEPRECATION")
        window.navigationBarColor = Color.TRANSPARENT
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            window.isNavigationBarContrastEnforced = false
        }
        WindowCompat.getInsetsController(window, window.decorView).apply {
            isAppearanceLightStatusBars = !palette.isDark
            isAppearanceLightNavigationBars = !palette.isDark
        }
    }

    private fun rebuildScreen(preserveScrollY: Int) {
        palette = KeyboardTheme.resolve(this, prefs.themeMode)
        syncSystemBarsAppearance()
        setContentView(buildContentView())
        renderEngineState(TigerEngineManager.state.value)
        refreshImeActivationStatus()
        refreshCustomModelsButton()
        if (preserveScrollY > 0) {
            rootScroll.post { rootScroll.scrollTo(0, preserveScrollY) }
        }
    }

    private fun buildContentView(): View {
        rootScroll = ScrollView(this).apply {
            setBackgroundColor(palette.keyboardBg)
            overScrollMode = View.OVER_SCROLL_IF_CONTENT_SCROLLS
            layoutParams = ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT,
            )
        }

        val container = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16f), dp(20f), dp(16f), dp(32f))
        }
        rootScroll.addView(container)

        ViewCompat.setOnApplyWindowInsetsListener(container) { view, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.ime())
            view.setPadding(
                dp(16f) + bars.left,
                bars.top + dp(18f),
                dp(16f) + bars.right,
                bars.bottom + dp(28f),
            )
            insets
        }

        val titleTv = TextView(this).apply {
            text = "虎码混输"
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 24f)
            letterSpacing = -0.015f
            setTextColor(palette.textPrimary)
            typeface = Typeface.DEFAULT_BOLD
            setPadding(0, 0, 0, dp(14f))
        }
        container.addView(titleTv)

        activationContainer = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }
        container.addView(activationContainer)

        // Sandbox input box (no instructional bloat)
        val sandboxWrap = FrameLayout(this).apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply {
                bottomMargin = dp(14f)
            }
        }
        val testInput = EditText(this).apply {
            hint = "点此试打…"
            setHintTextColor(palette.textHint)
            setTextColor(palette.textPrimary)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 16f)
            minLines = 2
            gravity = Gravity.TOP or Gravity.START
            setPadding(dp(14f), dp(12f), dp(46f), dp(12f))
            background = roundedBox(palette.barBg, dp(14f), palette.barDivider)
            setOnFocusChangeListener { v, hasFocus ->
                v.background = roundedBox(
                    palette.barBg,
                    dp(14f),
                    if (hasFocus) palette.accentPrimary else palette.barDivider,
                    strokePx = if (hasFocus) dp(1.5f) else hairlinePx(),
                )
            }
        }
        val clearInputBtn = FrameLayout(this).apply {
            contentDescription = "清空试打内容"
            visibility = View.GONE
            layoutParams = FrameLayout.LayoutParams(dp(44f), dp(44f), Gravity.TOP or Gravity.END).apply {
                topMargin = dp(2f)
                marginEnd = dp(2f)
            }
            val xIcon = ImageView(this@MainActivity).apply {
                setImageDrawable(TigerIcons.drawable(this@MainActivity, TigerIcon.CLOSE, palette.textHint, sizeDp = 15f))
                layoutParams = FrameLayout.LayoutParams(dp(15f), dp(15f), Gravity.CENTER)
            }
            addView(xIcon)
            setOnClickListener { testInput.setText("") }
        }
        testInput.addTextChangedListener(object : TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) {}
            override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) {
                clearInputBtn.visibility = if (s.isNullOrEmpty()) View.GONE else View.VISIBLE
            }
            override fun afterTextChanged(s: Editable?) {}
        })
        sandboxWrap.addView(testInput)
        sandboxWrap.addView(clearInputBtn)
        container.addView(sandboxWrap)

        // Keyboard & Appearance
        val uiCard = makeCard("键盘与外观")

        addSectionCaption(uiCard, "主题")
        val themeOptions = buildList {
            add("system" to "系统")
            if (KeyboardTheme.supportsDynamicColor()) {
                add("dynamic" to "动态")
            }
            add("light" to "浅色")
            add("dark" to "深色")
            add("oled" to "纯黑")
        }
        uiCard.addView(
            buildSegmentedSelector(
                options = themeOptions,
                selectedKey = prefs.themeMode,
            ) { chosen ->
                if (prefs.themeMode != chosen) {
                    val y = rootScroll.scrollY
                    prefs.themeMode = chosen
                    rebuildScreen(preserveScrollY = y)
                }
            }
        )

        addSectionCaption(uiCard, "振动", topPadDp = 12f)
        uiCard.addView(
            buildSegmentedSelector(
                options = listOf(
                    "0" to "关",
                    "1" to "轻",
                    "2" to "标准",
                    "3" to "清脆",
                ),
                selectedKey = prefs.hapticStrength.toString(),
            ) { chosen ->
                val level = chosen.toIntOrNull() ?: 2
                prefs.hapticStrength = level
                previewHaptic(level)
            }
        )

        addSectionCaption(uiCard, "单手", topPadDp = 12f)
        uiCard.addView(
            buildSegmentedSelector(
                options = listOf(
                    "off" to "关闭",
                    "left" to "左手",
                    "right" to "右手",
                ),
                selectedKey = prefs.oneHandedMode,
            ) { chosen ->
                prefs.oneHandedMode = chosen
            }
        )

        addHairlineDivider(uiCard)

        addSliderRow(
            parent = uiCard,
            title = "键盘高度",
            unit = "dp",
            minVal = 185,
            maxVal = 300,
            defaultVal = 224,
            currentVal = prefs.keyboardHeightDp,
        ) { prefs.keyboardHeightDp = it }

        addSliderRow(
            parent = uiCard,
            title = "底部边距",
            unit = "dp",
            minVal = 0,
            maxVal = 36,
            defaultVal = 4,
            currentVal = prefs.bottomOffsetDp,
        ) { prefs.bottomOffsetDp = it }

        addSliderRow(
            parent = uiCard,
            title = "长按延时",
            unit = "ms",
            minVal = 180,
            maxVal = 480,
            defaultVal = 260,
            currentVal = prefs.longPressDelayMs,
        ) { prefs.longPressDelayMs = it }

        addHairlineDivider(uiCard)

        addSwitchRow(uiCard, "数字行", prefs.showNumberRow) { prefs.showNumberRow = it }
        addSwitchRow(uiCard, "按键气泡", prefs.keyPopupEnabled) { prefs.keyPopupEnabled = it }
        addSwitchRow(uiCard, "按键音", prefs.soundOnKeypress) { prefs.soundOnKeypress = it }
        addSwitchRow(uiCard, "输入框内嵌预编辑", prefs.inlineComposingText) { prefs.inlineComposingText = it }

        container.addView(uiCard)

        // Lexicon & Models
        val engineCard = makeCard("输入与词库")
        engineSummaryTv = TextView(this).apply {
            text = "加载中…"
            fontFeatureSettings = "tnum"
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
            setTextColor(palette.textSecondary)
        }
        modelBadgesContainer = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, dp(8f), 0, dp(10f))
        }

        val openAdvancedBtn = makeActionButton(
            label = "输入方案、短语与备份",
            style = ButtonHierarchy.SECONDARY_STRONG,
            trailingChevron = true,
        ) {
            startActivity(Intent(this, EngineSettingsActivity::class.java))
        }
        val importModelBtn = makeActionButton(
            label = "导入模型 (.bin / .tgrnn)",
            style = ButtonHierarchy.GHOST,
            trailingChevron = false,
        ) {
            importModelLauncher.launch(arrayOf("*/*"))
        }
        resetCustomModelsBtn = makeActionButton(
            label = "恢复内置模型",
            style = ButtonHierarchy.DESTRUCTIVE_SUBTLE,
            trailingChevron = false,
        ) {
            clearImportedModels()
        }

        engineCard.addView(engineSummaryTv)
        engineCard.addView(modelBadgesContainer)
        engineCard.addView(openAdvancedBtn)
        engineCard.addView(importModelBtn)
        engineCard.addView(resetCustomModelsBtn)
        container.addView(engineCard)

        return rootScroll
    }

    private enum class ButtonHierarchy {
        PRIMARY,
        SECONDARY_STRONG,
        GHOST,
        DESTRUCTIVE_SUBTLE,
    }

    private fun makeCard(title: String): LinearLayout {
        return LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = roundedBox(palette.barBg, dp(16f), palette.barDivider)
            setPadding(dp(15f), dp(15f), dp(15f), dp(15f))
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply {
                bottomMargin = dp(14f)
            }
            val header = TextView(this@MainActivity).apply {
                text = title
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 15.5f)
                setTextColor(palette.textPrimary)
                typeface = Typeface.DEFAULT_BOLD
                setPadding(0, 0, 0, dp(10f))
            }
            addView(header)
        }
    }

    private fun addSectionCaption(parent: LinearLayout, label: String, topPadDp: Float = 2f) {
        val tv = TextView(this).apply {
            text = label
            typeface = mediumTypeface
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            setTextColor(palette.textSecondary)
            setPadding(0, dp(topPadDp), 0, dp(6f))
        }
        parent.addView(tv)
    }

    private fun addHairlineDivider(parent: LinearLayout) {
        val v = View(this).apply {
            setBackgroundColor(palette.hairlineDivider)
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                hairlinePx(),
            ).apply {
                topMargin = dp(12f)
                bottomMargin = dp(8f)
            }
        }
        parent.addView(v)
    }

    private fun buildSegmentedSelector(
        options: List<Pair<String, String>>,
        selectedKey: String,
        onSelect: (String) -> Unit,
    ): View {
        val scroll = HorizontalScrollView(this).apply {
            isHorizontalScrollBarEnabled = false
            overScrollMode = View.OVER_SCROLL_NEVER
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }
        val track = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            background = roundedBox(palette.keyboardBg, dp(10f), palette.barDivider)
            setPadding(dp(3f), dp(3f), dp(3f), dp(3f))
        }

        val pills = ArrayList<Pair<String, TextView>>(options.size)
        fun restyle(activeKey: String) {
            for ((k, tv) in pills) {
                val active = k == activeKey
                tv.setTextColor(if (active) palette.accentPrimary else palette.textSecondary)
                tv.background = if (active) {
                    roundedBox(palette.barBg, dp(7f), palette.accentPrimary)
                } else {
                    null
                }
            }
        }

        for ((key, label) in options) {
            val pill = TextView(this).apply {
                text = label
                typeface = mediumTypeface
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
                gravity = Gravity.CENTER
                minHeight = dp(38f)
                minWidth = dp(54f)
                setPadding(dp(13f), dp(6f), dp(13f), dp(6f))
                setOnClickListener {
                    restyle(key)
                    onSelect(key)
                }
            }
            pills.add(key to pill)
            track.addView(pill)
        }
        restyle(selectedKey)
        scroll.addView(track)
        return scroll
    }

    private fun addSliderRow(
        parent: LinearLayout,
        title: String,
        unit: String,
        minVal: Int,
        maxVal: Int,
        defaultVal: Int,
        currentVal: Int,
        onChange: (Int) -> Unit,
    ) {
        val headerRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, dp(4f), 0, dp(2f))
        }
        val titleTv = TextView(this).apply {
            text = title
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
            setTextColor(palette.textPrimary)
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        }
        val valueTv = TextView(this).apply {
            text = "$currentVal $unit"
            fontFeatureSettings = "tnum"
            typeface = mediumTypeface
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            setTextColor(palette.accentPrimary)
        }
        lateinit var seekBar: SeekBar
        val resetTv = TextView(this).apply {
            text = "重置"
            typeface = mediumTypeface
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            setTextColor(palette.textHint)
            setPadding(dp(10f), dp(4f), dp(2f), dp(4f))
            visibility = if (currentVal != defaultVal) View.VISIBLE else View.GONE
            setOnClickListener {
                seekBar.progress = defaultVal - minVal
                onChange(defaultVal)
                visibility = View.GONE
            }
        }

        seekBar = SeekBar(this).apply {
            max = maxVal - minVal
            progress = (currentVal - minVal).coerceIn(0, maxVal - minVal)
            setPadding(dp(4f), dp(4f), dp(4f), dp(8f))
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(sb: SeekBar?, progress: Int, fromUser: Boolean) {
                    val v = minVal + progress
                    valueTv.text = "$v $unit"
                    resetTv.visibility = if (v != defaultVal) View.VISIBLE else View.GONE
                    if (fromUser) onChange(v)
                }
                override fun onStartTrackingTouch(sb: SeekBar?) {}
                override fun onStopTrackingTouch(sb: SeekBar?) {}
            })
        }

        headerRow.addView(titleTv)
        headerRow.addView(valueTv)
        headerRow.addView(resetTv)
        parent.addView(headerRow)
        parent.addView(seekBar)
    }

    private fun addSwitchRow(
        parent: LinearLayout,
        title: String,
        initial: Boolean,
        onToggle: (Boolean) -> Unit,
    ) {
        val sw = SwitchCompat(this).apply {
            isChecked = initial
            isClickable = false
            isFocusable = false
        }
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            minimumHeight = dp(48f)
            setPadding(0, dp(4f), 0, dp(4f))
            isClickable = true
            isFocusable = true
            setOnClickListener {
                val next = !sw.isChecked
                sw.isChecked = next
                onToggle(next)
            }
        }
        val titleTv = TextView(this).apply {
            text = title
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 14.5f)
            setTextColor(palette.textPrimary)
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginEnd = dp(12f)
            }
        }
        row.addView(titleTv)
        row.addView(sw)
        parent.addView(row)
    }

    private fun makeActionButton(
        label: String,
        style: ButtonHierarchy,
        trailingChevron: Boolean,
        onClick: () -> Unit,
    ): Button {
        val fill: Int
        val fg: Int
        val stroke: Int
        when (style) {
            ButtonHierarchy.PRIMARY -> {
                fill = palette.keyAccentBg
                fg = palette.keyAccentText
                stroke = Color.TRANSPARENT
            }
            ButtonHierarchy.SECONDARY_STRONG -> {
                fill = palette.keyAlphaBg
                fg = palette.textPrimary
                stroke = palette.barDivider
            }
            ButtonHierarchy.GHOST -> {
                fill = Color.TRANSPARENT
                fg = palette.textSecondary
                stroke = palette.barDivider
            }
            ButtonHierarchy.DESTRUCTIVE_SUBTLE -> {
                fill = Color.TRANSPARENT
                fg = Color.parseColor(if (palette.isDark) "#F97066" else "#B42318")
                stroke = palette.barDivider
            }
        }

        return Button(this).apply {
            text = if (trailingChevron) "$label  ›" else label
            isAllCaps = false
            stateListAnimator = null
            typeface = mediumTypeface
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
            setTextColor(fg)
            minHeight = dp(46f)
            background = roundedBox(fill, dp(9f), stroke)
            setPadding(dp(14f), dp(10f), dp(14f), dp(10f))
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply {
                topMargin = if (style == ButtonHierarchy.DESTRUCTIVE_SUBTLE) dp(12f) else dp(8f)
            }
            setOnClickListener { onClick() }
        }
    }

    private fun refreshImeActivationStatus() {
        if (!::activationContainer.isInitialized) return
        val imm = getSystemService(InputMethodManager::class.java)
        val isEnabled = imm?.enabledInputMethodList?.any { it.packageName == packageName } == true
        val defaultIme = Settings.Secure.getString(contentResolver, Settings.Secure.DEFAULT_INPUT_METHOD) ?: ""
        val isSelected = defaultIme.startsWith("$packageName/")

        activationContainer.removeAllViews()

        if (isEnabled && isSelected) {
            val readyBanner = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                minimumHeight = dp(46f)
                background = roundedBox(palette.statusOkBg, dp(12f), palette.statusOkFg)
                setPadding(dp(14f), dp(10f), dp(14f), dp(10f))
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                ).apply {
                    bottomMargin = dp(12f)
                }
                setOnClickListener {
                    getSystemService(InputMethodManager::class.java)?.showInputMethodPicker()
                }
            }
            val checkIcon = ImageView(this).apply {
                setImageDrawable(TigerIcons.drawable(this@MainActivity, TigerIcon.CHECK, palette.statusOkFg, sizeDp = 16f))
                layoutParams = LinearLayout.LayoutParams(dp(16f), dp(16f)).apply { marginEnd = dp(8f) }
            }
            val statusTv = TextView(this).apply {
                text = "已设为默认输入法"
                typeface = mediumTypeface
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
                setTextColor(palette.statusOkFg)
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
            }
            val switchTv = TextView(this).apply {
                text = "切换 ›"
                typeface = mediumTypeface
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
                setTextColor(palette.statusOkFg)
            }
            readyBanner.addView(checkIcon)
            readyBanner.addView(statusTv)
            readyBanner.addView(switchTv)
            activationContainer.addView(readyBanner)
            return
        }

        val setupCard = makeCard("启用键盘")
        setupCard.addView(
            makeActionButton(
                label = if (isEnabled) "1. 已启用虎码混输" else "1. 启用虎码混输",
                style = if (!isEnabled) ButtonHierarchy.PRIMARY else ButtonHierarchy.GHOST,
                trailingChevron = !isEnabled,
            ) {
                startActivity(Intent(Settings.ACTION_INPUT_METHOD_SETTINGS))
            }
        )
        setupCard.addView(
            makeActionButton(
                label = "2. 设为默认输入法",
                style = if (isEnabled && !isSelected) ButtonHierarchy.PRIMARY else ButtonHierarchy.SECONDARY_STRONG,
                trailingChevron = isEnabled && !isSelected,
            ) {
                getSystemService(InputMethodManager::class.java)?.showInputMethodPicker()
            }
        )
        activationContainer.addView(setupCard)
    }

    private fun renderEngineState(state: EngineRuntimeState) {
        if (!::engineSummaryTv.isInitialized) return
        modelBadgesContainer.removeAllViews()
        when (state) {
            EngineRuntimeState.Uninitialized, EngineRuntimeState.Loading -> {
                engineSummaryTv.text = "加载中…"
            }
            is EngineRuntimeState.Ready -> {
                val s = state.status.stats
                val nf = NumberFormat.getIntegerInstance()
                engineSummaryTv.text =
                    "${nf.format(s.tigerCharCount)} 字 · ${nf.format(s.enWordCount)} 英文词 · ${nf.format(s.zhPhraseCount)} 词组"
                val fgText = if (s.hasFivegram) (s.fivegramModel ?: "五阶模型") else "内置 3-gram"
                modelBadgesContainer.addView(makeModelTag(fgText, active = s.hasFivegram))
                if (s.hasNeural) {
                    modelBadgesContainer.addView(makeModelTag(s.neuralModel ?: "神经模型", active = true))
                }
            }
            is EngineRuntimeState.Failed -> {
                engineSummaryTv.text = "加载失败：${state.message}"
            }
        }
    }

    private fun makeModelTag(text: String, active: Boolean): View {
        return TextView(this).apply {
            this.text = text
            typeface = mediumTypeface
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            setTextColor(if (active) palette.statusOkFg else palette.textSecondary)
            background = roundedBox(
                if (active) palette.statusOkBg else palette.keyFuncBg,
                dp(6f),
                Color.TRANSPARENT,
            )
            setPadding(dp(8f), dp(4f), dp(8f), dp(4f))
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply {
                marginEnd = dp(6f)
            }
        }
    }

    private fun previewHaptic(strength: Int) {
        if (strength <= 0) return
        val vibrator: Vibrator? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            getSystemService(VibratorManager::class.java)?.defaultVibrator
        } else {
            @Suppress("DEPRECATION")
            getSystemService(Vibrator::class.java)
        }
        when (strength) {
            1 -> {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q && vibrator?.hasVibrator() == true) {
                    vibrator.vibrate(VibrationEffect.createPredefined(VibrationEffect.EFFECT_TICK))
                } else {
                    window.decorView.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                }
            }
            3 -> {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q && vibrator?.hasVibrator() == true) {
                    vibrator.vibrate(VibrationEffect.createPredefined(VibrationEffect.EFFECT_CLICK))
                } else {
                    window.decorView.performHapticFeedback(HapticFeedbackConstants.KEYBOARD_TAP)
                }
            }
            else -> window.decorView.performHapticFeedback(HapticFeedbackConstants.KEYBOARD_TAP)
        }
    }

    private fun userModelsDir(): File = File(File(filesDir, "user"), "models")

    private fun refreshCustomModelsButton() {
        if (!::resetCustomModelsBtn.isInitialized) return
        val hasCustom = userModelsDir().listFiles()?.any { it.isFile } == true
        resetCustomModelsBtn.visibility = if (hasCustom) View.VISIBLE else View.GONE
    }

    private fun importExternalModelFile(uri: Uri) {
        val fileName = resolveDisplayName(uri) ?: run {
            Toast.makeText(this, "无法读取文件名", Toast.LENGTH_SHORT).show()
            return
        }
        if (!fileName.endsWith(".bin") && !fileName.endsWith(".tgrnn")) {
            Toast.makeText(this, "请选择 .bin 或 .tgrnn 模型文件", Toast.LENGTH_LONG).show()
            return
        }

        Toast.makeText(this, "正在导入 $fileName…", Toast.LENGTH_SHORT).show()
        lifecycleScope.launch {
            val result = withContext(Dispatchers.IO) {
                runCatching {
                    val modelsDir = userModelsDir().apply { mkdirs() }
                    val dest = File(modelsDir, fileName)
                    val tmp = File(modelsDir, "$fileName.tmp")
                    contentResolver.openInputStream(uri)?.use { input ->
                        tmp.outputStream().use { out -> input.copyTo(out, 128 * 1024) }
                    } ?: error("无法读取文件")
                    if (dest.exists()) dest.delete()
                    if (!tmp.renameTo(dest)) {
                        tmp.copyTo(dest, overwrite = true)
                        tmp.delete()
                    }
                }
            }
            result.onSuccess {
                TigerEngineManager.reloadSuspend(this@MainActivity)
                refreshCustomModelsButton()
                Toast.makeText(this@MainActivity, "已导入 $fileName", Toast.LENGTH_SHORT).show()
            }.onFailure { err ->
                Toast.makeText(this@MainActivity, "导入失败：${err.message}", Toast.LENGTH_LONG).show()
            }
        }
    }

    private fun clearImportedModels() {
        lifecycleScope.launch {
            withContext(Dispatchers.IO) {
                userModelsDir().listFiles()?.forEach { it.delete() }
            }
            TigerEngineManager.reloadSuspend(this@MainActivity)
            refreshCustomModelsButton()
            Toast.makeText(this@MainActivity, "已恢复内置模型", Toast.LENGTH_SHORT).show()
        }
    }

    private fun resolveDisplayName(uri: Uri): String? {
        contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) {
                val idx = c.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                if (idx >= 0) return c.getString(idx)
            }
        }
        return uri.lastPathSegment?.substringAfterLast('/')
    }

    private fun roundedBox(
        fill: Int,
        radiusPx: Int,
        stroke: Int,
        strokePx: Int = hairlinePx(),
    ): GradientDrawable {
        return GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = radiusPx.toFloat()
            setColor(fill)
            if (stroke != Color.TRANSPARENT) {
                setStroke(max(1, strokePx), stroke)
            }
        }
    }
}
