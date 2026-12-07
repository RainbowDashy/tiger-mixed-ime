package com.tigerime.android.ui.settings

import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import android.provider.Settings
import android.text.Editable
import android.text.TextWatcher
import android.util.TypedValue
import android.view.Gravity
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
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import com.tigerime.android.bridge.EngineRuntimeState
import com.tigerime.android.bridge.TigerEngineManager
import com.tigerime.android.bridge.TigerPreferences
import com.tigerime.android.ui.applySystemAndImeInsets
import com.tigerime.android.ui.configureEdgeToEdgeBars
import com.tigerime.android.ui.dp
import com.tigerime.android.ui.hairlinePx
import com.tigerime.android.ui.icons.TigerIcon
import com.tigerime.android.ui.icons.TigerIcons
import com.tigerime.android.ui.mediumSans
import com.tigerime.android.ui.performImeHaptic
import com.tigerime.android.ui.pressableBox
import com.tigerime.android.ui.roundedBox
import com.tigerime.android.ui.theme.KeyboardPalette
import com.tigerime.android.ui.theme.KeyboardTheme
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.text.NumberFormat
import java.util.Locale

class MainActivity : AppCompatActivity() {

    private lateinit var prefs: TigerPreferences
    private lateinit var palette: KeyboardPalette
    private lateinit var rootScroll: ScrollView
    private lateinit var activationContainer: LinearLayout
    private lateinit var engineSummaryTv: TextView
    private lateinit var modelBadgesContainer: LinearLayout
    private lateinit var resetCustomModelsBtn: Button

    private val importModelLauncher = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) importExternalModelFile(uri)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        prefs = TigerPreferences(this)
        palette = KeyboardTheme.resolve(this, prefs.themeMode)
        TigerEngineManager.ensureLoadedAsync(this)
        rebuildScreen(0)

        lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                TigerEngineManager.state.collectLatest { renderEngineState(it) }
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
        if (hasFocus) refreshImeActivationStatus()
    }

    private fun matchWrap(topDp: Float = 0f, bottomDp: Float = 0f) =
        LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
            if (topDp > 0f) topMargin = dp(topDp)
            if (bottomDp > 0f) bottomMargin = dp(bottomDp)
        }

    private fun rebuildScreen(preserveScrollY: Int) {
        palette = KeyboardTheme.resolve(this, prefs.themeMode)
        configureEdgeToEdgeBars(palette.isDark)
        setContentView(buildContentView())
        renderEngineState(TigerEngineManager.state.value)
        refreshImeActivationStatus()
        refreshCustomModelsButton()
        if (preserveScrollY > 0) rootScroll.post { rootScroll.scrollTo(0, preserveScrollY) }
    }

    private fun buildContentView(): View {
        rootScroll = ScrollView(this).apply {
            setBackgroundColor(palette.keyboardBg)
            overScrollMode = View.OVER_SCROLL_IF_CONTENT_SCROLLS
            layoutParams = ViewGroup.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
        }
        val container = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16f), dp(20f), dp(16f), dp(32f))
            applySystemAndImeInsets(dp(16f), dp(18f), dp(16f), dp(28f))
        }
        rootScroll.addView(container)

        container.addView(TextView(this).apply {
            text = "虎码混输"; typeface = Typeface.DEFAULT_BOLD; letterSpacing = -0.015f
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 24f); setTextColor(palette.textPrimary)
            setPadding(0, 0, 0, dp(14f))
        })

        activationContainer = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; layoutParams = matchWrap() }
        container.addView(activationContainer)

        val testInput = EditText(this).apply {
            hint = "点此试打…"
            setHintTextColor(palette.textHint); setTextColor(palette.textPrimary)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 16f); minLines = 2; gravity = Gravity.TOP or Gravity.START
            setPadding(dp(14f), dp(12f), dp(48f), dp(12f))
            background = roundedBox(palette.barBg, dp(14f), palette.barDivider, hairlinePx())
            setOnFocusChangeListener { v, hasFocus ->
                v.background = roundedBox(
                    palette.barBg, dp(14f),
                    if (hasFocus) palette.accentPrimary else palette.barDivider,
                    if (hasFocus) dp(1.5f) else hairlinePx(),
                )
            }
        }
        val clearInputBtn = FrameLayout(this).apply {
            contentDescription = "清空试打内容"; visibility = View.GONE
            layoutParams = FrameLayout.LayoutParams(dp(44f), dp(44f), Gravity.TOP or Gravity.END).apply {
                topMargin = dp(2f); marginEnd = dp(2f)
            }
            background = pressableBox(Color.TRANSPARENT, palette.candidatePressedBg, dp(22f), overlayPressed = true)
            addView(ImageView(this@MainActivity).apply {
                setImageDrawable(TigerIcons.drawable(this@MainActivity, TigerIcon.CLOSE, palette.textHint, sizeDp = 15f))
                layoutParams = FrameLayout.LayoutParams(dp(15f), dp(15f), Gravity.CENTER)
            })
            setOnClickListener { testInput.setText("") }
        }
        testInput.addTextChangedListener(object : TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) {}
            override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) {
                clearInputBtn.visibility = if (s.isNullOrEmpty()) View.GONE else View.VISIBLE
            }
            override fun afterTextChanged(s: Editable?) {}
        })
        container.addView(FrameLayout(this).apply {
            layoutParams = matchWrap(bottomDp = 14f)
            addView(testInput); addView(clearInputBtn)
        })

        val uiCard = makeCard("键盘与外观")
        addSectionCaption(uiCard, "主题")
        val themeOptions = buildList {
            add("system" to "系统")
            if (KeyboardTheme.supportsDynamicColor()) add("dynamic" to "动态")
            add("light" to "浅色"); add("dark" to "深色"); add("oled" to "纯黑")
        }
        uiCard.addView(buildSegmentedSelector(themeOptions, prefs.themeMode) { chosen ->
            if (prefs.themeMode != chosen) {
                val y = rootScroll.scrollY
                prefs.themeMode = chosen
                rebuildScreen(y)
            }
        })

        addSectionCaption(uiCard, "振动", 12f)
        uiCard.addView(buildSegmentedSelector(
            listOf("0" to "关", "1" to "轻", "2" to "标准", "3" to "清脆"),
            prefs.hapticStrength.toString(),
        ) { chosen ->
            val level = chosen.toIntOrNull() ?: 2
            prefs.hapticStrength = level
            performImeHaptic(window.decorView, level)
        })

        addSectionCaption(uiCard, "单手", 12f)
        uiCard.addView(buildSegmentedSelector(
            listOf("off" to "关闭", "left" to "左手", "right" to "右手"), prefs.oneHandedMode,
        ) { prefs.oneHandedMode = it })

        addHairlineDivider(uiCard)
        addSliderRow(uiCard, "键盘高度", "dp", 185, 300, 224, prefs.keyboardHeightDp) { prefs.keyboardHeightDp = it }
        addSliderRow(uiCard, "底部边距", "dp", 0, 36, 4, prefs.bottomOffsetDp) { prefs.bottomOffsetDp = it }
        addSliderRow(uiCard, "长按延时", "ms", 180, 480, 260, prefs.longPressDelayMs) { prefs.longPressDelayMs = it }

        addHairlineDivider(uiCard)
        addSwitchRow(uiCard, "数字行", prefs.showNumberRow) { prefs.showNumberRow = it }
        addSwitchRow(uiCard, "按键气泡", prefs.keyPopupEnabled) { prefs.keyPopupEnabled = it }
        addSwitchRow(uiCard, "按键音", prefs.soundOnKeypress) { prefs.soundOnKeypress = it }
        addSwitchRow(uiCard, "输入框内嵌预编辑", prefs.inlineComposingText) { prefs.inlineComposingText = it }
        container.addView(uiCard)

        val engineCard = makeCard("输入与词库")
        engineSummaryTv = TextView(this).apply {
            text = "加载中…"; fontFeatureSettings = "tnum"
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f); setTextColor(palette.textSecondary)
        }
        modelBadgesContainer = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL
            setPadding(0, dp(8f), 0, dp(10f))
        }
        resetCustomModelsBtn = makeActionButton("恢复内置模型", ButtonHierarchy.DESTRUCTIVE_SUBTLE, false) { clearImportedModels() }
        engineCard.apply {
            addView(engineSummaryTv); addView(modelBadgesContainer)
            addView(makeActionButton("输入方案、短语与备份", ButtonHierarchy.SECONDARY_STRONG, true) {
                startActivity(Intent(this@MainActivity, EngineSettingsActivity::class.java))
            })
            addView(makeActionButton("导入模型 (.bin / .tgrnn)", ButtonHierarchy.GHOST, false) {
                importModelLauncher.launch(arrayOf("*/*"))
            })
            addView(resetCustomModelsBtn)
        }
        container.addView(engineCard)
        return rootScroll
    }

    private enum class ButtonHierarchy { PRIMARY, SECONDARY_STRONG, GHOST, DESTRUCTIVE_SUBTLE }

    private fun makeCard(title: String): LinearLayout = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        background = roundedBox(palette.barBg, dp(16f), palette.barDivider, hairlinePx())
        setPadding(dp(15f), dp(15f), dp(15f), dp(15f))
        layoutParams = matchWrap(bottomDp = 14f)
        addView(TextView(this@MainActivity).apply {
            text = title; typeface = Typeface.DEFAULT_BOLD
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 15.5f); setTextColor(palette.textPrimary)
            setPadding(0, 0, 0, dp(10f))
        })
    }

    private fun addSectionCaption(parent: LinearLayout, label: String, topPadDp: Float = 2f) {
        parent.addView(TextView(this).apply {
            text = label; typeface = mediumSans
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f); setTextColor(palette.textSecondary)
            setPadding(0, dp(topPadDp), 0, dp(6f))
        })
    }

    private fun addHairlineDivider(parent: LinearLayout) {
        parent.addView(View(this).apply {
            setBackgroundColor(palette.hairlineDivider)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, hairlinePx()).apply {
                topMargin = dp(12f); bottomMargin = dp(8f)
            }
        })
    }

    private fun buildSegmentedSelector(
        options: List<Pair<String, String>>, selectedKey: String, onSelect: (String) -> Unit,
    ): View {
        val track = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            background = roundedBox(palette.keyboardBg, dp(10f), palette.barDivider, hairlinePx())
            setPadding(dp(3f), dp(3f), dp(3f), dp(3f))
        }
        val pills = ArrayList<Pair<String, TextView>>(options.size)
        fun restyle(activeKey: String) {
            for ((k, tv) in pills) {
                val active = k == activeKey
                tv.isSelected = active
                tv.setTextColor(if (active) palette.accentPrimary else palette.textSecondary)
                tv.background = if (active) {
                    pressableBox(palette.barBg, palette.candidatePressedBg, dp(7f), palette.accentPrimary, hairlinePx(), overlayPressed = true)
                } else {
                    pressableBox(Color.TRANSPARENT, palette.candidatePressedBg, dp(7f), overlayPressed = true)
                }
            }
        }
        for ((key, label) in options) {
            val pill = TextView(this).apply {
                text = label; typeface = mediumSans; gravity = Gravity.CENTER
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
                minHeight = dp(44f); minWidth = dp(56f)
                setPadding(dp(13f), dp(8f), dp(13f), dp(8f))
                setOnClickListener { restyle(key); onSelect(key) }
            }
            pills.add(key to pill)
            track.addView(pill)
        }
        restyle(selectedKey)
        return HorizontalScrollView(this).apply {
            isHorizontalScrollBarEnabled = false; overScrollMode = View.OVER_SCROLL_NEVER
            layoutParams = matchWrap()
            addView(track)
        }
    }

    private fun addSliderRow(
        parent: LinearLayout, title: String, unit: String,
        minVal: Int, maxVal: Int, defaultVal: Int, currentVal: Int, onChange: (Int) -> Unit,
    ) {
        val valueTv = TextView(this).apply {
            text = "$currentVal $unit"; fontFeatureSettings = "tnum"; typeface = mediumSans
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f); setTextColor(palette.accentPrimary)
        }
        lateinit var seekBar: SeekBar
        val resetTv = TextView(this).apply {
            text = "重置"; contentDescription = "重置$title"; typeface = mediumSans; gravity = Gravity.CENTER
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f); setTextColor(palette.textHint)
            minHeight = dp(44f); minWidth = dp(48f); setPadding(dp(10f), 0, dp(6f), 0)
            background = pressableBox(Color.TRANSPARENT, palette.candidatePressedBg, dp(8f), overlayPressed = true)
            visibility = if (currentVal != defaultVal) View.VISIBLE else View.GONE
            setOnClickListener { seekBar.progress = defaultVal - minVal; onChange(defaultVal); visibility = View.GONE }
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
        parent.addView(LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL; minimumHeight = dp(44f)
            addView(TextView(this@MainActivity).apply {
                text = title; setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f); setTextColor(palette.textPrimary)
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
            })
            addView(valueTv); addView(resetTv)
        })
        parent.addView(seekBar)
    }

    private fun addSwitchRow(parent: LinearLayout, title: String, initial: Boolean, onToggle: (Boolean) -> Unit) {
        val sw = SwitchCompat(this).apply { isChecked = initial; isClickable = false; isFocusable = false }
        parent.addView(LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL; minimumHeight = dp(48f)
            setPadding(dp(4f), dp(4f), dp(4f), dp(4f))
            background = pressableBox(Color.TRANSPARENT, palette.candidatePressedBg, dp(8f), overlayPressed = true)
            setOnClickListener { val next = !sw.isChecked; sw.isChecked = next; onToggle(next) }
            addView(TextView(this@MainActivity).apply {
                text = title; setTextSize(TypedValue.COMPLEX_UNIT_SP, 14.5f); setTextColor(palette.textPrimary)
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(12f) }
            })
            addView(sw)
        })
    }

    private fun makeActionButton(
        label: String, style: ButtonHierarchy, trailingChevron: Boolean, onClick: () -> Unit,
    ): Button {
        val (fill, pressed, fg, stroke) = when (style) {
            ButtonHierarchy.PRIMARY -> listOf(palette.keyAccentBg, palette.keyAccentPressedBg, palette.keyAccentText, Color.TRANSPARENT)
            ButtonHierarchy.SECONDARY_STRONG -> listOf(palette.keyAlphaBg, palette.keyAlphaPressedBg, palette.textPrimary, palette.barDivider)
            ButtonHierarchy.GHOST -> listOf(Color.TRANSPARENT, palette.candidatePressedBg, palette.textSecondary, palette.barDivider)
            ButtonHierarchy.DESTRUCTIVE_SUBTLE -> listOf(
                Color.TRANSPARENT, palette.candidatePressedBg,
                Color.parseColor(if (palette.isDark) "#F97066" else "#B42318"), palette.barDivider,
            )
        }
        return Button(this).apply {
            text = if (trailingChevron) "$label  ›" else label
            isAllCaps = false; stateListAnimator = null; typeface = mediumSans
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f); setTextColor(fg); minHeight = dp(46f)
            background = pressableBox(fill, pressed, dp(9f), stroke, hairlinePx())
            setPadding(dp(14f), dp(10f), dp(14f), dp(10f))
            layoutParams = matchWrap(topDp = if (style == ButtonHierarchy.DESTRUCTIVE_SUBTLE) 12f else 8f)
            setOnClickListener { onClick() }
        }
    }

    private fun refreshImeActivationStatus() {
        val imm = getSystemService(InputMethodManager::class.java)
        val isEnabled = imm?.enabledInputMethodList?.any { it.packageName == packageName } == true
        val defaultIme = Settings.Secure.getString(contentResolver, Settings.Secure.DEFAULT_INPUT_METHOD) ?: ""
        val isSelected = defaultIme.startsWith("$packageName/")

        activationContainer.removeAllViews()
        if (isEnabled && isSelected) {
            activationContainer.addView(LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL; minimumHeight = dp(46f)
                background = pressableBox(palette.statusOkBg, palette.candidatePressedBg, dp(12f), palette.statusOkFg, hairlinePx(), overlayPressed = true)
                setPadding(dp(14f), dp(10f), dp(14f), dp(10f))
                layoutParams = matchWrap(bottomDp = 12f)
                setOnClickListener { getSystemService(InputMethodManager::class.java)?.showInputMethodPicker() }
                addView(ImageView(this@MainActivity).apply {
                    setImageDrawable(TigerIcons.drawable(this@MainActivity, TigerIcon.CHECK, palette.statusOkFg, sizeDp = 16f))
                    layoutParams = LinearLayout.LayoutParams(dp(16f), dp(16f)).apply { marginEnd = dp(8f) }
                })
                addView(TextView(this@MainActivity).apply {
                    text = "已设为默认输入法"; typeface = mediumSans
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f); setTextColor(palette.statusOkFg)
                    layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
                })
                addView(TextView(this@MainActivity).apply {
                    text = "切换 ›"; typeface = mediumSans
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f); setTextColor(palette.statusOkFg)
                })
            })
            return
        }

        val setupCard = makeCard("启用键盘")
        setupCard.addView(makeActionButton(
            if (isEnabled) "1. 已启用虎码混输" else "1. 启用虎码混输",
            if (!isEnabled) ButtonHierarchy.PRIMARY else ButtonHierarchy.GHOST,
            !isEnabled,
        ) { startActivity(Intent(Settings.ACTION_INPUT_METHOD_SETTINGS)) })
        setupCard.addView(makeActionButton(
            "2. 设为默认输入法",
            if (isEnabled && !isSelected) ButtonHierarchy.PRIMARY else ButtonHierarchy.SECONDARY_STRONG,
            isEnabled && !isSelected,
        ) { getSystemService(InputMethodManager::class.java)?.showInputMethodPicker() })
        activationContainer.addView(setupCard)
    }

    private fun renderEngineState(state: EngineRuntimeState) {
        modelBadgesContainer.removeAllViews()
        when (state) {
            EngineRuntimeState.Uninitialized, EngineRuntimeState.Loading -> engineSummaryTv.text = "加载中…"
            is EngineRuntimeState.Ready -> {
                val s = state.status.stats
                val nf = NumberFormat.getIntegerInstance()
                engineSummaryTv.text = "${nf.format(s.tigerCharCount)} 字 · ${nf.format(s.enWordCount)} 英文词 · ${nf.format(s.zhPhraseCount)} 词组"
                modelBadgesContainer.addView(makeModelTag(if (s.hasFivegram) (s.fivegramModel ?: "五阶模型") else "内置 3-gram", s.hasFivegram))
                if (s.hasNeural) modelBadgesContainer.addView(makeModelTag(s.neuralModel ?: "神经模型", true))
            }
            is EngineRuntimeState.Failed -> engineSummaryTv.text = "加载失败：${state.message}"
        }
    }

    private fun makeModelTag(text: String, active: Boolean): View = TextView(this).apply {
        this.text = text; typeface = mediumSans
        setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
        setTextColor(if (active) palette.statusOkFg else palette.textSecondary)
        background = roundedBox(if (active) palette.statusOkBg else palette.keyFuncBg, dp(6f))
        setPadding(dp(8f), dp(4f), dp(8f), dp(4f))
        layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply { marginEnd = dp(6f) }
    }

    private fun userModelsDir(): File = File(File(filesDir, "user"), "models")

    private fun refreshCustomModelsButton() {
        val hasCustom = userModelsDir().listFiles()?.any { f ->
            f.isFile && !f.name.endsWith(".tmp") && (
                f.name.lowercase(Locale.ROOT).endsWith(".bin") ||
                    f.name.lowercase(Locale.ROOT).endsWith(".tgrnn")
                )
        } == true
        resetCustomModelsBtn.visibility = if (hasCustom) View.VISIBLE else View.GONE
    }

    private fun importExternalModelFile(uri: Uri) {
        val rawName = resolveDisplayName(uri) ?: run {
            Toast.makeText(this, "无法读取文件名", Toast.LENGTH_SHORT).show()
            return
        }
        val cleanName = File(rawName.trim()).name
        if (cleanName.isEmpty() || cleanName == "." || cleanName == "..") {
            Toast.makeText(this, "无效的模型文件名", Toast.LENGTH_SHORT).show()
            return
        }
        val lower = cleanName.lowercase(Locale.ROOT)
        val ext = when {
            lower.endsWith(".bin") && lower.length > 4 -> ".bin"
            lower.endsWith(".tgrnn") && lower.length > 6 -> ".tgrnn"
            else -> {
                Toast.makeText(this, "请选择 .bin 或 .tgrnn 模型文件", Toast.LENGTH_LONG).show()
                return
            }
        }
        Toast.makeText(this, "正在导入 $cleanName…", Toast.LENGTH_SHORT).show()
        lifecycleScope.launch {
            val copyResult = withContext(Dispatchers.IO) {
                runCatching {
                    val modelsDir = userModelsDir().apply { mkdirs() }
                    val dest = File(modelsDir, cleanName)
                    val tmp = File(modelsDir, "$cleanName.tmp")
                    contentResolver.openInputStream(uri)?.use { input ->
                        tmp.outputStream().use { out ->
                            input.copyTo(out, 128 * 1024)
                            out.fd.sync()
                        }
                    } ?: error("无法读取文件")
                    modelsDir.listFiles()?.forEach { existing ->
                        if (existing.isFile && existing != tmp && existing.name.lowercase(Locale.ROOT).endsWith(ext)) {
                            existing.delete()
                        }
                    }
                    if (dest.exists()) dest.delete()
                    if (!tmp.renameTo(dest)) {
                        tmp.copyTo(dest, overwrite = true)
                        tmp.delete()
                    }
                    dest
                }
            }
            copyResult.onSuccess { importedFile ->
                val reloadRes = TigerEngineManager.reloadSuspend(this@MainActivity)
                reloadRes.onSuccess {
                    refreshCustomModelsButton()
                    Toast.makeText(this@MainActivity, "已导入 $cleanName", Toast.LENGTH_SHORT).show()
                }.onFailure { err ->
                    withContext(Dispatchers.IO) { runCatching { importedFile.delete() } }
                    TigerEngineManager.reloadSuspend(this@MainActivity)
                    refreshCustomModelsButton()
                    Toast.makeText(this@MainActivity, "模型加载失败：${err.message}", Toast.LENGTH_LONG).show()
                }
            }.onFailure { err ->
                refreshCustomModelsButton()
                Toast.makeText(this@MainActivity, "导入失败：${err.message}", Toast.LENGTH_LONG).show()
            }
        }
    }

    private fun clearImportedModels() {
        lifecycleScope.launch {
            withContext(Dispatchers.IO) { userModelsDir().listFiles()?.forEach { it.delete() } }
            val reloadRes = TigerEngineManager.reloadSuspend(this@MainActivity)
            refreshCustomModelsButton()
            reloadRes
                .onSuccess { Toast.makeText(this@MainActivity, "已恢复内置模型", Toast.LENGTH_SHORT).show() }
                .onFailure { Toast.makeText(this@MainActivity, "重新加载失败：${it.message}", Toast.LENGTH_LONG).show() }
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
}
