package com.tigerime.android.ui.settings

import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import android.provider.Settings
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.view.inputmethod.InputMethodManager
import android.widget.Button
import android.widget.EditText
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
import com.tigerime.android.ui.theme.KeyboardPalette
import com.tigerime.android.ui.theme.KeyboardTheme
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

class MainActivity : AppCompatActivity() {

    private lateinit var prefs: TigerPreferences
    private lateinit var palette: KeyboardPalette

    private lateinit var step1Badge: TextView
    private lateinit var step2Badge: TextView
    private lateinit var engineSummaryTv: TextView
    private lateinit var modelBadgesTv: TextView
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

        setContentView(buildContentView())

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

    private fun buildContentView(): View {
        val scroll = ScrollView(this).apply {
            setBackgroundColor(palette.keyboardBg)
            layoutParams = ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT,
            )
        }

        val container = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16f), dp(20f), dp(16f), dp(32f))
        }
        scroll.addView(container)

        ViewCompat.setOnApplyWindowInsetsListener(container) { view, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            view.setPadding(dp(16f) + bars.left, bars.top + dp(16f), dp(16f) + bars.right, bars.bottom + dp(28f))
            insets
        }

        // Header
        val titleTv = TextView(this).apply {
            text = "虎码混输整句 · Android"
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 22f)
            setTextColor(palette.textPrimary)
            typeface = Typeface.DEFAULT_BOLD
        }
        val subtitleTv = TextView(this).apply {
            text = "零联网权限 · 纯本地安全 Rust 解码引擎 · 内置 TGRLM04 五阶与 Qwen-BPE-8L 神经重排"
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            setTextColor(palette.textSecondary)
            setPadding(0, dp(4f), 0, dp(14f))
        }
        container.addView(titleTv)
        container.addView(subtitleTv)

        // Card 1: 2-Step Activation
        val setupCard = makeCard("启用与切换向导")
        step1Badge = makeStatusRow(
            parent = setupCard,
            buttonLabel = "1. 在系统设置中启用输入法",
            onClick = { startActivity(Intent(Settings.ACTION_INPUT_METHOD_SETTINGS)) },
        )
        step2Badge = makeStatusRow(
            parent = setupCard,
            buttonLabel = "2. 切换默认输入法为『虎码混输』",
            onClick = {
                getSystemService(InputMethodManager::class.java)?.showInputMethodPicker()
            },
        )
        container.addView(setupCard)

        // Card 2: Live Practice Sandbox
        val testCard = makeCard("实打体验区（方案 A 键位与手势）")
        val hintTv = TextView(this).apply {
            text = "• 2码整句：tutyzhmnxhgjyjjuabziwigg → 我用虎码整句输入效率很高\n" +
                "• 空格两侧专设 [ ; ] 锁重/快符 与 [ ' ] 原样英文胶囊，上滑 [ a ] 或 [ ; ] 进入 ` 拼音拆根反查，左右滑空格移动光标，左滑退格清空预编辑。"
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            setTextColor(palette.textSecondary)
            setLineSpacing(dp(2f).toFloat(), 1f)
            setPadding(0, 0, 0, dp(10f))
        }
        val testInput = EditText(this).apply {
            hint = "点此呼出键盘试打（如 tuty'go' 或 `taotie）…"
            setHintTextColor(palette.textHint)
            setTextColor(palette.textPrimary)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 15.5f)
            minLines = 2
            gravity = Gravity.TOP or Gravity.START
            setPadding(dp(12f), dp(10f), dp(12f), dp(10f))
            background = roundedBox(palette.keyboardBg, dp(8f), palette.barDivider)
        }
        testCard.addView(hintTv)
        testCard.addView(testInput)
        container.addView(testCard)

        // Card 3: Engine & Models
        val engineCard = makeCard("词库、五阶与二阶段神经模型")
        engineSummaryTv = TextView(this).apply {
            text = "正在加载引擎状态…"
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            setTextColor(palette.textPrimary)
        }
        modelBadgesTv = TextView(this).apply {
            text = ""
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            setTextColor(palette.accentAmber)
            setPadding(0, dp(4f), 0, dp(10f))
        }
        val openAdvancedBtn = makeActionButton(
            label = "解码参数、自定义短语与 .tigersync 备份 →",
            primary = true,
        ) {
            startActivity(Intent(this, EngineSettingsActivity::class.java))
        }
        val importModelBtn = makeActionButton(
            label = "导入外部高阶模型 (.bin / .tgrnn)",
            primary = false,
        ) {
            importModelLauncher.launch(arrayOf("*/*"))
        }
        resetCustomModelsBtn = makeActionButton(
            label = "移除外部导入模型（恢复内置 TGRLM04 + Qwen-8L）",
            primary = false,
        ) {
            clearImportedModels()
        }
        engineCard.addView(engineSummaryTv)
        engineCard.addView(modelBadgesTv)
        engineCard.addView(openAdvancedBtn)
        engineCard.addView(importModelBtn)
        engineCard.addView(resetCustomModelsBtn)
        container.addView(engineCard)

        // Card 4: Touch Keyboard UI Preferences
        val uiCard = makeCard("触控键盘外观与手感")

        // Theme cycling button
        val themeValueTv = TextView(this).apply {
            text = formatThemeLabel(prefs.themeMode)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            setTextColor(palette.accentAmber)
        }
        val themeRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, dp(6f), 0, dp(10f))
            val lbl = TextView(this@MainActivity).apply {
                text = "键盘主题（点击切换）"
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
                setTextColor(palette.textPrimary)
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
            }
            addView(lbl)
            addView(themeValueTv)
            setOnClickListener {
                val next = when (prefs.themeMode) {
                    "system" -> "dark"
                    "dark" -> "light"
                    else -> "system"
                }
                prefs.themeMode = next
                recreate()
            }
        }
        uiCard.addView(themeRow)

        // Keyboard height slider
        val heightLabel = TextView(this).apply {
            text = "键盘区高度：${prefs.keyboardHeightDp} dp"
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
            setTextColor(palette.textPrimary)
        }
        val heightSeek = SeekBar(this).apply {
            max = 290 - 185
            progress = prefs.keyboardHeightDp - 185
            setPadding(0, dp(6f), 0, dp(10f))
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                    val h = 185 + progress
                    heightLabel.text = "键盘区高度：$h dp"
                    if (fromUser) prefs.keyboardHeightDp = h
                }
                override fun onStartTrackingTouch(seekBar: SeekBar?) {}
                override fun onStopTrackingTouch(seekBar: SeekBar?) {}
            })
        }
        uiCard.addView(heightLabel)
        uiCard.addView(heightSeek)

        addSwitchRow(uiCard, "按键触觉振动反馈", prefs.hapticEnabled) { prefs.hapticEnabled = it }
        addSwitchRow(uiCard, "按键悬浮气泡预览（上滑实时预览符号）", prefs.keyPopupEnabled) { prefs.keyPopupEnabled = it }
        addSwitchRow(uiCard, "按键提示音", prefs.soundOnKeypress) { prefs.soundOnKeypress = it }
        addSwitchRow(
            uiCard,
            "应用内下划线预编辑（关闭则固定在键盘顶部栏，兼容性更稳）",
            prefs.inlineComposingText,
        ) { prefs.inlineComposingText = it }

        container.addView(uiCard)

        refreshImeActivationStatus()
        refreshCustomModelsButton()
        return scroll
    }

    private fun makeCard(title: String): LinearLayout {
        return LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = roundedBox(palette.barBg, dp(12f), palette.barDivider)
            setPadding(dp(14f), dp(14f), dp(14f), dp(14f))
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply {
                bottomMargin = dp(12f)
            }
            val header = TextView(this@MainActivity).apply {
                text = title
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f)
                setTextColor(palette.textPrimary)
                typeface = Typeface.DEFAULT_BOLD
                setPadding(0, 0, 0, dp(10f))
            }
            addView(header)
        }
    }

    private fun makeStatusRow(parent: LinearLayout, buttonLabel: String, onClick: () -> Unit): TextView {
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply {
                bottomMargin = dp(8f)
            }
        }
        val btn = Button(this).apply {
            text = buttonLabel
            isAllCaps = false
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            setTextColor(palette.textPrimary)
            background = roundedBox(palette.keyAlphaBg, dp(8f), palette.barDivider)
            setPadding(dp(12f), dp(6f), dp(12f), dp(6f))
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginEnd = dp(8f)
            }
            setOnClickListener { onClick() }
        }
        val badge = TextView(this).apply {
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            setPadding(dp(8f), dp(4f), dp(8f), dp(4f))
        }
        row.addView(btn)
        row.addView(badge)
        parent.addView(row)
        return badge
    }

    private fun makeActionButton(label: String, primary: Boolean, onClick: () -> Unit): Button {
        return Button(this).apply {
            text = label
            isAllCaps = false
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
            setTextColor(if (primary) palette.keyAccentText else palette.textPrimary)
            background = roundedBox(
                if (primary) palette.keyAccentBg else palette.keyAlphaBg,
                dp(8f),
                if (primary) palette.keyAccentBg else palette.barDivider,
            )
            setPadding(dp(12f), dp(8f), dp(12f), dp(8f))
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply {
                topMargin = dp(6f)
            }
            setOnClickListener { onClick() }
        }
    }

    private fun addSwitchRow(
        parent: LinearLayout,
        label: String,
        initial: Boolean,
        onToggle: (Boolean) -> Unit,
    ) {
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, dp(6f), 0, dp(6f))
        }
        val tv = TextView(this).apply {
            text = label
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
            setTextColor(palette.textPrimary)
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginEnd = dp(8f)
            }
        }
        val sw = SwitchCompat(this).apply {
            isChecked = initial
            setOnCheckedChangeListener { _, checked -> onToggle(checked) }
        }
        row.addView(tv)
        row.addView(sw)
        parent.addView(row)
    }

    private fun refreshImeActivationStatus() {
        val imm = getSystemService(InputMethodManager::class.java)
        val isEnabled = imm?.enabledInputMethodList?.any { it.packageName == packageName } == true
        val defaultIme = Settings.Secure.getString(contentResolver, Settings.Secure.DEFAULT_INPUT_METHOD) ?: ""
        val isSelected = defaultIme.startsWith("$packageName/")

        styleBadge(step1Badge, isEnabled, if (isEnabled) "已启用" else "待启用")
        styleBadge(step2Badge, isSelected, if (isSelected) "使用中" else "待切换")
    }

    private fun styleBadge(tv: TextView, ok: Boolean, label: String) {
        tv.text = label
        tv.setTextColor(if (ok) Color.parseColor("#10B981") else palette.accentAmber)
        tv.background = roundedBox(
            if (ok) Color.parseColor("#2210B981") else palette.accentAmberSoft,
            dp(6f),
            Color.TRANSPARENT,
        )
    }

    private fun renderEngineState(state: EngineRuntimeState) {
        when (state) {
            EngineRuntimeState.Uninitialized, EngineRuntimeState.Loading -> {
                engineSummaryTv.text = "正在解压并映射离线词库与神经模型…"
                modelBadgesTv.text = ""
            }
            is EngineRuntimeState.Ready -> {
                val s = state.status.stats
                engineSummaryTv.text =
                    "虎码 ${s.tigerCharCount} 字 (${s.tigerCodeEntries} 码) · 英文 ${s.enWordCount} 词 · 现代词组 ${s.zhPhraseCount}"
                val fg = if (s.hasFivegram) "五阶: ${s.fivegramModel ?: "已激活"}" else "五阶: 未挂载 (3-gram)"
                val nn = if (s.hasNeural) "神经重排: ${s.neuralModel ?: "已激活"}" else "神经重排: 未挂载"
                modelBadgesTv.text = "✓ $fg\n✓ $nn"
            }
            is EngineRuntimeState.Failed -> {
                engineSummaryTv.text = "引擎初始化异常: ${state.message}"
                modelBadgesTv.text = ""
            }
        }
    }

    private fun userModelsDir(): File = File(File(filesDir, "user"), "models")

    private fun refreshCustomModelsButton() {
        val hasCustom = userModelsDir().listFiles()?.any { it.isFile } == true
        resetCustomModelsBtn.visibility = if (hasCustom) View.VISIBLE else View.GONE
    }

    private fun importExternalModelFile(uri: Uri) {
        val fileName = resolveDisplayName(uri) ?: run {
            Toast.makeText(this, "无法读取文件名", Toast.LENGTH_SHORT).show()
            return
        }
        if (!fileName.endsWith(".bin") && !fileName.endsWith(".tgrnn")) {
            Toast.makeText(this, "请选择 .bin (五阶模型) 或 .tgrnn (神经重排模型) 文件", Toast.LENGTH_LONG).show()
            return
        }

        Toast.makeText(this, "正在导入 $fileName …", Toast.LENGTH_SHORT).show()
        lifecycleScope.launch {
            val result = withContext(Dispatchers.IO) {
                runCatching {
                    val modelsDir = userModelsDir().apply { mkdirs() }
                    val dest = File(modelsDir, fileName)
                    val tmp = File(modelsDir, "$fileName.tmp")
                    contentResolver.openInputStream(uri)?.use { input ->
                        tmp.outputStream().use { out -> input.copyTo(out, 128 * 1024) }
                    } ?: error("无法读取所选文件")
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
                Toast.makeText(this@MainActivity, "已导入并热重载: $fileName", Toast.LENGTH_SHORT).show()
            }.onFailure { err ->
                Toast.makeText(this@MainActivity, "导入失败: ${err.message}", Toast.LENGTH_LONG).show()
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
            Toast.makeText(this@MainActivity, "已恢复内置模型组合", Toast.LENGTH_SHORT).show()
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

    private fun formatThemeLabel(mode: String): String = when (mode) {
        "dark" -> "深色模式"
        "light" -> "浅色模式"
        else -> "跟随系统"
    }

    private fun roundedBox(fill: Int, radiusPx: Int, stroke: Int): GradientDrawable {
        return GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = radiusPx.toFloat()
            setColor(fill)
            if (stroke != Color.TRANSPARENT) {
                setStroke(dp(1f), stroke)
            }
        }
    }
}
