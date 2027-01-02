// Modified 2026-12-14 for tiger-mixed-ime: removed SyncHub/LAN image sync (100% offline),
// switched default modeLabel to "虎" and userRoot to dirs.userDir.
package com.windinput.ime.service

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.res.Configuration
import android.inputmethodservice.InputMethodService
import android.os.Build
import android.os.SystemClock
import android.text.InputType
import android.view.KeyEvent
import android.view.inputmethod.ExtractedTextRequest
import android.view.View
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputMethodManager
import android.view.inputmethod.InputMethodSubtype
import android.widget.FrameLayout
import android.widget.LinearLayout
import com.windinput.ime.WindInputApp
import com.windinput.ime.core.AmendPhase
import com.windinput.ime.core.AmendUiState
import com.windinput.ime.core.AssetsInstaller
import com.windinput.ime.core.DeferredSession
import com.windinput.ime.core.EditOp
import com.windinput.ime.core.EngineCmd
import com.windinput.ime.core.ImeSession
import com.windinput.ime.core.KeySource
import com.windinput.ime.core.RecentStore
import com.windinput.ime.core.SchemaEntry
import com.windinput.ime.core.UiEvent
import com.windinput.ime.core.UiTrace
import com.windinput.ime.core.UserConfig
import com.windinput.ime.core.suspendsLearning
import com.windinput.ime.keyboard.BackspaceGesture
import com.windinput.ime.keyboard.BarView
import com.windinput.ime.keyboard.CandidateBarLayout
import com.windinput.ime.keyboard.CandidateBarView
import com.windinput.ime.keyboard.CandidateMenuPopup
import com.windinput.ime.keyboard.CandidateText
import com.windinput.ime.keyboard.GripPosture
import com.windinput.ime.keyboard.HardwareKeys
import com.windinput.ime.keyboard.HexGeometry
import com.windinput.ime.keyboard.HexLrGesture
import com.windinput.ime.keyboard.TouchCentroidCalibrator
import com.windinput.ime.keyboard.IconSet
import com.windinput.ime.keyboard.InputRootView
import com.windinput.ime.keyboard.InputWindowManager
import com.windinput.ime.keyboard.KeyAction
import com.windinput.ime.keyboard.KeyHaptics
import com.windinput.ime.keyboard.KeyboardDimens
import com.windinput.ime.keyboard.KeyboardLayer
import com.windinput.ime.keyboard.KeyboardView
import com.windinput.ime.keyboard.KeyboardWindow
import com.windinput.ime.keyboard.LayoutRepository
import com.windinput.ime.keyboard.LayoutTweaks
import com.windinput.ime.keyboard.NumberSideSymbols
import com.windinput.ime.keyboard.OneHandStrip
import com.windinput.ime.keyboard.Palette
import com.windinput.ime.keyboard.SpaceCandidateRuler
import com.windinput.ime.keyboard.ToolbarItem
import com.windinput.ime.panels.ExpandedCandidatesWindow
import com.windinput.ime.panels.KeyboardChoices
import com.windinput.ime.panels.KeyboardSelectWindow
import com.windinput.ime.panels.QuickPanelWindow
import com.windinput.ime.panels.SymbolPages
import com.windinput.ime.panels.SymbolWindow
import com.windinput.ime.settings.SettingsActivity
import com.windinput.ime.swipe.EnglishCursorTracker
import com.windinput.ime.swipe.EnglishGlideEngine
import com.windinput.ime.swipe.EnglishSpaceStateMachine
import com.windinput.ime.swipe.GlideActionQueue
import com.windinput.ime.swipe.GlideCommitState
import com.windinput.ime.swipe.GlideGeometry
import com.windinput.ime.swipe.GlidePostProcessor
import com.windinput.ime.swipe.GlideShiftMode
import com.windinput.ime.swipe.TextMutation
import java.io.File

/**
 * 输入法服务：Android IME 框架对接层。
 *
 * 结构：root = BarView(工具栏↔候选双态) + 面板区(InputWindowManager)
 * 面板区窗口：键盘 / 符号 / 展开候选 / 快捷功能 / 键盘选择。
 */
class WindInputImeService :
    InputMethodService(),
    KeyboardView.Listener,
    CandidateBarView.Listener,
    BarView.Listener,
    SymbolWindow.Listener,
    QuickPanelWindow.Listener,
    KeyboardSelectWindow.Listener,
    ExpandedCandidatesWindow.Listener {

    private lateinit var session: ImeSession

    /** 密码等敏感场景：绕过会话直输 */
    private var directInput = false

    /** 按键预览气泡用户开关（设置项 ui.android.key_preview，默认开启） */
    private var keyPreviewSetting = true

    /** 30s 剪贴板建议胶囊状态追踪器与当前展示签名 */
    private val clipboardTracker = ClipboardSuggestionTracker()
    private var activeClipboardSignature: String? = null

    /** 网址 / 邮箱场景自动适配状态机、当前输入框场景与切英文前记住的中文方案 ID */
    private val editorSceneState = EditorSceneStateMachine()
    private var currentFieldScene: EditorFieldScene = EditorFieldScene.NORMAL
    private var sceneSavedChineseSchemaId: String? = null

    /** 光标移位触边震动防抖（首次触边轻震，换方向或重新起手后重置） */
    private var cursorBoundaryHit = false
    private var lastCursorBoundaryDir = 0

    /** 引擎侧是否有未上屏的编码（来自候选帧的 preedit 非空） */
    private var composing = false

    /** 设置里的「退格滑动手势」开关：键盘与各面板的退格键共用 */
    private var backspaceSwipeOn = true

    /** 长按起始延迟（设置项 ui.android.long_press_delay）：键盘长按与各退格键连删共用 */
    private var longPressDelayMs = 300

    /**
     * 英文自动大写开关（设置项 ui.android.auto_cap）。自动补空格由核心处理（setAutoSpace）。
     */
    private var autoCapEnabled = true

    /** 英文自动空格开关（设置项 ui.android.auto_space），与核心共用，供英文滑行上屏判断前导空格 */
    private var autoSpaceEnabled = true

    /** 英文滑行输入总开关（设置项 ui.android.glide_typing） */
    private var glideTypingEnabled = true

    /** 中文态免切换直接英文滑行开关（设置项 ui.android.chinese_glide_typing，默认开） */
    private var chineseGlideEnabled = true

    /** 核心配置 `tiger.pangu_spacing` 缓存（控制中文态英文滑行与中文之间是否补空格） */
    private var panguSpacingEnabled = true

    /** 最近一次核心推送的候选帧与状态（用于 setOneHand/旋转/外接键盘重建视图后无副作用完整回放） */
    private var lastCandidateEvent: UiEvent.Candidates? = null
    private var lastStatusEvent: UiEvent.Status? = null

    /** 当前是否处于智能改字 SlotFocus 态（SlotFocus 下禁用中文态英文滑行） */
    private var inSlotFocus = false

    /** 空格真实键帽刻度滑选运行时锁帧快照与状态 */
    private var spaceRulerActive = false
    private var spaceRulerCancelled = false
    private var spaceRulerCurrentSlot = 0
    private var spaceRulerLockedItems: List<String> = emptyList()

    /** 引擎当前是否开启全角模式（来自 UiEvent.Status.fullWidth） */
    private var fullWidth = false

    /** FUTO 风格英文空格与独立 `i -> I` 状态机（仅英文非直输非全角模式使用） */
    private val englishSpaceFsm = EnglishSpaceStateMachine()

    /** FUTO Swipe 英文滑行引擎（支持英文态及非 SlotFocus 中文态按需预热与解码） */
    private lateinit var glideEngine: EnglishGlideEngine

    /** 滑行提交防吞词保序队列（确保快点标点/空格/回车/中文码 FIFO 回放，退格精准取消在途提交） */
    private val glideActionQueue = GlideActionQueue()

    /** 当前是否正在拖拽新一笔滑行手势（避免上一词 commit 回主线程时覆写新一词实时预览） */
    private var glideDraggingNow = false

    /** 异步 IC 兜底本地尾文同步（WebView/Compose 尚未反映刚落盘滑行词时避免快滑粘连） */
    private var recentGlideCommittedText = ""
    private var recentGlideCommittedAtMs = 0L

    /** 最近一次滑行直接上屏的词与另外 3 个备选词（一键原位替换 & 立即退格整词撤销） */
    private var glideCommitState: GlideCommitState? = null

    /** 撤回刚滑出的词时记录其原文，重滑同词优先将 #2 提为 #1（下一次非滑行操作即清除） */
    private var lastRejectedGlideWord: String? = null

    /** 候选栏当前展示的是滑行实时预览或滑行备选词（不走核心选词 / 续取 / 长按菜单 / 展开） */
    private var glideCandidatesInBar = false

    /** 候选栏当前是否处于滑行拖动实时预览态（点按无效，抬手或取消时清除） */
    private var glidePreviewActive = false

    /** 最近一次滑行上屏/替换后的期望光标绝对位置，作为 selBefore 不可用时的兜底基准 */
    private var glideCommitAnchor: Int? = null

    /** 异步英文/滑行编辑光标轨迹追踪器（动态区间 + 过期快照递推，单一真值裁决） */
    private val englishCursorTracker = EnglishCursorTracker(GLIDE_AWAITING_SELECTION_TIMEOUT_MS)

    /** 蜂巢大拇指落点亚感知自校准器（纯 JVM，按握姿独立、延迟确认防误触污染） */
    private val touchCalibrator = TouchCentroidCalibrator()
    private val calibOffsetsPx = FloatArray(TouchCentroidCalibrator.OFFSETS_ARRAY_SIZE)
    private var suppressNextCalibConfirm = false
    private var lastCalibPosture: GripPosture = GripPosture.FULL
    private var calibLoaded = false
    private var loadedCalibResetEpoch = -1L
    private val mainHandler = android.os.Handler(android.os.Looper.getMainLooper())
    private val calibPrefs by lazy {
        com.windinput.ime.core.DataDirs.deviceProtectedPrefs(this, TouchCentroidCalibrator.PREFS_NAME)
    }
    private val calibPrefsListener = android.content.SharedPreferences.OnSharedPreferenceChangeListener { prefs, key ->
        if (key != TouchCentroidCalibrator.PREFS_RESET_EPOCH_KEY && key != null) return@OnSharedPreferenceChangeListener
        val applyReset = {
            val newEpoch = prefs.getLong(TouchCentroidCalibrator.PREFS_RESET_EPOCH_KEY, 0L)
            if (calibLoaded && newEpoch != loadedCalibResetEpoch) {
                touchCalibrator.clearAll()
                suppressNextCalibConfirm = false
                loadedCalibResetEpoch = newEpoch
                syncCalibrationToKeyboard()
            }
        }
        if (android.os.Looper.myLooper() == android.os.Looper.getMainLooper()) {
            applyReset()
        } else {
            mainHandler.post(applyReset)
        }
    }

    /** 临时捕获 `applyEdits` 内 `EditOp.Commit` 的文本（供中文组码态滑行补盘古空格与上下文） */
    private var commitCapture: StringBuilder? = null

    private val isChineseGlideAllowed: Boolean
        get() = chineseGlideEnabled && !inSlotFocus

    private val canGlideInCurrentMode: Boolean
        get() = glideTypingEnabled && !directInput && (latinInput || isChineseGlideAllowed)

    private val effectiveAutoSpace: Boolean
        get() = autoSpaceEnabled && !isNoAutoSpaceEditor(currentInputEditorInfo)

    private val effectiveAutoCapStandaloneI: Boolean
        get() = autoCapEnabled && currentInputEditorInfo?.let { !noAutoCapField(it) } == true

    private lateinit var layoutRepository: LayoutRepository
    private lateinit var userConfig: UserConfig
    private var editorSession = 0L
    private lateinit var recentSymbolStore: RecentStore
    private lateinit var dataDirs: com.windinput.ime.core.DataDirs
    private var unlockReceiver: BroadcastReceiver? = null

    private var barView: BarView? = null
    private var windowManager: InputWindowManager? = null
    private var keyboardWindow: KeyboardWindow? = null
    private var symbolWindow: SymbolWindow? = null
    private var expandedCandidatesWindow: ExpandedCandidatesWindow? = null
    private var quickPanelWindow: QuickPanelWindow? = null
    private var keyboardSelectWindow: KeyboardSelectWindow? = null

    /** 编码是否同时写进宿主组合区（ui.android.inline_preedit，默认关，见 onUiEvent） */
    private var inlinePreedit = false

    /** 当前方案短称（引擎推送的 `iconLabel`，用户可配），**只用于显示**，不做判断。 */
    private var modeLabel = "虎"

    /**
     * 引擎当前直接输入英文（引擎推送的语义字段）。
     *
     * ⚠ 中英键**不能**用 `chineseMode` 判据：英文在本端是一个**方案**，而
     * `SelectSchema` 会把 `chinese_mode` 一并设回 true——于是切到英文方案后
     * `chineseMode` 仍是 true，键面显示「中」，再点一次又切去英文，**切不回来**。
     * 也不能用 [modeLabel] 判据：它是用户可配的显示文案。
     */
    private var latinInput = false

    override fun onCreate() {
        super.onCreate()
        val dirs = (application as WindInputApp).dataDirs
        dataDirs = dirs
        glideEngine = EnglishGlideEngine(
            swipeDir = dirs.swipeDir,
            isAssetsReady = { !::session.isInitialized || (session as? DeferredSession)?.ready != false },
        )
        layoutRepository = LayoutRepository(dirs)
        userConfig = UserConfig(dirs.keyboardConfigFile)
        IconSet.init(assets, listOf(File(dirs.mobileDir, "icons")))
        Thread({
            userConfig.readAll()
            layoutRepository.prewarm()
            SymbolPages.load(dirs)
        }, "wind-prewarm-ui").start()
        val installer = AssetsInstaller(this, dirs)
        session = DeferredSession(
            dataDir = dirs.dataDir,
            userRootProvider = { dirs.unlockedUserDir },
            localRoot = dirs.localRoot,
            prepareData = { installer.installIfNeeded() },
            onReady = { ready ->
                if (currentInputConnection != null) ready.focusGained()
                barView?.setPreparing(false)
                refreshPanguSpacing()
                refreshDeveloperPack()
                refreshSchemaKeys()
                if (currentInputConnection != null && !directInput && isInputViewShown) {
                    applyEditorSceneLanguage()
                }
                maybePrewarmGlide()
                if (isInputViewShown) maybeShowFirstRunPicker()
            },
            onBusyChanged = { busy ->
                if (busy) {
                    switchHandler.postDelayed(showSwitching, SWITCH_HINT_DELAY_MS)
                } else {
                    switchHandler.removeCallbacks(showSwitching)
                    barView?.setPreparing(false)
                    refreshPanguSpacing()
                    refreshDeveloperPack()
                    refreshSchemaKeys()
                    quickPanelWindow?.refresh()
                    keyboardSelectWindow?.refresh()
                }
            },
        ).also { it.start() }
        session.listener = ::onUiEvent
        recentSymbolStore = RecentStore(this, "recent_symbol")
        calibPrefs.registerOnSharedPreferenceChangeListener(calibPrefsListener)
        if (!dirs.isUnlocked) {
            registerDirectBootUnlockReceiver()
        }
    }

    private fun registerDirectBootUnlockReceiver() {
        val receiver = object : BroadcastReceiver() {
            override fun onReceive(context: Context, intent: Intent) {
                if (intent.action != Intent.ACTION_USER_UNLOCKED) return
                unregisterDirectBootUnlockReceiver()
                onUserUnlocked()
            }
        }
        unlockReceiver = receiver
        val filter = IntentFilter(Intent.ACTION_USER_UNLOCKED)
        if (Build.VERSION.SDK_INT >= 33) {
            registerReceiver(receiver, filter, Context.RECEIVER_NOT_EXPORTED)
        } else {
            @Suppress("UnspecifiedRegisterReceiverFlag")
            registerReceiver(receiver, filter)
        }
    }

    private fun unregisterDirectBootUnlockReceiver() {
        unlockReceiver?.let { r ->
            unlockReceiver = null
            runCatching { unregisterReceiver(r) }
        }
    }

    private fun onUserUnlocked() {
        val dirs = dataDirs
        userConfig = UserConfig(dirs.keyboardConfigFile)
        IconSet.init(assets, listOf(File(dirs.mobileDir, "icons")))
        (application as WindInputApp).onUserUnlockedAsync()
    }

    override fun onDestroy() {
        discardCalibrationPending()
        flushTouchCalibration(force = true)
        calibPrefs.unregisterOnSharedPreferenceChangeListener(calibPrefsListener)
        unregisterDirectBootUnlockReceiver()
        clearGlideState(cancelCommits = true)
        if (::glideEngine.isInitialized) glideEngine.close()
        super.onDestroy()
    }

    override fun onCreateInputView(): View {
        // 输入法窗口默认不进挖孔区：横屏时挖孔在侧边，键盘左边空出一条露出底下的应用。
        // 让窗口铺进去，键盘根视图再按挖孔把键往里收（InputRootView.onApplyWindowInsets）
        if (android.os.Build.VERSION.SDK_INT >= 30) {
            window.window?.let { w ->
                w.attributes = w.attributes.apply {
                    layoutInDisplayCutoutMode = android.view.WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_ALWAYS
                }
            }
        }
        // 旋转 / 配色变化重建输入视图时不经 onFinishInputView：挂在旧条区上的卡片要在这里收，
        // 否则按旧宽度和坐标留在新视图上（首次卡片点外面不收，会一直挂着）
        candidateMenu?.dismiss()
        schemaPicker?.dismiss()
        applyKeyboardDimens()
        // 深浅色：uiMode 变化会让系统重跑本方法，下面所有视图都按新调色板构造
        Palette.apply(this, userConfig.getString("ui.android.theme", "system"))
        // 根视图自理手势条/导航栏避让（IME 窗口不吃系统自动 padding）
        InputRootView.avoidMode = userConfig.getString("ui.android.nav_avoid", InputRootView.AVOID_AUTO)
        val root = InputRootView(this)
        inputRoot = root
        applyGaps()

        val bar = BarView(this, candidateListener = this, listener = this).apply {
            candidateBarMode = candidateBarMode()
            setOneHandMode(oneHandMode())
        }
        barView = bar
        root.addView(
            bar,
            LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ),
        )

        // 面板区外面再包一层横排：单手模式时在一侧放「换边 / 退出」那一条（见 applyOneHand）。
        // 条区不进这一层——候选在单手时照样满宽，能多看几个
        val panelContainer = FrameLayout(this)
        panelContainerView = panelContainer
        activeDragWidthPercent = null
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            // 禁基线对齐避免 LinearLayout 3 轮重测；锁 LTR 保证「左手/右手」与物理屏幕左右及拖动方向一致
            isBaselineAligned = false
            layoutDirection = View.LAYOUT_DIRECTION_LTR
        }
        row.addView(panelContainer, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        root.addView(
            row,
            LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ),
        )
        oneHandRow = row
        row.addOnLayoutChangeListener { _, l, _, r, _, oldL, _, oldR, _ ->
            if (r - l != oldR - oldL && r - l > 0) {
                val mode = oneHandMode()
                keyboardWindow?.keyboardView?.oneHandFullWidthPx =
                    if (mode == OneHandStrip.LEFT || mode == OneHandStrip.RIGHT) r - l else 0
            }
        }
        applyHardKeyboardOnly()
        oneHandStrip = OneHandStrip(
            this,
            onSwitchSide = { setOneHand(OneHandStrip.otherSide(oneHandMode())) },
            onExit = { setOneHand(OneHandStrip.OFF) },
            onWidthChange = { percent, phase -> setOneHandWidth(percent, phase) },
            onResizeTapHint = {
                android.widget.Toast.makeText(
                    this,
                    "左右拖动可调节单手键盘宽度（当前 ${oneHandWidthPercent()}%）",
                    android.widget.Toast.LENGTH_SHORT,
                ).show()
            },
            containerWidthPx = { oneHandRow?.width?.takeIf { it > 0 } ?: resources.displayMetrics.widthPixels },
        ).also { strip ->
            strip.candidateRail.listener = this
            strip.candidateRail.onNeedMore = { onNeedMoreCandidates() }
            strip.onVerticalCollapsedChanged = { collapsed ->
                barView?.setVerticalRailState(verticalRailConfigured(), collapsed)
                syncVerticalRailCandidates()
            }
        }
        applyOneHand()

        keyboardWindow = KeyboardWindow(
            listener = this,
            layoutProvider = provider@{ layer ->
                val hexActive = isHexLayoutEnabled()
                val leftHand = oneHandMode() == OneHandStrip.LEFT
                when {
                    hexActive && layer == KeyboardLayer.LETTERS -> {
                        val base = LayoutTweaks.applyFieldScene(
                            layoutRepository.hexRows(),
                            layer,
                            currentFieldScene,
                            isHex = true,
                        )
                        if (leftHand) HexGeometry.mirrorRowsForLeftHand(base) else base
                    }
                    hexActive && layer == KeyboardLayer.NUMBER -> {
                        val base = layoutRepository.hexNumberRows()
                        if (leftHand) HexGeometry.mirrorRowsForLeftHand(base) else base
                    }
                    hexActive && layer == KeyboardLayer.SYMBOLS -> {
                        val base = layoutRepository.hexSymbolsRows()
                        if (leftHand) HexGeometry.mirrorRowsForLeftHand(base) else base
                    }
                    else -> {
                        val tweaked = LayoutTweaks.apply(
                            layoutRepository.rows(layer), layer,
                            bottomRow = userConfig.getString("ui.android.bottom_row", LayoutTweaks.BOTTOM_SPLIT),
                            numberPage = LayoutTweaks.NUMBER_PAD9,
                        )
                        LayoutTweaks.applyFieldScene(tweaked, layer, currentFieldScene, isHex = false)
                    }
                }
            },
        )
        symbolWindow = SymbolWindow({ SymbolPages.load(dataDirs) }, recentSymbolStore, listener = this)
        expandedCandidatesWindow = ExpandedCandidatesWindow(listener = this).apply {
            setOneHandMode(oneHandMode())
        }
        quickPanelWindow = QuickPanelWindow(listener = this)
        keyboardSelectWindow = KeyboardSelectWindow(listener = this)

        windowManager = InputWindowManager(panelContainer, keyboardWindow!!).also {
            it.onWindowChanged = { window ->
                val keyboardMode = window === keyboardWindow
                if (!keyboardMode) {
                    clearSpaceRulerUi()
                    keyboardWindow?.keyboardView?.cancelTransientUi()
                    inputRoot?.cancelKeyPreview()
                }
                bar.visibility =
                    if (keyboardMode || window.keepsBar) View.VISIBLE else View.GONE
                bar.setExpanded(window === expandedCandidatesWindow)
            }
            it.attachInitial()
        }
        keyboardWindow?.keyboardView?.let { kv ->
            kv.onShowKeyPreview = root::showKeyPreview
            kv.onReleaseKeyPreview = root::releaseKeyPreview
            kv.onCancelKeyPreview = root::cancelKeyPreview
            kv.onSpaceRulerEvent = ::handleSpaceRulerEvent
            kv.onCursorGestureStart = {
                cursorBoundaryHit = false
                lastCursorBoundaryDir = 0
            }
            val mode = oneHandMode()
            kv.oneHandMode = mode
            val sideGapPx = (userConfig.getInt("ui.android.keyboard_side_gap", 0) * resources.displayMetrics.density).toInt()
            kv.oneHandFullWidthPx = if (mode == OneHandStrip.LEFT || mode == OneHandStrip.RIGHT) {
                (resources.displayMetrics.widthPixels - 2 * sideGapPx).coerceAtLeast(0)
            } else {
                0
            }
            kv.hexMode = isHexLayoutEnabled()
        }
        syncSpaceRulerEligibility()
        bar.setPreparing((session as? DeferredSession)?.ready == false)
        root.post {
            android.util.Log.i(
                TAG,
                "inputView: root=${root.width}x${root.height} " +
                    "bar=${barView?.width}x${barView?.height} " +
                    "panel=${panelContainer.width}x${panelContainer.height} " +
                    "kb=${keyboardWindow?.keyboardView?.width}x${keyboardWindow?.keyboardView?.height} " +
                    "rowDp=${KeyboardDimens.rowHeightDp}",
            )
        }
        return root
    }

    private companion object {
        /** 单手模式：off / left / right；width 为键盘宽度占比（60..90%）；last 记着上次用的那一侧 */
        const val KEY_ONE_HAND = "ui.android.one_hand"
        const val KEY_ONE_HAND_WIDTH = "ui.android.one_hand_width"
        const val KEY_CANDIDATE_BAR_MODE = "ui.android.candidate_bar_mode"
        const val KEY_HEX_LAYOUT = "ui.android.hex_layout"
        const val KEY_GLIDE_TYPING = "ui.android.glide_typing"
        const val KEY_CHINESE_GLIDE_TYPING = "ui.android.chinese_glide_typing"
        const val KEY_GLIDE_TRAIL = "ui.android.glide_trail"
        const val KEY_GLIDE_PREVIEW = "ui.android.glide_preview"
        const val GLIDE_CONTEXT_CHARS = 256
        const val GLIDE_LOCAL_CONTEXT_CHARS = 160
        const val RECENT_GLIDE_TAIL_TTL_MS = 250L
        const val GLIDE_AWAITING_SELECTION_TIMEOUT_MS = 400L

        const val KEY_ONE_HAND_LAST = "ui.android.one_hand_last"

        const val TAG = "WindIme"

        /** 退格上滑清空时向前 / 向后各取多少字：够一般输入框，超长文档清不干净好过一次读几 MB */
        const val CLEAR_ALL_MAX = 100_000

        /** 光标前文报几个字给核心：对齐 tiger-core 96 字滚动 Cache-LM 与长引号配对 */
        const val PRECEDING_CHARS = 128

        /** 退格单删前先读光标前多少字备恢复：一下最多删一个字素（带 ZWJ 的 emoji 十几个单元），留足余量 */
        const val UNDO_PEEK_CHARS = 64

        /** 与核心 `wind-mobile` 的 AUTO_SPACE_PUNCT 一致：这几个标点会触发空格换位 */
        private const val AUTO_SPACE_PUNCT = ".,?!;:"

        /** 切方案超过这么久还没完才提示「词库准备中」 */
        const val SWITCH_HINT_DELAY_MS = 300L

        /** 英文方案 id（与 assets/data/schemas/english.schema.toml 一致） */
        const val ENGLISH_SCHEMA_ID = "english"

        /** 中英键长按里的「切换输入法」（长按菜单最后一项、卡片最后一格） */
        const val SWITCH_IME_LABEL = "切换输入法"
        const val ACTION_SWITCH_IME = "switch_ime"

        /**
         * 英文切回中文时，找不到切走前的方案（首次安装就在英文里）就回出厂默认方案（虎码）。
         */
        const val DEFAULT_CHINESE_SCHEMA_ID = "tiger"
        const val MOHU_ZRM_SCHEMA_ID = "mohu_zrm"
        const val KEY_LAST_CHINESE = "last_chinese_schema"

        /** 按系统切换器切方案后最多等引擎报到位多久（首次切到拼音要现编词库，模拟器上近 5 秒） */
        const val AWAIT_SCHEMA_MAX_MS = 15_000L

        /** 首次使用的方案卡片弹过没有（ime_onboarding prefs） */
        const val KEY_FIRST_PICK_SHOWN = "first_pick_shown"

        /** 不是码表的方案：临时拼音对它们没有意义 */
        val NON_CODETABLE_SCHEMAS = setOf("pinyin", "shuangpin", "english")

        /**
         * 电话框九宫格左列的符号（可上下滚动，固定不可配）：拨号会用到的 `* # +` 和分隔用的 `- ( )`，
         * `,` `;` 是拨号里的暂停 / 等待。数字框的那一列用户可配，见 [NumberSideSymbols]。
         */
        val PHONE_SIDE_SYMBOLS = listOf("*", "#", "+", "-", "(", ")", ",", ";")

        /**
         * 每次按键预取的候选条数。
         *
         * **这是个性能参数，别随手调大。** 候选全量可达上千条，每条都要跨 JNI
         * 序列化、再被候选栏 `measureText` 一次，全在主线程上。24 条约够横向候选栏
         * 铺三屏——用户真滑到那儿了再续取，而绝大多数按键根本不会被滑动。
         */
        const val CANDIDATE_PREFETCH = 24

        /** 续取的步长（滚到接近尾部时取下一段） */
        const val CANDIDATE_CHUNK = 60
    }

    /** 已从核心取到的候选（绝对下标即列表下标，选词直接用它） */
    private var loadedCandidates: List<String> = emptyList()

    /** 核心单次拉取的硬上限（`candidate_pull::MAX_WINDOW`），整份重取时按它分段 */
    private val CANDIDATE_WINDOW_MAX = 200

    /** 与 [loadedCandidates] 对应的注释灰字（开了「候选显示编码提示」才有） */
    private var loadedComments: List<String> = emptyList()

    /** 与 [loadedCandidates] 对应的分段正文（正确拼音提示 / 差异字高亮）；某条为空即按原文画 */
    private var loadedSegments: List<List<com.windinput.ime.core.TextSegment>> = emptyList()

    /** 当前已拉取候选列表对应的核心快照 revision（防 Stage-2 精排竞态误选） */
    private var candidateRevision: Long = 0L

    /** 当前智能隔空补码 UI 状态 */
    private var currentAmendUi: AmendUiState = AmendUiState.NONE

    /** 核心侧候选全量总数：`loadedCandidates.size < candidateTotal` 即还有得取 */
    private var candidateTotal = 0

    override fun onEvaluateFullscreenMode(): Boolean = false

    // ── 物理键盘 ──────────────────────────────────────────────────

    /**
     * 接了物理键盘、且系统设置不要软键盘（「使用实体键盘时显示虚拟键盘」关着）。
     * 这时只在打字中露出条区看候选，键盘面板收起——整块软键盘挡住半屏毫无用处。
     */
    private var hardKeyboardOnly = false

    /** 被引擎吃掉的按下键码：对应的抬起也要吃掉，不能只把半个按键漏给应用 */
    private val consumedHardKeys = mutableSetOf<Int>()

    override fun onEvaluateInputViewShown(): Boolean {
        refreshHardKeyboardOnly()
        return !hardKeyboardOnly || composing
    }

    /** 基类的判断（物理键盘 + 系统设置）即真值；窗口没显示过时系统不会来问，故开始输入时也刷一次 */
    private fun refreshHardKeyboardOnly() {
        val wasHardOnly = hardKeyboardOnly
        hardKeyboardOnly = !super.onEvaluateInputViewShown()
        if (wasHardOnly != hardKeyboardOnly) applyHardKeyboardOnly()
    }

    /**
     * 基类在「有物理键盘 + 设置不显示软键盘」时一律拒绝显示请求，输入法窗口根本不出来，
     * 之后再要露条区也叫不出（`requestShowSelf` 会被应用侧当成重复请求取消）。
     * 故这时照常接下显示请求，窗口一直「显示着」，内容由 [onEvaluateInputViewShown]
     * 决定：空闲时输入视图隐藏（屏幕上什么都没有），打字中才露条区。
     */
    override fun onShowInputRequested(flags: Int, configChange: Boolean): Boolean {
        refreshHardKeyboardOnly()
        return hardKeyboardOnly || super.onShowInputRequested(flags, configChange)
    }

    /** 只露条区时收起面板区（键盘、单手条都在里面），若条区高度口径变化则完整重建回放 */
    private fun applyHardKeyboardOnly() {
        oneHandRow?.visibility = if (hardKeyboardOnly) View.GONE else View.VISIBLE
        if (inputRoot != null && barDims() != (KeyboardDimens.barPreeditDp to KeyboardDimens.barMainRowDp)) {
            rebuildAndRehydrateInputView()
            return
        }
        barView?.setVerticalRailState(verticalRailConfigured(), oneHandStrip?.isVerticalCollapsed == true)
        syncVerticalRailCandidates()
    }

    /**
     * 物理键盘按键与软键走同一条路进引擎（[HardwareKeys] 映射成 [KeyAction]）。
     * 引擎不接的键（英文直输、空闲时的退格/回车、快捷键）原样交回系统默认处理，
     * 应用收到的就是普通按键。
     */
    override fun onKeyDown(keyCode: Int, event: KeyEvent): Boolean {
        // 只露条区的模式下空闲时屏幕上什么都没有，但窗口在系统眼里是「显示着」的：
        // 交给基类会把这一下返回当成「收起输入法」吃掉，用户得按两下才退得出页面
        if (keyCode == KeyEvent.KEYCODE_BACK && hardKeyboardOnly && !composing) return false
        if (keyCode == KeyEvent.KEYCODE_DEL && event.repeatCount == 0 &&
            glideActionQueue.onBackspaceWhilePending { glideEngine.cancelLatestInFlightCommit() }
        ) {
            discardCalibrationPending()
            consumedHardKeys += keyCode
            return true
        }
        if (keyCode == KeyEvent.KEYCODE_DEL) {
            discardCalibrationPending()
        } else if (!KeyEvent.isModifierKey(keyCode) && keyCode != KeyEvent.KEYCODE_BACK) {
            confirmCalibrationPending()
        }
        if (!KeyEvent.isModifierKey(keyCode) && keyCode != KeyEvent.KEYCODE_BACK) {
            englishSpaceFsm.onCursorMovedOrReset()
            resetEnglishCursorTracking()
            recentGlideCommittedText = ""
            recentGlideCommittedAtMs = 0L
            if (glideCommitState != null || glideCandidatesInBar) {
                clearGlidePostCommitUi()
            }
        }
        // 一次按压归谁，在首次按下时定；按住产生的重复按下沿用，不能半途换手——
        // 否则按住退格删完编码后，应用收到的是一串没有首次按下、也没有抬起的重复事件
        if (event.repeatCount > 0) {
            if (keyCode !in consumedHardKeys) return super.onKeyDown(keyCode, event)
            hardKeyToEngine(keyCode, event)
            return true
        }
        if (hardKeyToEngine(keyCode, event)) {
            consumedHardKeys += keyCode
            return true
        }
        return super.onKeyDown(keyCode, event)
    }

    /** @return 引擎是否接了这个键 */
    private fun hardKeyToEngine(keyCode: Int, event: KeyEvent): Boolean {
        if (directInput || currentInputConnection == null) return false
        // 输入法完全不可见（软键盘被收起，又不在只露条区的模式）：编码与候选无处显示，
        // 按键原样给应用，好过敲出一串看不见的编码
        if (!hardKeyboardOnly && !isInputViewShown) return false
        val mapped = HardwareKeys.map(keyCode, event.getUnicodeChar(event.metaState), event.metaState)
            ?: return false
        // 空预编辑态 Tab / Shift+Tab / ← / → / Shift+← / Shift+→ / Esc 严格透传交还宿主应用
        if (!composing && HardwareKeys.isComposingOnlyAction(mapped.action)) return false
        return engineKey(mapped.action, mapped.shifted, KeySource.PHYSICAL)
    }

    override fun onKeyUp(keyCode: Int, event: KeyEvent): Boolean {
        if (consumedHardKeys.remove(keyCode)) return true
        return super.onKeyUp(keyCode, event)
    }

    /** 横竖屏独立键高（twinInt 模式）：旋转会触发 onCreateInputView 重建，天然生效 */
    private fun applyKeyboardDimens() {
        KeyboardDimens.rowHeightDp = configuredRowHeightDp()
        val (preedit, main) = barDims()
        KeyboardDimens.barPreeditDp = preedit
        KeyboardDimens.barMainRowDp = main
    }

    /** 设置里当前方向对应的键行高（dp） */
    private fun configuredRowHeightDp(): Int {
        val portrait =
            resources.configuration.orientation != Configuration.ORIENTATION_LANDSCAPE
        return if (portrait) {
            userConfig.getInt("ui.android.row_height_portrait", 60)
        } else {
            userConfig.getInt("ui.android.row_height_landscape", 44)
        }
    }

    private fun candidateBarMode(): String =
        CandidateBarLayout.normalizeMode(
            userConfig.getString(KEY_CANDIDATE_BAR_MODE, CandidateBarLayout.MODE_SMART),
        )

    /**
     * 条区两段高度（编码行, 候选/工具栏行）。
     * 同一模式下高度恒定（工具栏、短词横排、长句竖排共用同一总高），打字过程不跳动；
     * 切换候选栏排布模式（smart / horizontal / vertical）、inline_preedit 或单手竖排候选时重建输入视图生效。
     */
    private fun barDims(): Pair<Float, Float> {
        val inline = userConfig.getBoolean("ui.android.inline_preedit", false)
        val landscape = resources.configuration.orientation == Configuration.ORIENTATION_LANDSCAPE
        return CandidateBarLayout.barDims(
            mode = candidateBarMode(),
            inlinePreedit = inline,
            landscape = landscape,
            oneHandVertical = verticalRailConfigured(),
        )
    }

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        clearSpaceRulerUi()
        syncHexRuntimeState(forceRefresh = false)
        if (barDims() != (KeyboardDimens.barPreeditDp to KeyboardDimens.barMainRowDp)) {
            rebuildAndRehydrateInputView()
            return
        }
        applyOneHand()
    }

    /** 同步 Hex / 26 键布局运行时状态 */
    private fun syncHexRuntimeState(forceRefresh: Boolean) {
        val hexOn = isHexLayoutEnabled()
        keyboardWindow?.keyboardView?.let { kv ->
            kv.numberPad9 = !hexOn
            val hexChanged = kv.hexMode != hexOn
            kv.hexMode = hexOn
            if (forceRefresh && !hexChanged) kv.refreshLayout()
        }
    }

    override fun onStartInput(attribute: EditorInfo?, restarting: Boolean) {
        super.onStartInput(attribute, restarting)
        (session as? DeferredSession)?.let { ds ->
            if (!ds.ready) ds.start()
        }
        if (!restarting) editorSession++
        hasInlineComposition = false // 换了输入框，宿主那边没有我们挂的组合区
        lastInlinePreedit = ""
        currentAmendUi = AmendUiState.NONE
        lastCandidateEvent = null
        clearSpaceRulerUi()
        setSlotFocusState(false)
        barView?.resetSentenceEditor()
        deleteUndo.invalidate() // 删除记录只对原来那个输入框有效
        englishSpaceFsm.onCursorMovedOrReset()
        resetEnglishCursorTracking()
        clearGlideState(cancelCommits = true)
        // 先定学习开关再给焦点：焦点一到，引擎就可能开始记东西
        fieldSuspendsLearning = suspendsLearning(attribute?.inputType ?: 0, attribute?.imeOptions ?: 0)
        applyLearningSuspended()
        // 密码框直输在这里就要定：接物理键盘时窗口可能根本不弹，onStartInputView 不来，
        // 只在那里判的话会沿用上一个输入框的结论
        directInput = isPasswordField(attribute)
        consumedHardKeys.clear()
        refreshHardKeyboardOnly()
        session.focusGained()
        reportPrecedingText()
    }

    override fun onStartInputView(info: EditorInfo?, restarting: Boolean) {
        super.onStartInputView(info, restarting)
        UiTrace.add(
            UiTrace.INPUT,
            UiTrace.describeInput(
                info?.packageName,
                info?.inputType ?: 0,
                info?.imeOptions ?: 0,
                restarting,
                window?.window?.attributes?.layoutInDisplayCutoutMode,
            ),
        )
        val iconsChanged = IconSet.refreshIfChanged()
        if (iconsChanged ||
            Palette.resolve(this, userConfig.getString("ui.android.theme", "system")) !== Palette.current ||
            configuredRowHeightDp() != KeyboardDimens.rowHeightDp ||
            barDims() != (KeyboardDimens.barPreeditDp to KeyboardDimens.barMainRowDp)
        ) {
            UiTrace.add(UiTrace.REBUILD, "输入视图按设置/配色变化重建")
            setInputView(onCreateInputView())
        } else {
            inputRoot?.applyKeyPreviewTheme()
            barView?.applyTheme()
            oneHandStrip?.applyTheme()
        }
        rehydrateInputView(info, fromStartInputView = true)
    }

    private fun rebuildAndRehydrateInputView() {
        keyboardWindow?.keyboardView?.cancelSpaceRuler()
        keyboardWindow?.keyboardView?.cancelTransientUi()
        clearSpaceRulerUi()
        setInputView(onCreateInputView())
        rehydrateInputView(currentInputEditorInfo, fromStartInputView = false)
    }

    private fun rehydrateInputView(info: EditorInfo?, fromStartInputView: Boolean) {
        session.candidateComments = userConfig.getBoolean("ui.android.candidate_comment", true)
        applyOneHand()
        if (fromStartInputView) {
            KeyHaptics.init(this)
            KeyHaptics.configure(userConfig)
            KeyHaptics.warmUp()
        }
        backspaceSwipeOn = userConfig.getBoolean("ui.android.gesture_backspace_select", true)
        longPressDelayMs = userConfig.getInt("ui.android.long_press_delay", 300)
        keyPreviewSetting = userConfig.getBoolean("ui.android.key_preview", true)
        glideTypingEnabled = userConfig.getBoolean(KEY_GLIDE_TYPING, true)
        chineseGlideEnabled = userConfig.getBoolean(KEY_CHINESE_GLIDE_TYPING, true)
        if (fromStartInputView) {
            cursorBoundaryHit = false
            lastCursorBoundaryDir = 0
        }
        val inputType = info?.inputType ?: 0
        val clazz = inputType and InputType.TYPE_MASK_CLASS
        val numericScene = clazz == InputType.TYPE_CLASS_NUMBER ||
            clazz == InputType.TYPE_CLASS_PHONE ||
            clazz == InputType.TYPE_CLASS_DATETIME
        val phone = clazz == InputType.TYPE_CLASS_PHONE
        val legalMask = if (composing && !latinInput) lastCandidateEvent?.nextKeyLegalMask ?: 0 else 0
        val hexOn = isHexLayoutEnabled()
        keyboardWindow?.keyboardView?.apply {
            soundEnabled = userConfig.getBoolean("ui.android.sound", false)
            previewEnabled = keyPreviewSetting && !directInput
            longPressDelayMs = this@WindInputImeService.longPressDelayMs
            spaceSwipeEnabled = userConfig.getBoolean("ui.android.gesture_space_cursor", true)
            setCursorStepDp(cursorStepDpFromConfig(userConfig.getString("ui.android.cursor_sensitivity", "standard")))
            spaceLongPressEnabled = userConfig.getString("ui.android.space_long_press", "none") != "none"
            backspaceSwipeEnabled = backspaceSwipeOn
            swipeSymbolsEnabled = userConfig.getBoolean("ui.android.gesture_swipe_symbols", true)
            showSwipeHints = userConfig.getBoolean("ui.android.show_swipe_hints", true)
            hexLrGesture = HexLrGesture.fromConfig(userConfig.getString(HexLrGesture.CONFIG_KEY, HexLrGesture.CURSOR.configValue))
            glideTypingEnabled = this@WindInputImeService.glideTypingEnabled && !directInput
            chineseGlideEnabled = this@WindInputImeService.chineseGlideEnabled
            inSlotFocus = this@WindInputImeService.inSlotFocus
            glideTrailEnabled = userConfig.getBoolean(KEY_GLIDE_TRAIL, true)
            glidePreviewEnabled = userConfig.getBoolean(KEY_GLIDE_PREVIEW, true)
            enterLabel = enterActionLabel(info)
            enterLongPressNewlineEnabled = enterPerformsAction(info) && !directInput && !numericScene
            oneHandMode = oneHandMode()
            numberPad9 = !hexOn
            composing = this@WindInputImeService.composing
            latinInput = this@WindInputImeService.latinInput
            nextKeyLegalMask = legalMask
            hexOddTailBrake = lastCandidateEvent?.let { ev ->
                HexGeometry.isOddTailBrakeActive(
                    composing = ev.composing,
                    englishMode = this@WindInputImeService.latinInput,
                    inSlotFocus = this@WindInputImeService.inSlotFocus,
                    preedit = ev.preedit,
                    preeditSegmentDisplays = ev.preeditSegments.map { it.display },
                    nextKeyLegalMask = legalMask,
                )
            } ?: false
            sideSymbols = if (phone) {
                PHONE_SIDE_SYMBOLS
            } else {
                NumberSideSymbols.parse(userConfig.readAll()[NumberSideSymbols.CONFIG_KEY] as? String)
            }
            lastStatusEvent?.let { st ->
                chinesePunct = st.chineseMode && st.chinesePunct
            }
        }
        barView?.let(::applyBarSettings)
        inlinePreedit = userConfig.getBoolean("ui.android.inline_preedit", false)
        autoCapEnabled = userConfig.getBoolean("ui.android.auto_cap", true)
        autoSpaceEnabled = userConfig.getBoolean("ui.android.auto_space", true)
        applyGaps()
        if (fromStartInputView) {
            session.setAutoSpace(autoSpaceEnabled)
            session.setTouchQuickTrigger(userConfig.getBoolean("ui.android.touch_quick_input", false))
            refreshPanguSpacing()
            refreshDeveloperPack()
            clearGlideState(cancelCommits = true)
            englishSpaceFsm.onCursorMovedOrReset()
            resetEnglishCursorTracking()
            windowManager?.showKeyboard()
            applyEditorScene(info)
            refreshSchemaKeys()
            syncHexRuntimeState(forceRefresh = true)
            loadTouchCalibration()
            maybePrewarmGlide()
            maybeShowClipboardSuggestion()
            maybeShowFirstRunPicker()
        } else {
            keyboardWindow?.keyboardView?.setLayer(if (numericScene) KeyboardLayer.NUMBER else KeyboardLayer.LETTERS)
            refreshSchemaKeys()
            syncHexRuntimeState(forceRefresh = true)
            syncCalibrationToKeyboard()
            lastStatusEvent?.let { st ->
                quickPanelWindow?.updateStatus(st)
                keyboardSelectWindow?.updateStatus(st)
            }
            replayLastCandidatesToViews()
            syncSpaceRulerEligibility()
        }
    }

    private fun replayLastCandidatesToViews() {
        val bar = barView ?: return
        val ev = lastCandidateEvent
        when {
            glideCandidatesInBar && loadedCandidates.isNotEmpty() -> {
                bar.setCandidateFrame(
                    items = loadedCandidates,
                    preedit = "",
                    modeLabel = "",
                    page = 1,
                    totalPages = 1,
                    allowExpand = false,
                    highlightFirst = glidePreviewActive,
                )
                oneHandStrip?.candidateRail?.setCandidates(emptyList())
            }
            symbolHistoryInBar && loadedCandidates.isNotEmpty() -> {
                bar.setCandidateFrame(loadedCandidates, preedit = "", modeLabel = "", page = 1, totalPages = 1)
                oneHandStrip?.candidateRail?.setCandidates(emptyList())
            }
            ev != null && (ev.composing || loadedCandidates.isNotEmpty()) -> {
                bar.setCandidateFrame(
                    items = loadedCandidates,
                    comments = loadedComments,
                    segments = loadedSegments,
                    preedit = ev.preedit,
                    modeLabel = ev.modeLabel,
                    page = ev.page,
                    totalPages = ev.totalPages,
                    preeditSegments = ev.preeditSegments,
                    amendUi = ev.amendUi,
                )
                syncVerticalRailCandidates()
                expandedCandidatesWindow?.setCandidates(loadedCandidates, loadedComments, loadedSegments)
            }
            else -> {
                oneHandStrip?.candidateRail?.setCandidates(emptyList())
            }
        }
    }

    /** 光标动了（上屏、删除、点击挪光标）：重新判断要不要句首大写，光标前文报给核心 */
    override fun onUpdateSelection(
        oldSelStart: Int, oldSelEnd: Int, newSelStart: Int, newSelEnd: Int,
        candidatesStart: Int, candidatesEnd: Int,
    ) {
        super.onUpdateSelection(oldSelStart, oldSelEnd, newSelStart, newSelEnd, candidatesStart, candidatesEnd)
        onGlideSelectionUpdate(newSelStart, newSelEnd)
        updateAutoCaps()
        deleteUndo.onSelectionUpdate(oldSelStart, oldSelEnd, newSelStart, newSelEnd, SystemClock.uptimeMillis())
        // 挂着内联编码时光标前是组合区里的码，不是正文；组合开始前报的那份仍然对
        if (candidatesStart < 0) reportPrecedingText()
    }

    /**
     * 光标前文报给核心（联想用它把逐字上屏拆开的词凑回来）。
     *
     * 读的时机是光标变动之后：`getTextBeforeCursor` 与我们发出的编辑同走一条队列，
     * 读到的总是已含此前全部上屏的正文，即使这次回调是为更早的一次上屏来的。
     * 密码框不读。
     */
    private fun refreshPanguSpacing() {
        val raw = session.configGet("tiger.pangu_spacing") ?: return
        panguSpacingEnabled = when (raw.trim().lowercase()) {
            "true" -> true
            "false" -> false
            else -> panguSpacingEnabled
        }
    }

    private fun refreshDeveloperPack() {
        if (!::glideEngine.isInitialized) return
        val ds = session as? DeferredSession
        if (ds != null && (!ds.ready || ds.busy)) return
        glideEngine.setDeveloperPackEnabled(session.isPackEnabled("developer"))
    }

    private fun hasNonEmptySelection(ic: android.view.inputmethod.InputConnection): Boolean =
        !ic.getSelectedText(0).isNullOrEmpty()

    private fun resetEnglishCursorTracking() {
        englishCursorTracker.reset()
    }

    private fun reportPrecedingText(overrideText: String? = null) {
        val text = overrideText
            ?: if (directInput) null else currentInputConnection?.getTextBeforeCursor(PRECEDING_CHARS, 0)?.toString()
        session.setPrecedingText(text.orEmpty())
    }

    private fun effectiveBeforeCursor(
        liveBefore: String,
        nowMs: Long = SystemClock.uptimeMillis(),
    ): String {
        if (recentGlideCommittedText.isNotEmpty() &&
            (nowMs - recentGlideCommittedAtMs) in 0L..RECENT_GLIDE_TAIL_TTL_MS &&
            !liveBefore.endsWith(recentGlideCommittedText)
        ) {
            return liveBefore + recentGlideCommittedText
        }
        return liveBefore
    }

    private fun recordRecentGlideCommit(liveBefore: String, committed: String, nowMs: Long) {
        if (committed.isEmpty()) return
        val withinTtl = (nowMs - recentGlideCommittedAtMs) in 0L..RECENT_GLIDE_TAIL_TTL_MS
        recentGlideCommittedText = if (withinTtl &&
            recentGlideCommittedText.isNotEmpty() &&
            !liveBefore.endsWith(recentGlideCommittedText)
        ) {
            (recentGlideCommittedText + committed).takeLast(64)
        } else {
            committed.takeLast(64)
        }
        recentGlideCommittedAtMs = nowMs
    }

    private fun setSlotFocusState(focused: Boolean) {
        inSlotFocus = focused
        keyboardWindow?.keyboardView?.inSlotFocus = focused
    }

    /**
     * 句首自动大写：英文模式、没在打字、输入框声明了大写（`CAP_*` 标志，由
     * `getCursorCapsMode` 或 `englishSpaceFsm` 待补空格状态结合光标前文判定句首）时给键盘一个单次 Shift。
     * 网址、邮箱、密码框不给——这几类本就不带 `CAP_*`，这里再明确排除一次。
     */
    private fun updateAutoCaps(overrideBefore: String? = null) {
        val kv = keyboardWindow?.keyboardView ?: return
        val info = currentInputEditorInfo
        val ic = currentInputConnection
        val eligible = autoCapEnabled && latinInput && !directInput && !composing &&
            info != null && ic != null && !noAutoCapField(info)
        if (!eligible) {
            kv.setAutoCaps(false)
            return
        }
        val capsMode = ic.getCursorCapsMode(info.inputType)
        val pendingSpaceCaps = if (capsMode == 0 && englishSpaceFsm.hasPendingAutoSpaceForCaps()) {
            val inputType = info.inputType
            val capSentences = (inputType and InputType.TYPE_TEXT_FLAG_CAP_SENTENCES) != 0
            val capWords = (inputType and InputType.TYPE_TEXT_FLAG_CAP_WORDS) != 0
            val capChars = (inputType and InputType.TYPE_TEXT_FLAG_CAP_CHARACTERS) != 0
            if (capChars) {
                true
            } else if (capSentences || capWords) {
                val before = overrideBefore
                    ?: effectiveBeforeCursor(ic.getTextBeforeCursor(GLIDE_LOCAL_CONTEXT_CHARS, 0)?.toString().orEmpty())
                GlidePostProcessor.effectiveShiftMode(
                    requested = GlideShiftMode.NONE,
                    textBeforeCursor = before,
                    leadingSpace = true,
                    capSentences = capSentences,
                    capWords = capWords,
                ) != GlideShiftMode.NONE
            } else {
                false
            }
        } else {
            false
        }
        kv.setAutoCaps(capsMode != 0 || pendingSpaceCaps)
    }

    private fun isNoAutoSpaceEditor(info: EditorInfo?): Boolean {
        if (info == null) return false
        val inputType = info.inputType
        val variation = inputType and InputType.TYPE_MASK_VARIATION
        return (inputType and InputType.TYPE_MASK_CLASS) == InputType.TYPE_CLASS_TEXT &&
            variation in setOf(
                InputType.TYPE_TEXT_VARIATION_URI,
                InputType.TYPE_TEXT_VARIATION_EMAIL_ADDRESS,
                InputType.TYPE_TEXT_VARIATION_WEB_EMAIL_ADDRESS,
                InputType.TYPE_TEXT_VARIATION_PASSWORD,
                InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD,
                InputType.TYPE_TEXT_VARIATION_WEB_PASSWORD,
            )
    }

    private fun noAutoCapField(info: EditorInfo): Boolean {
        val variation = info.inputType and InputType.TYPE_MASK_VARIATION
        return (info.inputType and InputType.TYPE_MASK_CLASS) != InputType.TYPE_CLASS_TEXT ||
            variation in setOf(
                InputType.TYPE_TEXT_VARIATION_URI,
                InputType.TYPE_TEXT_VARIATION_EMAIL_ADDRESS,
                InputType.TYPE_TEXT_VARIATION_WEB_EMAIL_ADDRESS,
                InputType.TYPE_TEXT_VARIATION_PASSWORD,
                InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD,
                InputType.TYPE_TEXT_VARIATION_WEB_PASSWORD,
            )
    }

    /**
     * 键盘收起（按返回键、宿主主动隐藏）：**清掉组合态**。
     *
     * 这里与 [onFinishInput] 不是一回事：收起键盘只走这一个回调，输入连接还在。
     * 不清的话，编码栏里打到一半的码会在下次弹出键盘时原样冒出来，而用户早已
     * 忘了它——接着按的第一个键就拼进了那串旧码，出来的字完全对不上。
     */
    override fun onFinishInputView(finishingInput: Boolean) {
        activeDragWidthPercent = null
        clearSpaceRulerUi()
        keyboardWindow?.keyboardView?.cancelTransientUi()
        inputRoot?.cancelKeyPreview()
        barView?.dismissClipboardSuggestion()
        activeClipboardSignature = null
        cursorBoundaryHit = false
        lastCursorBoundaryDir = 0
        candidateMenu?.dismiss()
        schemaPicker?.dismiss()
        discardCalibrationPending()
        flushTouchCalibration(force = true)
        abandonComposition()
        super.onFinishInputView(finishingInput)
    }

    /**
     * 用户**点了编辑框**（光标被挪到了别处）：组合态跟着作废。
     *
     * 五笔/拼音的编码是相对「光标当时的位置」积累的，光标一挪，再上屏就落在
     * 新位置，用户看到的是一串字凭空插进了别处。fcitx5 与 Gboard 都在这一刻清组合。
     *
     * API 29 起标记 deprecated，但编辑器至今仍会调它（API 36 亦然）；34+ 另有
     * [onUpdateEditorToolType]，两个都接，谁来都清。
     */
    @Suppress("DEPRECATION", "OVERRIDE_DEPRECATION")
    override fun onViewClicked(focusChanged: Boolean) {
        super.onViewClicked(focusChanged)
        abandonComposition()
    }

    override fun onUpdateEditorToolType(toolType: Int) {
        super.onUpdateEditorToolType(toolType)
        abandonComposition()
    }

    /**
     * 丢弃当前组合（不上屏）。核心走 ESC 语义；宿主侧若开了内联编码，把组合区收掉，
     * 否则那串灰字会留在正文里。空组合时两步都是空操作，随便调。
     */
    private fun abandonComposition() {
        clearGlideState(cancelCommits = true)
        englishSpaceFsm.onCursorMovedOrReset()
        resetEnglishCursorTracking()
        currentAmendUi = AmendUiState.NONE
        lastCandidateEvent = null
        clearSpaceRulerUi()
        setSlotFocusState(false)
        keyboardWindow?.keyboardView?.let { kv ->
            kv.nextKeyLegalMask = 0
            kv.hexOddTailBrake = false
        }
        discardCalibrationPending()
        barView?.resetSentenceEditor()
        session.reset()
        currentInputConnection?.let(::clearInlineComposition)
    }

    /**
     * 宿主组合区里是否挂着我们写进去的内联编码（只在开了 ui.android.inline_preedit 时会有）。
     *
     * 清组合区要分两种：有内联编码时用 `setComposingText("")` 把那串码**删掉**；没有时什么都
     * 不做。`finishComposingText` 不能用来「清」——它只去掉下划线，码会原样留成正文（开着内联编码
     * 打 a 再退格，正文里剩一个 a）；`setComposingText("")` 也不能无条件调——没有组合区时它
     * 作用在选区上，会把用户选中的文字删掉。
     */
    private var hasInlineComposition = false
    private var lastInlinePreedit = ""

    /** 退格下滑恢复用：最近一次输入框里的删除，见 [DeleteUndo] */
    private val deleteUndo = DeleteUndo()

    /** 引擎这一批编辑往输入框里写过字（上屏 / 回退替换）：退格单删期间出现就不记那次删除 */
    private var wroteText = false

    private fun clearInlineComposition(ic: android.view.inputmethod.InputConnection) {
        if (hasInlineComposition) ic.setComposingText("", 1)
        hasInlineComposition = false
        lastInlinePreedit = ""
    }

    /**
     * imeOptions → 回车键动作标签；`null` = 显示默认换行图标。
     *
     * ⚠ 光看 `IME_MASK_ACTION` 是不够的：多行文本框里系统常给出 `IME_ACTION_NEXT`
     * （因为表单后面还有输入框），但**回车在多行框里恒为换行**，照抄就会出现
     * 「键上写着『下一项』、按下去却是换行」——真机实测到的就是这个。
     *
     * 两条否决优先于 action：
     * - `TYPE_TEXT_FLAG_MULTI_LINE`：多行框回车换行，action 只能由别的方式触发
     * - `IME_FLAG_NO_ENTER_ACTION`：宿主明确声明「回车不要执行 action」
     */
    private fun enterActionLabel(info: EditorInfo?): String? {
        if (info == null) return null
        if (!enterPerformsAction(info)) return null
        if (info.actionLabel != null) return info.actionLabel.toString()
        return when (info.imeOptions and EditorInfo.IME_MASK_ACTION) {
            EditorInfo.IME_ACTION_GO -> "前往"
            EditorInfo.IME_ACTION_SEARCH -> "搜索"
            EditorInfo.IME_ACTION_SEND -> "发送"
            EditorInfo.IME_ACTION_NEXT -> "下一项"
            EditorInfo.IME_ACTION_DONE -> "完成"
            EditorInfo.IME_ACTION_PREVIOUS -> "上一项"
            else -> null
        }
    }

    /**
     * 回车是否应执行编辑器动作（而非换行）。
     *
     * **标签与行为共用这一个判据**——分成两处判必然漂移，那正是「显示下一项、
     * 实际换行」的成因。
     */
    private fun enterPerformsAction(info: EditorInfo?): Boolean {
        if (info == null) return false
        if (info.imeOptions and EditorInfo.IME_FLAG_NO_ENTER_ACTION != 0) return false
        if (info.inputType and InputType.TYPE_TEXT_FLAG_MULTI_LINE != 0) return false
        val action = info.imeOptions and EditorInfo.IME_MASK_ACTION
        return action != EditorInfo.IME_ACTION_NONE && action != EditorInfo.IME_ACTION_UNSPECIFIED
    }

    override fun onFinishInput() {
        barView?.dismissClipboardSuggestion()
        activeClipboardSignature = null
        consumedHardKeys.clear()
        keyboardWindow?.keyboardView?.cancelTransientUi()
        inputRoot?.cancelKeyPreview()
        cursorBoundaryHit = false
        lastCursorBoundaryDir = 0
        clearGlideState(cancelCommits = true)
        englishSpaceFsm.onCursorMovedOrReset()
        resetEnglishCursorTracking()
        currentAmendUi = AmendUiState.NONE
        lastCandidateEvent = null
        clearSpaceRulerUi()
        setSlotFocusState(false)
        currentFieldScene = EditorFieldScene.NORMAL
        keyboardWindow?.keyboardView?.let { kv ->
            kv.nextKeyLegalMask = 0
            kv.hexOddTailBrake = false
        }
        discardCalibrationPending()
        flushTouchCalibration(force = true)
        barView?.resetSentenceEditor()
        session.focusLost()
        super.onFinishInput()
    }

    private fun isPasswordField(info: EditorInfo?): Boolean =
        isPasswordInputType(info?.inputType ?: 0)

    private fun cursorStepDpFromConfig(value: String?): Float = when (value) {
        "fine" -> 16f
        "fast" -> 8f
        else -> 12f
    }

    /** 场景自动切换中英：不改写用户的持久化方案设置。 */
    private fun switchLanguageForScene(toEnglish: Boolean) {
        settleBeforeSwitch()
        if (toEnglish) {
            if (!latinInput) {
                sceneSavedChineseSchemaId = session.schemas()
                    .firstOrNull { it.active && it.id != ENGLISH_SCHEMA_ID }?.id
                session.runCommand(EngineCmd.English)
            }
            return
        }
        val schemas = session.schemas()
        val savedId = sceneSavedChineseSchemaId
        sceneSavedChineseSchemaId = null
        val lastId = statePrefs.getString(KEY_LAST_CHINESE, null)
        val target = savedId?.let { id -> schemas.firstOrNull { it.id == id } }
            ?: schemas.firstOrNull { it.active && it.id != ENGLISH_SCHEMA_ID }
            ?: schemas.firstOrNull { it.id == lastId }
            ?: schemas.firstOrNull { it.id == DEFAULT_CHINESE_SCHEMA_ID }
            ?: schemas.firstOrNull { it.id != ENGLISH_SCHEMA_ID }
            ?: return
        session.runCommand(EngineCmd.SelectSchema(target.index))
    }

    private fun applyEditorSceneLanguage() {
        when (editorSceneState.onFieldStart(currentFieldScene, isCurrentlyEnglish = latinInput, editorSession = editorSession)) {
            EditorSceneStateMachine.LangTransition.SWITCH_TO_ENGLISH -> switchLanguageForScene(toEnglish = true)
            EditorSceneStateMachine.LangTransition.RESTORE_CHINESE -> switchLanguageForScene(toEnglish = false)
            EditorSceneStateMachine.LangTransition.NONE -> Unit
        }
    }

    /** EditorInfo 场景感知：密码框直输、网址/邮箱自动切英文与改标点、数字/电话框初始切数字层 */
    private fun applyEditorScene(info: EditorInfo?) {
        val inputType = info?.inputType ?: 0
        val clazz = inputType and InputType.TYPE_MASK_CLASS

        directInput = isPasswordField(info)
        if (directInput) {
            clearGlideState(cancelCommits = true)
            englishSpaceFsm.onCursorMovedOrReset()
            resetEnglishCursorTracking()
            currentAmendUi = AmendUiState.NONE
            setSlotFocusState(false)
            keyboardWindow?.keyboardView?.let { kv ->
                kv.nextKeyLegalMask = 0
                kv.hexOddTailBrake = false
            }
            discardCalibrationPending()
            barView?.resetSentenceEditor()
            session.reset()
        }

        val nextScene = if (directInput) EditorFieldScene.NORMAL else detectFieldScene(inputType)
        val sceneChanged = nextScene != currentFieldScene
        currentFieldScene = nextScene
        if (!directInput && (session as? DeferredSession)?.ready != false) {
            applyEditorSceneLanguage()
        }

        val numericScene = clazz == InputType.TYPE_CLASS_NUMBER ||
            clazz == InputType.TYPE_CLASS_PHONE ||
            clazz == InputType.TYPE_CLASS_DATETIME
        keyboardWindow?.keyboardView?.let { kv ->
            kv.previewEnabled = keyPreviewSetting && !directInput
            kv.glideTypingEnabled = glideTypingEnabled && !directInput
            kv.enterLongPressNewlineEnabled = enterPerformsAction(info) && !directInput && !numericScene
            kv.setLayer(if (numericScene) KeyboardLayer.NUMBER else KeyboardLayer.LETTERS)
            if (sceneChanged) kv.refreshLayout()
            val phone = clazz == InputType.TYPE_CLASS_PHONE
            kv.sideSymbols = if (phone) {
                PHONE_SIDE_SYMBOLS
            } else {
                NumberSideSymbols.parse(userConfig.readAll()[NumberSideSymbols.CONFIG_KEY] as? String)
            }
            kv.resetSideScroll()
        }
    }

    /** 仅在非密码框、非组码/改字态时安全读取一次剪贴板，展示 30s 一键粘贴胶囊。 */
    private fun maybeShowClipboardSuggestion() {
        val bar = barView
        bar?.dismissClipboardSuggestion()
        activeClipboardSignature = null
        if (bar == null || directInput || composing || inSlotFocus) return
        val clip = try {
            getSystemService(android.content.ClipboardManager::class.java)?.primaryClip
        } catch (_: SecurityException) {
            null
        } catch (_: RuntimeException) {
            null
        } ?: return
        if (clip.itemCount <= 0) return
        val desc = clip.description ?: return
        val isPlainOrHtml = desc.hasMimeType(android.content.ClipDescription.MIMETYPE_TEXT_PLAIN) ||
            desc.hasMimeType(android.content.ClipDescription.MIMETYPE_TEXT_HTML)
        if (!isPlainOrHtml) return
        val item = clip.getItemAt(0) ?: return
        val rawCharSeq = try {
            item.text ?: if (item.uri == null) item.coerceToText(this) else null
        } catch (_: RuntimeException) {
            null
        } ?: return
        if (rawCharSeq.length > ClipboardSuggestionTracker.MAX_CLIPBOARD_CHARS) return
        val rawText = rawCharSeq.toString()
        val isSensitive = desc.extras?.let { extras ->
            if (Build.VERSION.SDK_INT >= 33) {
                extras.getBoolean(android.content.ClipDescription.EXTRA_IS_SENSITIVE, false)
            } else {
                extras.getBoolean("android.content.extra.IS_SENSITIVE", false)
            }
        } ?: false
        val suggestion = clipboardTracker.evaluate(
            rawText = rawText,
            timestampMs = desc.timestamp,
            nowMs = System.currentTimeMillis(),
            isSensitive = isSensitive,
        ) ?: return
        activeClipboardSignature = suggestion.signature
        bar.showClipboardSuggestion(suggestion.preview, suggestion.fullText, suggestion.isSensitive)
    }

    /**
     * 把模式与当前方案同步到键盘：中英键、空格上的方案名、⇧ 能否当「分词」。
     *
     * 除了 Status 推送，核心就绪和每次弹出键盘时也要调：核心起来后**不会**主动推一次
     * 初始状态（工具栏推送按「有变化才发」去重），只靠推送的话，刚装好、刚重启时
     * 空格上一直是空的。
     */
    private fun refreshSchemaKeys() {
        val schemas = session.schemas()
        val active = schemas.firstOrNull { it.active }
        // 切到英文方案时，方案列表先变、模式短称后到：只看短称的话中间那一下空格上写的是
        // 英文方案自己的名字（「清风英文」），随即又变「英文」——看着就是闪一下
        val english = latinInput || active?.id == ENGLISH_SCHEMA_ID
        val activeChineseId = active?.takeIf { it.id != ENGLISH_SCHEMA_ID }?.id
            ?: statePrefs.getString(KEY_LAST_CHINESE, null)?.takeIf { it != ENGLISH_SCHEMA_ID }
            ?: DEFAULT_CHINESE_SCHEMA_ID
        syncSubtypes(schemas, if (english && schemas.any { it.id == ENGLISH_SCHEMA_ID }) ENGLISH_SCHEMA_ID else active?.id)
        val schemeSwitchAvailable = schemas.any { it.id == DEFAULT_CHINESE_SCHEMA_ID } &&
            schemas.any { it.id == MOHU_ZRM_SCHEMA_ID }
        // ⚠ 别写成 keyboardView.apply { modeLabel = modeLabel }：块内的 modeLabel
        // 解析成视图自己的属性，等于自赋值，英文模式永远进不去
        keyboardWindow?.keyboardView?.let { kv ->
            kv.modeLabel = modeLabel
            kv.latinInput = latinInput
            kv.activeChineseSchemaId = activeChineseId
            kv.schemeSwitchAvailable = schemeSwitchAvailable
            kv.spaceLabel = if (english) "英文" else active?.name.orEmpty()
            kv.splitChar = if (english) null else session.separatorKey()
        }
        updateAutoCaps()
    }

    /** 切方案 / 中英前收拾正在组的编码：有编码时上屏字母原文。 */
    private fun settleBeforeSwitch() {
        if (!composing || directInput) return
        session.keyPressed(KeyAction.Enter, false)
    }

    private fun isHexLayoutEnabled(): Boolean =
        resources.configuration.orientation != Configuration.ORIENTATION_LANDSCAPE &&
            userConfig.getBoolean(KEY_HEX_LAYOUT, false)

    // ── 会话事件 → 编辑器/候选条 ───────────────────────────────────

    private fun onUiEvent(event: UiEvent) {
        val ic = currentInputConnection
        // 候选一变，菜单记着的下标就指向别的词了——收起，宁可让用户再长按一次
        if (event !is UiEvent.Edits) candidateMenu?.dismiss()
        when (event) {
            is UiEvent.Edits -> applyEdits(ic ?: return, event.ops)
            is UiEvent.Candidates -> {
                symbolHistoryInBar = false
                clearGlideBarStateOnly()
                val page = if (!event.hasCandidates) {
                    com.windinput.ime.core.CandidatePage(emptyList(), 0, 0, 0, revision = event.revision)
                } else {
                    session.candidateWindow(0, CANDIDATE_PREFETCH)
                }
                loadedCandidates = page.items
                loadedComments = page.comments
                loadedSegments = CandidateText.mergeWindowSegments(
                    items = page.items,
                    existingSegments = page.segments,
                    diffRanges = page.diffRanges,
                    offset = 0,
                )
                candidateRevision = if (page.revision != 0L) page.revision else event.revision
                currentAmendUi = event.amendUi
                setSlotFocusState(event.composing && event.amendUi.phase == AmendPhase.SLOT_FOCUS)
                candidateTotal = page.total
                val composingChanged = composing != event.composing
                composing = event.composing
                lastCandidateEvent = if (event.composing || loadedCandidates.isNotEmpty()) event else null
                if (!event.composing || loadedCandidates.isEmpty()) {
                    clearSpaceRulerUi()
                }
                syncSpaceRulerEligibility()
                // Stage-2 async neural refinement only pushes UiEvent.Candidates (no EditOp.SetComposition);
                // sync host inline composing text when segmentation changes.
                if (inlinePreedit &&
                    ic != null &&
                    event.composing &&
                    event.preedit.isNotEmpty() &&
                    !isCompositionPlaceholder(event.preedit) &&
                    event.preedit != lastInlinePreedit
                ) {
                    ic.setComposingText(event.preedit, 1)
                    hasInlineComposition = true
                    lastInlinePreedit = event.preedit
                }
                if (hardKeyboardOnly && composingChanged) updateInputViewShown()
                keyboardWindow?.keyboardView?.let { kv ->
                    val legalMask = if (event.composing && !latinInput) event.nextKeyLegalMask else 0
                    kv.composing = composing
                    kv.nextKeyLegalMask = legalMask
                    kv.hexOddTailBrake = HexGeometry.isOddTailBrakeActive(
                        composing = event.composing,
                        englishMode = latinInput,
                        inSlotFocus = this@WindInputImeService.inSlotFocus,
                        preedit = event.preedit,
                        preeditSegmentDisplays = event.preeditSegments.map { it.display },
                        nextKeyLegalMask = legalMask,
                    )
                    if (composingChanged && composing && !latinInput) kv.splitChar = session.separatorKey()
                }
                updateAutoCaps()

                barView?.setCandidateFrame(
                    items = loadedCandidates,
                    comments = loadedComments,
                    segments = loadedSegments,
                    preedit = event.preedit,
                    modeLabel = event.modeLabel,
                    page = event.page,
                    totalPages = event.totalPages,
                    preeditSegments = event.preeditSegments,
                    amendUi = event.amendUi,
                )
                if (verticalRailEffective() && event.preedit.isNotEmpty()) {
                    oneHandStrip?.candidateRail?.setCandidates(
                        items = loadedCandidates,
                        itemComments = loadedComments,
                        itemSegments = loadedSegments,
                        highlightFirst = true,
                    )
                } else {
                    oneHandStrip?.candidateRail?.setCandidates(emptyList())
                }
                expandedCandidatesWindow?.setCandidates(loadedCandidates, loadedComments, loadedSegments)
                if (loadedCandidates.isEmpty() &&
                    windowManager?.current === expandedCandidatesWindow
                ) {
                    windowManager?.showKeyboard()
                }
            }
            is UiEvent.Status -> {
                lastStatusEvent = event
                modeLabel = event.iconLabel.ifEmpty { if (event.chineseMode) "虎" else "英" }
                val wasLatin = latinInput
                val wasFullWidth = fullWidth
                latinInput = event.latinInput
                fullWidth = event.fullWidth
                if (latinInput) {
                    keyboardWindow?.keyboardView?.let { kv ->
                        kv.nextKeyLegalMask = 0
                        kv.hexOddTailBrake = false
                    }
                }
                if (wasLatin != latinInput || wasFullWidth != fullWidth) {
                    englishSpaceFsm.onCursorMovedOrReset()
                    resetEnglishCursorTracking()
                }
                if (wasLatin != latinInput) {
                    lastRejectedGlideWord = null
                    val stillGlideEligible = glideTypingEnabled && !directInput && (latinInput || isChineseGlideAllowed)
                    if (stillGlideEligible) {
                        clearGlideState(cancelCommits = false)
                    } else {
                        clearGlideState(cancelCommits = true)
                    }
                }
                refreshSchemaKeys()
                if (canGlideInCurrentMode) maybePrewarmGlide()
                // 键面标点形态跟引擎的真值走：英文模式或关了中文标点，键面就显示 ASCII
                keyboardWindow?.keyboardView?.chinesePunct = event.chineseMode && event.chinesePunct
                quickPanelWindow?.updateStatus(event)
                keyboardSelectWindow?.updateStatus(event)
            }
            is UiEvent.Toast -> showToast(event.text)
        }
    }

    /**
     * 执行核心下发的编辑指令流。
     *
     * 每条指令都有 `InputConnection` 的直接对应物——这正是把按键结果从「上屏文本 +
     * 组合区」的三元组改成指令流的理由：智能符号配对、回退替换、配对跳出以前在这里
     * 无处落地，只能被丢弃（不报错、不掉键，单纯功能没有）。
     *
     * `beginBatchEdit` 包住整批：一次按键的多条指令（如「上屏 + 开新组合」）在宿主
     * 撤销栈里应该是一步，也避免中间态触发多次 reflow。
     */
    private fun applyEdits(ic: android.view.inputmethod.InputConnection, ops: List<EditOp>) {
        if (ops.isEmpty()) return
        ic.beginBatchEdit()
        try {
            for (op in ops) {
                when (op) {
                    is EditOp.Commit -> {
                        // commitText 会顶掉组合区里的内联编码
                        ic.commitText(op.text, 1)
                        commitCapture?.append(op.text)
                        if (::glideEngine.isInitialized) glideEngine.clearWorkerContext()
                        hasInlineComposition = false
                        lastInlinePreedit = ""
                        wroteText = true
                        deleteUndo.invalidate()
                    }
                    is EditOp.SetComposition -> {
                        if (op.text.isEmpty() || isCompositionPlaceholder(op.text)) {
                            // 空 = 核心要清组合区（退格清空、ESC…）；占位组合（联想态挂的空格等）
                            // 是桌面 TSF 给候选窗定位光标用的，手机上没有这回事，写进来就是输入框
                            // 里一个带下划线的空格（真机反馈）。两种都只清掉我们的内联编码
                            clearInlineComposition(ic)
                        } else if (inlinePreedit) {
                            // Android InputConnection.setComposingText(text, 1) places caret at end of composing text;
                            // passing >1 jumps past the composing span into subsequent document text.
                            ic.setComposingText(op.text, 1)
                            hasInlineComposition = true
                            lastInlinePreedit = op.text
                        }
                    }
                    // 按**码点**删除：核心按字符计数，deleteSurroundingText 的单位是
                    // UTF-16 code unit，emoji 等增补平面字符会被删半个。
                    is EditOp.DeleteBackward ->
                        ic.deleteSurroundingTextInCodePoints(op.count, 0)
                    is EditOp.ReplaceBackward -> {
                        ic.deleteSurroundingTextInCodePoints(op.count, 0)
                        ic.commitText(op.text, 1)
                        wroteText = true
                        deleteUndo.invalidate()
                    }
                    is EditOp.MoveCursor -> moveCursor(ic, op.delta)
                }
            }
        } finally {
            ic.endBatchEdit()
        }
    }

    /**
     * 核心的占位组合：只由空格 / ZWSP / U+2800 组成（核心按应用兼容规则在三者里挑，见主仓
     * `composition_placeholder`）。移动端原则上不往输入框里放任何占位符。
     */
    private fun isCompositionPlaceholder(text: String): Boolean =
        text.all { it == ' ' || it == '\u200B' || it == '\u2800' }

    /** 相对移动光标：按 Unicode 码点步进（避免拆断 emoji / CJK 扩展区代理对），再换算为文档绝对偏移 */
    private fun moveCursor(ic: android.view.inputmethod.InputConnection, delta: Int) {
        if (delta == 0) return
        val extracted = ic.getExtractedText(ExtractedTextRequest(), 0)
        val text = extracted?.text
        if (extracted == null || text == null) {
            // 拿不到选区时退回方向键（部分宿主不支持 ExtractedText）
            val code = if (delta > 0) KeyEvent.KEYCODE_DPAD_RIGHT else KeyEvent.KEYCODE_DPAD_LEFT
            repeat(kotlin.math.abs(delta)) { sendDownUpKeyEvents(code) }
            return
        }
        val localEnd = extracted.selectionEnd.coerceIn(0, text.length)
        val localTarget = offsetByCodePointsClamped(text, localEnd, delta)
        val pos = (extracted.startOffset.coerceAtLeast(0) + localTarget).coerceAtLeast(0)
        ic.setSelection(pos, pos)
    }

    /** 按 Unicode 码点偏移并安全钳制到 [0, text.length]，保证不落在代理对中间 */
    private fun offsetByCodePointsClamped(text: CharSequence, index: Int, codePointOffset: Int): Int {
        val len = text.length
        var pos = index.coerceIn(0, len)
        if (pos > 0 && pos < len && Character.isLowSurrogate(text[pos])) {
            pos = if (codePointOffset < 0) pos - 1 else pos + 1
        }
        if (codePointOffset == 0) return pos
        var remaining = kotlin.math.abs(codePointOffset)
        if (codePointOffset > 0) {
            while (remaining > 0 && pos < len) {
                pos = try {
                    Character.offsetByCodePoints(text, pos, 1)
                } catch (_: IndexOutOfBoundsException) {
                    len
                }
                remaining--
            }
        } else {
            while (remaining > 0 && pos > 0) {
                pos = try {
                    Character.offsetByCodePoints(text, pos, -1)
                } catch (_: IndexOutOfBoundsException) {
                    0
                }
                remaining--
            }
        }
        return pos.coerceIn(0, len)
    }

    /**
     * 引擎提示：用系统 Toast 而非自绘浮层。
     *
     * IME 进程可以弹 Toast（不需要窗口焦点），而自绘浮层要么占键盘空间、要么得申请
     * 悬浮窗权限——为一句「已切换到五笔」不值得。
     */
    private fun showToast(text: String) {
        if (text.isBlank()) return
        android.widget.Toast.makeText(this, text, android.widget.Toast.LENGTH_SHORT).show()
    }

    // ── 键盘回调 ─────────────────────────────────────────────────

    /**
     * 文字/空格/退格/回车键进核心。翻译、英文自动空格、标点换位都在核心（`press`），这里只管
     * 直出判断。软键（[onKeyAction]）与物理键（[onKeyDown]）共用，区别只在 [source]。
     * @return true = 已处理；false = 引擎不接，调用方走默认行为
     */
    private fun engineKey(action: KeyAction, shifted: Boolean, source: KeySource = KeySource.TOUCH): Boolean {
        if (directInput) return false
        when (action) {
            KeyAction.Escape -> barView?.notifyAmendCancel()
            is KeyAction.Text -> barView?.notifyNormalInputOrBackspace(currentAmendUi.isAmending)
            KeyAction.Backspace -> barView?.markNormalInputOrBackspacePending(currentAmendUi.isAmending)
            KeyAction.Space, KeyAction.Enter -> barView?.resetSentenceEditor()
            else -> Unit
        }
        if (action is KeyAction.Text && latinInput && !composing && action.char in AUTO_SPACE_PUNCT) reportPrecedingText()
        val consumed = session.keyPressed(action, shifted, source)
        if (!consumed && action == KeyAction.Backspace) {
            barView?.resetSentenceEditor()
        }
        return consumed
    }

    /** Hex 5·5 功能键上滑动作 */
    override fun onKeyFunc(name: String) {
        when (name) {
            "symbol_page" -> onKeyAction(KeyAction.SymbolPage, shifted = false)
            "symbol_layer" -> keyboardWindow?.keyboardView?.setLayer(KeyboardLayer.SYMBOLS)
            "amend_jump" -> if (composing) onTriggerAmend()
        }
    }

    override fun onKeyAction(action: KeyAction, shifted: Boolean) {
        when (action) {
            KeyAction.Backspace -> {
                discardCalibrationPending()
                if (glideActionQueue.onBackspaceWhilePending { glideEngine.cancelLatestInFlightCommit() }) {
                    return
                }
                if (glideActionQueue.hasPendingCommits) {
                    glideActionQueue.enqueueOrRun { onKeyAction(action, shifted) }
                    return
                }
                if (tryUndoGlidedWord()) return
                clearGlidePostCommitUi()
                if (latinInput && !directInput && !fullWidth && !composing) {
                    handleEnglishBackspace(action, shifted)
                    return
                }
                recordBackwardDelete { performKeyAction(action, shifted) }
            }
            else -> {
                if (glideActionQueue.hasPendingCommits) {
                    glideActionQueue.enqueueOrRun {
                        val effShifted = if (latinInput &&
                            !directInput &&
                            !composing &&
                            action is KeyAction.Text &&
                            action.char.isLetterOrDigit()
                        ) {
                            val consumedAuto = keyboardWindow?.keyboardView?.consumeAutoShiftForReplay() == true
                            shifted || (action.char.isLowerCase() && consumedAuto)
                        } else {
                            shifted
                        }
                        onKeyAction(action, effShifted)
                    }
                    return
                }
                val consumeSuppress = suppressNextCalibConfirm
                val isConfirmingInput = action is KeyAction.Text || action is KeyAction.Commit ||
                    action == KeyAction.Space || action == KeyAction.Enter
                when {
                    action == KeyAction.SwitchLang || action == KeyAction.SwitchScheme -> {
                        discardCalibrationPending()
                    }
                    isConfirmingInput -> {
                        suppressNextCalibConfirm = false
                        if (!consumeSuppress) {
                            confirmCalibrationPending()
                        }
                    }
                }
                clearGlidePostCommitUi()
                // 输入任何字符都让「恢复刚删的」作废：之后再恢复会插到新字后面
                if (isConfirmingInput) {
                    deleteUndo.invalidate()
                }
                performKeyAction(action, shifted)
            }
        }
    }

    private fun performKeyAction(action: KeyAction, shifted: Boolean) {
        if (action == KeyAction.SwitchLang) {
            toggleLanguage()
            return
        }
        if (action == KeyAction.SwitchScheme) {
            toggleChineseScheme()
            return
        }
        if (action == KeyAction.SymbolPage) {
            symbolWindow?.let { windowManager?.show(it) }
            return
        }
        val useEnglishFsm = latinInput && !directInput && !fullWidth
        if (action is KeyAction.Commit) {
            if (useEnglishFsm && !composing && action.text.length == 1) {
                applyEnglishTapChar(action.text[0])
                return
            }
            // 快捷输入等文本缓冲模式下数字页的数字、算符要进缓冲（`;12+3`），由核心判定；
            // 其余情况核心不收，照旧原样上屏（中文下句点不变「。」，有编码时数字不选词）
            if (!engineKey(action, shifted)) commitDirect(action.text)
            return
        }
        if (useEnglishFsm && !composing) {
            when (action) {
                is KeyAction.Text -> {
                    val effChar = if (shifted && action.char.isLowerCase()) {
                        action.char.uppercaseChar()
                    } else {
                        action.char
                    }
                    applyEnglishTapChar(effChar)
                    return
                }
                KeyAction.Space -> {
                    applyEnglishSpace()
                    return
                }
                KeyAction.Enter -> {
                    if (enterPerformsAction(currentInputEditorInfo)) {
                        englishSpaceFsm.onCursorMovedOrReset()
                        resetEnglishCursorTracking()
                        sendDefaultEditorAction(true)
                    } else {
                        applyEnglishEnter()
                    }
                    return
                }
                else -> Unit
            }
        }
        if (engineKey(action, shifted)) return
        val ic = currentInputConnection
        if (ic == null) {
            android.util.Log.w(TAG, "默认行为无法执行：currentInputConnection 为 null action=$action")
            com.windinput.ime.core.KeyDropStats.global.record(com.windinput.ime.core.KeyDropStats.Reason.NO_INPUT_CONNECTION)
            return
        }
        when (action) {
            is KeyAction.Text -> {
                val ch = if (shifted) action.char.uppercaseChar() else action.char
                ic.commitText(ch.toString(), 1)
            }
            KeyAction.Space -> ic.commitText(" ", 1)
            KeyAction.Backspace -> sendDownUpKeyEvents(KeyEvent.KEYCODE_DEL)
            // 与 enterActionLabel 共用 enterPerformsAction：键面写什么，按下就做什么
            KeyAction.Enter -> {
                if (enterPerformsAction(currentInputEditorInfo)) {
                    sendDefaultEditorAction(true)
                } else {
                    ic.commitText("\n", 1)
                }
            }
            // Shift/SwitchSymbols 由 KeyboardView 内部消化，不会到达这里
            else -> Unit
        }
    }

    private fun handleEnglishBackspace(action: KeyAction, shifted: Boolean) {
        val ic = currentInputConnection
        if (ic == null) {
            englishSpaceFsm.onCursorMovedOrReset()
            resetEnglishCursorTracking()
            recordBackwardDelete { performKeyAction(action, shifted) }
            return
        }
        if (hasNonEmptySelection(ic)) {
            englishSpaceFsm.onCursorMovedOrReset()
            resetEnglishCursorTracking()
            recordBackwardDelete { performKeyAction(action, shifted) }
            updateAutoCaps()
            return
        }
        val nowMs = SystemClock.uptimeMillis()
        val liveBefore = ic.getTextBeforeCursor(PRECEDING_CHARS, 0)?.toString().orEmpty()
        val textBefore = effectiveBeforeCursor(liveBefore, nowMs)
        val mut = englishSpaceFsm.onEnglishBackspace(consumedByGlideUndo = false, textBeforeCursor = textBefore)
        if (mut.swallowKey) {
            if (mut.commitText.isNotEmpty()) {
                deleteUndo.invalidate()
                applyEnglishMutation(mut, textBefore, liveBefore, nowMs)
            } else {
                recordBackwardDelete {
                    applyEnglishMutation(mut, textBefore, liveBefore, nowMs)
                }
            }
            return
        }
        val selBefore = selectionOf(ic)
        recordBackwardDelete { performKeyAction(action, shifted) }
        if (selBefore != null && selBefore[0] == selBefore[1]) {
            englishCursorTracker.recordEdit(
                selStart = selBefore[0],
                selEnd = selBefore[1],
                deleteBefore = 1,
                insertLen = 0,
                nowMs = nowMs,
            )
        } else {
            resetEnglishCursorTracking()
        }
        if (mut.needsAutoCapsRefresh) updateAutoCaps()
    }

    private fun applyEnglishTapChar(ch: Char) {
        val ic = currentInputConnection ?: return
        val nowMs = SystemClock.uptimeMillis()
        val hasSelection = hasNonEmptySelection(ic)
        if (hasSelection) {
            englishSpaceFsm.onCursorMovedOrReset()
            resetEnglishCursorTracking()
            recentGlideCommittedText = ""
            recentGlideCommittedAtMs = 0L
        }
        val liveBefore = ic.getTextBeforeCursor(PRECEDING_CHARS, 0)?.toString().orEmpty()
        val textBefore = if (hasSelection) "" else effectiveBeforeCursor(liveBefore, nowMs)
        val mut = englishSpaceFsm.onEnglishTapChar(
            ch = ch,
            textBeforeCursor = textBefore,
            autoSpaceEnabled = effectiveAutoSpace,
            nowMs = nowMs,
            autoCapStandaloneI = effectiveAutoCapStandaloneI,
        )
        applyEnglishMutation(mut, textBefore, liveBefore, nowMs)
    }

    private fun applyEnglishSpace() {
        val ic = currentInputConnection ?: return
        val nowMs = SystemClock.uptimeMillis()
        val hasSelection = hasNonEmptySelection(ic)
        if (hasSelection) {
            englishSpaceFsm.onCursorMovedOrReset()
            resetEnglishCursorTracking()
            recentGlideCommittedText = ""
            recentGlideCommittedAtMs = 0L
        }
        val liveBefore = ic.getTextBeforeCursor(PRECEDING_CHARS, 0)?.toString().orEmpty()
        val textBefore = if (hasSelection) "" else effectiveBeforeCursor(liveBefore, nowMs)
        val allowAutoSpace = effectiveAutoSpace
        val mut = englishSpaceFsm.onEnglishSpace(
            textBeforeCursor = textBefore,
            autoSpaceEnabled = allowAutoSpace,
            doubleSpacePeriodEnabled = allowAutoSpace,
            nowMs = nowMs,
            autoCapStandaloneI = effectiveAutoCapStandaloneI,
        )
        applyEnglishMutation(mut, textBefore, liveBefore, nowMs)
        if (!mut.needsAutoCapsRefresh) updateAutoCaps()
    }

    private fun applyEnglishEnter() {
        val ic = currentInputConnection ?: return
        val nowMs = SystemClock.uptimeMillis()
        val hasSelection = hasNonEmptySelection(ic)
        if (hasSelection) {
            englishSpaceFsm.onCursorMovedOrReset()
            resetEnglishCursorTracking()
            recentGlideCommittedText = ""
            recentGlideCommittedAtMs = 0L
        }
        val liveBefore = ic.getTextBeforeCursor(PRECEDING_CHARS, 0)?.toString().orEmpty()
        val textBefore = if (hasSelection) "" else effectiveBeforeCursor(liveBefore, nowMs)
        val mut = englishSpaceFsm.onEnglishEnter(
            textBeforeCursor = textBefore,
            autoCapStandaloneI = effectiveAutoCapStandaloneI,
        )
        applyEnglishMutation(mut, textBefore, liveBefore, nowMs)
    }

    private fun applyEnglishMutation(
        mut: TextMutation,
        textBefore: String,
        liveBefore: String = textBefore,
        nowMs: Long = SystemClock.uptimeMillis(),
    ) {
        val ic = currentInputConnection ?: return
        val kept = if (mut.deleteBefore > 0) {
            textBefore.dropLast(mut.deleteBefore.coerceAtMost(textBefore.length))
        } else {
            textBefore
        }
        val afterText = kept + mut.commitText
        if (mut.deleteBefore > 0 || mut.commitText.isNotEmpty()) {
            val selBefore = selectionOf(ic)
            ic.beginBatchEdit()
            try {
                if (mut.deleteBefore > 0) {
                    ic.deleteSurroundingTextInCodePoints(mut.deleteBefore, 0)
                }
                if (mut.commitText.isNotEmpty()) {
                    ic.commitText(mut.commitText, 1)
                }
            } finally {
                ic.endBatchEdit()
            }
            if (::glideEngine.isInitialized) {
                glideEngine.clearWorkerContext()
            }
            if (selBefore != null) {
                englishCursorTracker.recordEdit(
                    selStart = selBefore[0],
                    selEnd = selBefore[1],
                    deleteBefore = mut.deleteBefore,
                    insertLen = mut.commitText.length,
                    nowMs = nowMs,
                )
            } else {
                resetEnglishCursorTracking()
            }
            if (recentGlideCommittedText.isNotEmpty() &&
                (nowMs - recentGlideCommittedAtMs) in 0L..RECENT_GLIDE_TAIL_TTL_MS &&
                !liveBefore.endsWith(recentGlideCommittedText)
            ) {
                val base = if (mut.deleteBefore > 0) {
                    recentGlideCommittedText.dropLast(mut.deleteBefore.coerceAtMost(recentGlideCommittedText.length))
                } else {
                    recentGlideCommittedText
                }
                recentGlideCommittedText = (base + mut.commitText).takeLast(64)
                recentGlideCommittedAtMs = nowMs
            } else {
                recentGlideCommittedText = ""
                recentGlideCommittedAtMs = 0L
            }
            if (mut.deleteBefore == 0 && mut.commitText.length == 1) {
                session.notePassthroughChar(mut.commitText[0])
            } else {
                reportPrecedingText(overrideText = afterText.takeLast(96))
            }
        }
        if (mut.needsAutoCapsRefresh) {
            updateAutoCaps(overrideBefore = afterText)
        }
    }

    private var candidateMenu: CandidateMenuPopup? = null

    override fun onTriggerAmend() {
        if (directInput || !composing) return
        clearGlidePostCommitUi()
        session.triggerAmend()
    }

    override fun onAmendSegmentTapped(spanIndex: Int) {
        if (directInput || !composing) return
        clearGlidePostCommitUi()
        session.focusAmendSpan(spanIndex)
    }

    override fun onExitAmendCapsule() {
        if (directInput || !composing) return
        clearGlidePostCommitUi()
        barView?.notifyAmendConfirm(currentAmendUi.isAmending)
        session.exitAmendCapsule()
    }

    override fun onCancelAmend() {
        if (directInput || !composing) return
        clearGlidePostCommitUi()
        barView?.notifyAmendCancel()
        session.cancelAmend()
    }

    /**
     * 方案选择卡片（长按中英键 / 首次使用）。与 [candidateMenu] 分开：候选一变要收的是候选菜单
     * （它记着的下标会失效），方案卡片跟候选无关——共用一个字段时，键盘刚弹出那一下的状态推送
     * 就把首次使用的卡片收掉了。
     */
    private var schemaPicker: CandidateMenuPopup? = null

    private var inputRoot: InputRootView? = null

    // ── 单手模式（设置项 ui.android.one_hand：off / left / right，ui.android.one_hand_width：60..90%）──

    private var oneHandRow: LinearLayout? = null
    private var panelContainerView: FrameLayout? = null
    private var oneHandStrip: OneHandStrip? = null
    /** 侧栏调宽拖动中的实时占比：拖动期间遇 restartInput 重入 applyOneHand 时不回弹 */
    private var activeDragWidthPercent: Int? = null
    /** 防重入：row.removeView(strip) 会同步派发 ACTION_CANCEL → CANCELLED，避免嵌套改动 oneHandRow 子视图 */
    private var applyingOneHand = false

    private var lastOneHandLeft: Boolean = false

    private fun oneHandMode(): String = userConfig.getString(KEY_ONE_HAND, OneHandStrip.OFF)

    private fun oneHandWidthPercent(): Int =
        OneHandStrip.clampWidthPercent(userConfig.getInt(KEY_ONE_HAND_WIDTH, OneHandStrip.DEFAULT_WIDTH_PERCENT))

    private fun oneHandVerticalEnabled(): Boolean =
        userConfig.getBoolean(OneHandStrip.KEY_VERTICAL_CANDIDATES, true)

    private fun verticalRailConfigured(): Boolean =
        OneHandStrip.isVerticalConfigured(
            mode = oneHandMode(),
            verticalSettingEnabled = oneHandVerticalEnabled(),
            landscape = resources.configuration.orientation == Configuration.ORIENTATION_LANDSCAPE,
            hardKeyboardOnly = hardKeyboardOnly,
        )

    private fun verticalRailEffective(): Boolean =
        verticalRailConfigured() && oneHandStrip?.isVerticalCollapsed != true

    private fun applyBarSettings(bar: BarView) {
        val textSp = userConfig.getInt("ui.android.candidate_text_sp", 21).toFloat()
        val showDividers = userConfig.getBoolean("ui.android.candidate_divider", true)
        bar.candidateBarMode = candidateBarMode()
        bar.setCandidateTextSizeSp(textSp)
        bar.setCandidateShowDividers(showDividers)
        bar.showPageNo = userConfig.getBoolean("ui.android.candidate_page_no", false)
        bar.iconChip = userConfig.getBoolean("ui.android.toolbar_icon_chip", false)
        bar.setVerticalRailState(verticalRailConfigured(), oneHandStrip?.isVerticalCollapsed == true)
        bar.setIncognito(manualIncognito || fieldSuspendsLearning)
        bar.setPinned(visiblePins())
        oneHandStrip?.candidateRail?.let { rail ->
            rail.showDividers = showDividers
            rail.textSizeSp = (textSp * 0.85f).coerceIn(13f, 20f)
        }
    }

    private fun syncSpaceRulerEligibility() {
        val kv = keyboardWindow?.keyboardView ?: return
        val count = if (composing && !glideCandidatesInBar && !symbolHistoryInBar) loadedCandidates.size else 0
        kv.spaceRulerEligible = composing && count >= 2 && !glideCandidatesInBar && !symbolHistoryInBar
        kv.spaceRulerCandidateCount = count
        kv.oneHandMode = oneHandMode()
    }

    private fun setSpaceRulerLockAndHighlight(locked: Boolean, highlightIndex: Int) {
        barView?.setCandidateFrameLocked(locked)
        oneHandStrip?.candidateRail?.setFrameLocked(locked)
        barView?.setCandidateExternalHighlight(highlightIndex)
        oneHandStrip?.candidateRail?.setExternalHighlight(highlightIndex)
    }

    private fun clearSpaceRulerUi() {
        spaceRulerActive = false
        spaceRulerCancelled = false
        spaceRulerCurrentSlot = 0
        spaceRulerLockedItems = emptyList()
        setSpaceRulerLockAndHighlight(locked = false, highlightIndex = -1)
        inputRoot?.hideSpaceRulerBanner()
        keyboardWindow?.keyboardView?.cancelSpaceRuler()
    }

    private fun handleSpaceRulerEvent(event: SpaceCandidateRuler.Event, spaceRect: android.graphics.RectF?) {
        val kv = keyboardWindow?.keyboardView
        when (event) {
            is SpaceCandidateRuler.Event.Activated -> {
                spaceRulerActive = true
                spaceRulerCancelled = false
                spaceRulerCurrentSlot = event.slotIndex
                spaceRulerLockedItems = loadedCandidates
                setSpaceRulerLockAndHighlight(locked = true, highlightIndex = event.slotIndex)
                if (kv != null && spaceRect != null) {
                    inputRoot?.showSpaceRulerBanner(
                        anchorView = kv,
                        spaceRectInAnchor = spaceRect,
                        slotIndex = event.slotIndex,
                        candidateText = spaceRulerLockedItems.getOrNull(event.slotIndex).orEmpty(),
                        cancelled = false,
                    )
                }
            }
            is SpaceCandidateRuler.Event.SlotChanged -> {
                if (!spaceRulerActive) return
                spaceRulerCurrentSlot = event.slotIndex
                if (!spaceRulerCancelled) {
                    setSpaceRulerLockAndHighlight(locked = true, highlightIndex = event.slotIndex)
                }
                if (kv != null && spaceRect != null) {
                    inputRoot?.showSpaceRulerBanner(
                        anchorView = kv,
                        spaceRectInAnchor = spaceRect,
                        slotIndex = event.slotIndex,
                        candidateText = spaceRulerLockedItems.getOrNull(event.slotIndex).orEmpty(),
                        cancelled = spaceRulerCancelled,
                    )
                }
            }
            is SpaceCandidateRuler.Event.CancelStateChanged -> {
                if (!spaceRulerActive) return
                spaceRulerCancelled = event.cancelled
                setSpaceRulerLockAndHighlight(
                    locked = true,
                    highlightIndex = if (event.cancelled) -1 else spaceRulerCurrentSlot,
                )
                if (kv != null && spaceRect != null) {
                    inputRoot?.showSpaceRulerBanner(
                        anchorView = kv,
                        spaceRectInAnchor = spaceRect,
                        slotIndex = spaceRulerCurrentSlot,
                        candidateText = spaceRulerLockedItems.getOrNull(spaceRulerCurrentSlot).orEmpty(),
                        cancelled = event.cancelled,
                    )
                }
            }
            SpaceCandidateRuler.Event.HitBoundary -> Unit
            is SpaceCandidateRuler.Event.Committed -> {
                val expected = spaceRulerLockedItems.getOrNull(event.slotIndex)
                clearSpaceRulerUi()
                if (!expected.isNullOrEmpty()) {
                    onCandidateSelected(event.slotIndex, expected)
                }
            }
            SpaceCandidateRuler.Event.Cancelled -> clearSpaceRulerUi()
        }
    }

    private fun syncVerticalRailCandidates() {
        val rail = oneHandStrip?.candidateRail ?: return
        if (verticalRailEffective() && composing && !glideCandidatesInBar && !symbolHistoryInBar) {
            rail.setCandidates(
                items = loadedCandidates,
                itemComments = loadedComments,
                itemSegments = loadedSegments,
                highlightFirst = true,
            )
        } else {
            rail.setCandidates(emptyList())
        }
    }

    /**
     * 按配置摆放让出的那一条：右手模式键盘靠右、条在左；左手相反；关着就不放。
     * 用 LinearLayout 权重分配键盘与侧栏宽度，旋转屏幕、分屏、折叠屏与左右留边下始终保持准确比例；
     * 侧栏已在目标位置时原地改权重而不 removeView，避免拖动调宽时中断触摸手势。
     */
    private fun applyOneHand() {
        if (applyingOneHand) return
        val row = oneHandRow ?: return
        val panel = panelContainerView ?: return
        val strip = oneHandStrip ?: return
        applyingOneHand = true
        try {
            val mode = oneHandMode()
            val verticalConfigured = verticalRailConfigured()
            val isLeft = mode == OneHandStrip.LEFT
            val leftMirrorChanged = lastOneHandLeft != isLeft
            lastOneHandLeft = isLeft
            barView?.setOneHandMode(mode)
            expandedCandidatesWindow?.setOneHandMode(mode)
            val widthPercent = OneHandStrip.clampWidthPercent(activeDragWidthPercent ?: oneHandWidthPercent())
            val sideGapPx = (userConfig.getInt("ui.android.keyboard_side_gap", 0) * resources.displayMetrics.density).toInt()
            val fullContainerW = if (mode == OneHandStrip.LEFT || mode == OneHandStrip.RIGHT) {
                row.width.takeIf { it > 0 }
                    ?: inputRoot?.let { r -> (r.width - r.paddingLeft - r.paddingRight).takeIf { it > 0 } }
                    ?: (resources.displayMetrics.widthPixels - 2 * sideGapPx).coerceAtLeast(0)
            } else {
                0
            }
            if (mode == OneHandStrip.LEFT || mode == OneHandStrip.RIGHT) {
                val expectedRailPx = ((fullContainerW * (100 - widthPercent)) / 100f).toInt()
                strip.updateState(
                    mode = mode,
                    widthPercent = widthPercent,
                    verticalEnabled = verticalConfigured,
                    expectedWidthPx = expectedRailPx,
                )
                barView?.setVerticalRailState(verticalConfigured, strip.isVerticalCollapsed)
                val panelLp = (panel.layoutParams as? LinearLayout.LayoutParams)
                    ?: LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, widthPercent.toFloat())
                panelLp.width = 0
                panelLp.weight = widthPercent.toFloat()
                panel.layoutParams = panelLp

                val stripWeight = (100 - widthPercent).toFloat()
                val wantIndex = if (mode == OneHandStrip.RIGHT) 0 else 1
                if (strip.parent === row && row.indexOfChild(strip) == wantIndex) {
                    val stripLp = (strip.layoutParams as? LinearLayout.LayoutParams)
                        ?: LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.MATCH_PARENT, stripWeight)
                    stripLp.width = 0
                    stripLp.weight = stripWeight
                    strip.layoutParams = stripLp
                } else {
                    row.removeView(strip)
                    val stripLp = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.MATCH_PARENT, stripWeight)
                    if (mode == OneHandStrip.RIGHT) row.addView(strip, 0, stripLp) else row.addView(strip, stripLp)
                }
            } else {
                activeDragWidthPercent = null
                strip.updateState(mode, widthPercent, verticalEnabled = false)
                barView?.setVerticalRailState(configured = false, collapsed = false)
                if (strip.parent === row) row.removeView(strip)
                val panelLp = (panel.layoutParams as? LinearLayout.LayoutParams)
                    ?: LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
                panelLp.width = 0
                panelLp.weight = 1f
                panel.layoutParams = panelLp
            }
            syncVerticalRailCandidates()
            keyboardWindow?.keyboardView?.let { kv ->
                kv.oneHandMode = mode
                kv.oneHandFullWidthPx = fullContainerW
                if (leftMirrorChanged && isHexLayoutEnabled()) {
                    kv.refreshLayout()
                } else {
                    kv.requestLayout()
                    kv.invalidate()
                }
            }
            syncSpaceRulerEligibility()
            val newPosture = GripPosture.fromOneHandMode(mode)
            if (newPosture != lastCalibPosture) {
                discardCalibrationPending()
                lastCalibPosture = newPosture
            }
            syncCalibrationToKeyboard()
        } finally {
            applyingOneHand = false
        }
    }

    private fun setOneHand(mode: String) {
        activeDragWidthPercent = null
        clearSpaceRulerUi()
        keyboardWindow?.keyboardView?.cancelTransientUi()
        userConfig.put(KEY_ONE_HAND, mode)
        if (mode != OneHandStrip.OFF) userConfig.put(KEY_ONE_HAND_LAST, mode)
        if (barDims() != (KeyboardDimens.barPreeditDp to KeyboardDimens.barMainRowDp)) {
            rebuildAndRehydrateInputView()
            quickPanelWindow?.refresh()
            return
        }
        applyOneHand()
        quickPanelWindow?.refresh()
    }

    private fun setOneHandWidth(percent: Int, phase: OneHandStrip.ResizePhase) {
        val clamped = OneHandStrip.clampWidthPercent(percent)
        when (phase) {
            OneHandStrip.ResizePhase.DRAGGING -> {
                clearSpaceRulerUi()
                keyboardWindow?.keyboardView?.cancelTransientUi()
                inputRoot?.cancelKeyPreview()
                activeDragWidthPercent = clamped
            }
            OneHandStrip.ResizePhase.COMMITTED -> {
                activeDragWidthPercent = null
                userConfig.put(KEY_ONE_HAND_WIDTH, clamped)
            }
            OneHandStrip.ResizePhase.CANCELLED -> activeDragWidthPercent = null
        }
        applyOneHand()
    }

    override fun oneHand(): Boolean = oneHandMode() != OneHandStrip.OFF

    override fun onToggleOneHand() =
        setOneHand(OneHandStrip.toggled(oneHandMode(), userConfig.getString(KEY_ONE_HAND_LAST, "")))

    /** 键盘边距（设置页「键盘布局 → 边距」）；每次弹出键盘重读，改完不用重启 */
    private fun applyGaps() {
        val d = resources.displayMetrics.density
        inputRoot?.setAvoidMode(userConfig.getString("ui.android.nav_avoid", InputRootView.AVOID_AUTO))
        inputRoot?.setGaps(
            bottomPx = (userConfig.getInt("ui.android.keyboard_bottom_gap", 0) * d).toInt(),
            sidePx = (userConfig.getInt("ui.android.keyboard_side_gap", 0) * d).toInt(),
        )
    }

    private val switchHandler = android.os.Handler(android.os.Looper.getMainLooper())
    private val showSwitching = Runnable { barView?.setPreparing(true) }

    override fun onCandidateLongPressed(index: Int) {
        onCandidateLongPressed(index, loadedCandidates.getOrNull(index).orEmpty())
    }

    override fun onCandidateLongPressed(index: Int, expectedText: String) {
        if (glideCandidatesInBar || symbolHistoryInBar) return
        showCandidateMenu(index, expectedText)
    }

    override fun onExpandedCandidateLongPressed(index: Int) {
        onExpandedCandidateLongPressed(index, loadedCandidates.getOrNull(index).orEmpty())
    }

    override fun onExpandedCandidateLongPressed(index: Int, expectedText: String) {
        showCandidateMenu(index, expectedText)
    }

    private fun resolveCandidateMenuIndex(index: Int, expectedText: String): Int? {
        if (expectedText.isEmpty()) {
            return index.takeIf { it >= 0 }
        }
        if (loadedCandidates.getOrNull(index) == expectedText) {
            return index
        }
        val relocated = loadedCandidates.indexOf(expectedText)
        if (relocated >= 0) return relocated
        return if (loadedCandidates.isEmpty() && index >= 0) index else null
    }

    /**
     * 候选长按：先弹提示卡（编码 / 读音 / 释义…，与电脑版悬停气泡同一份模板），卡上「更多操作」
     * 再换成菜单。一段提示都没有的候选（标点、符号）直接给菜单，不弹一张空卡片。
     */
    private fun showCandidateMenu(index: Int, expectedText: String = "") {
        val bar = barView ?: return
        val resolvedIndex = resolveCandidateMenuIndex(index, expectedText) ?: return
        // 标题取已加载的那份（长按的必然是看得见的候选），不为一个字再跨一次 JNI、再算一遍注释
        val title = loadedCandidates.getOrNull(resolvedIndex)
            ?: session.candidateWindow(resolvedIndex, 1).items.firstOrNull().orEmpty()
        val sections = session.candidateTooltip(resolvedIndex)
        candidateMenu?.dismiss()
        if (sections.isEmpty()) {
            showCandidateActions(resolvedIndex, title)
            return
        }
        val hasActions = session.candidateMenu(resolvedIndex).isNotEmpty()
        candidateMenu = CandidateMenuPopup(bar).also { card ->
            card.showTooltip(
                title,
                sections,
                onCopy = { copyCandidate(title) },
                onMore = if (hasActions) ({ showCandidateActions(resolvedIndex, title) }) else null,
            )
        }
    }

    /**
     * 候选操作菜单。菜单项由核心按候选类型给（固顶 / 取消固顶 / 屏蔽或隐藏 / 忘记习惯 / 复制），
     * 与电脑版右键菜单共享 Wave 3 `Pin/Hide` 语义。执行后核心通过 `host.snapshot` 推送新候选，
     * 不用这里手工刷新。「复制」核心不管，在这里写剪贴板。
     */
    private fun showCandidateActions(index: Int, title: String) {
        val bar = barView ?: return
        val resolvedIndex = resolveCandidateMenuIndex(index, title) ?: return
        val items = session.candidateMenu(resolvedIndex)
        candidateMenu?.dismiss()
        if (items.isEmpty()) return
        candidateMenu = CandidateMenuPopup(bar).also { menu ->
            menu.show(title, items) { entry ->
                if (entry.action == "copy") {
                    copyCandidate(title)
                } else {
                    val actionIdx = resolveCandidateMenuIndex(resolvedIndex, title) ?: return@show
                    session.candidateMenuRun(actionIdx, entry.action)
                }
            }
        }
    }

    private fun copyCandidate(text: String) {
        getSystemService(android.content.ClipboardManager::class.java)
            ?.setPrimaryClip(android.content.ClipData.newPlainText("candidate", text))
    }

    override fun onCandidateSelected(index: Int) {
        onCandidateSelected(index, loadedCandidates.getOrNull(index).orEmpty())
    }

    override fun onCandidateSelected(index: Int, expectedText: String) {
        keyboardWindow?.keyboardView?.cancelSpaceRuler()
        if (glideCandidatesInBar) {
            if (!glidePreviewActive) onGlideAlternativeSelected(index)
            return
        }
        if (symbolHistoryInBar) {
            loadedCandidates.getOrNull(index)?.let {
                confirmCalibrationPending()
                recentSymbolStore.record(it)
                commitDirect(it)
                // 与点符号格子一致：没锁定就退回键盘，锁定则停在本页继续点
                if (!isSymbolLocked()) onSymbolBack()
            }
            return
        }
        confirmCalibrationPending()
        barView?.notifyCandidateTapped(currentAmendUi.isAmending)
        session.candidateSelectedMatching(index, expectedText, candidateRevision, autoSpace = true)
    }

    override fun onNeedMoreCandidates() {
        if (glideCandidatesInBar || symbolHistoryInBar) return
        if (loadedCandidates.size >= candidateTotal) return
        val page = session.candidateWindow(loadedCandidates.size, CANDIDATE_CHUNK)
        if (page.rebuilt) {
            // 核心扩容重建了：已显示的前段可能换了顺序，整份重取到同样的长度再加一段，
            // 原地替换（保留滚动位置）——只往后接的话，按下标选词会选到别的词
            // 分段取：核心单次最多给 MAX_WINDOW（200）条，已显示的可能比这还多
            val target = loadedCandidates.size + CANDIDATE_CHUNK
            val items = ArrayList<String>(target)
            val comments = ArrayList<String>(target)
            val segments = ArrayList<List<com.windinput.ime.core.TextSegment>>(target)
            var total = page.total
            var rev = page.revision
            while (items.size < target) {
                val w = session.candidateWindow(items.size, minOf(target - items.size, CANDIDATE_WINDOW_MAX))
                if (w.items.isEmpty()) break
                val mergedChunk = CandidateText.mergeWindowSegments(
                    items = w.items,
                    existingSegments = w.segments,
                    diffRanges = w.diffRanges,
                    offset = items.size,
                )
                // 注释可能比候选短（开关中途切换）：按下标补齐后再接，保证两边一一对应
                comments += com.windinput.ime.keyboard.CandidateBarView.alignComments(w.comments, w.items.size)
                    .takeIf { w.comments.isNotEmpty() } ?: List(w.items.size) { "" }
                segments += CandidateText.align(mergedChunk, w.items.size, emptyList())
                items += w.items
                total = w.total
                if (w.revision != 0L) rev = w.revision
            }
            loadedCandidates = items
            loadedComments = comments
            loadedSegments = segments
            candidateTotal = total
            if (rev != 0L) candidateRevision = rev
            syncSpaceRulerEligibility()
            barView?.replaceCandidates(items, comments, segments)
            if (verticalRailEffective() && composing) {
                oneHandStrip?.candidateRail?.replaceCandidates(items, comments, segments)
            }
            expandedCandidatesWindow?.replaceCandidates(items, comments, segments)
            return
        }
        if (page.items.isEmpty()) return
        val prevCount = loadedCandidates.size
        val mergedMore = CandidateText.mergeWindowSegments(
            items = page.items,
            existingSegments = page.segments,
            diffRanges = page.diffRanges,
            offset = prevCount,
        )
        loadedCandidates = loadedCandidates + page.items
        // 与视图同一种对齐：注释一律按候选下标对得上，谁按下标取都不错位
        if (page.comments.isNotEmpty()) {
            loadedComments = com.windinput.ime.keyboard.CandidateBarView.alignComments(
                loadedComments,
                prevCount,
            ) + page.comments
        }
        if (mergedMore.isNotEmpty()) {
            loadedSegments = CandidateText.align(
                loadedSegments,
                prevCount,
                emptyList(),
            ) + mergedMore
        }
        candidateTotal = page.total
        if (page.revision != 0L) candidateRevision = page.revision
        syncSpaceRulerEligibility()
        barView?.appendCandidates(page.items, page.comments, mergedMore)
        if (verticalRailEffective() && composing) {
            oneHandStrip?.candidateRail?.appendCandidates(page.items, page.comments, mergedMore)
        }
        expandedCandidatesWindow?.appendCandidates(page.items, page.comments, mergedMore)
    }

    /**
     * 中英键：中文方案 ↔ **英文方案**（带词库补全：打 `beau` 出 `beautiful`）。
     *
     * 曾经只能切「系统英文模式」（字母直出、无候选）：切到英文方案后候选来自英文引擎、
     * 上屏却走中文码表。主仓已修（`rust/wind-android/tests/key_flow.rs`
     * `english_schema_commits_latin_not_hanzi` 转绿），现在走方案。引擎里没装英文方案时
     * 仍退回系统英文模式。
     */
    private fun toggleLanguage() {
        editorSceneState.onManualLangSwitch(editorSession)
        sceneSavedChineseSchemaId = null
        // 有编码时先把字母原文上屏再切（两家相同）：用户在中文里打了半截想改打英文，
        // 码不该被吞掉。九宫格例外，见 [settleBeforeSwitch]。
        settleBeforeSwitch()
        val schemas = session.schemas()
        val active = schemas.firstOrNull { it.active }
        if (latinInput) {
            // 回到切走前的中文方案。系统英文模式下引擎报的 active 仍是那个中文方案；
            // 英文方案下 active 是英文，只能靠切走时记下的 id（持久化：输入法进程在
            // 英文里被杀掉后也能原路回去）。
            //
            // ⚠ 绝不要退化成「列表里第一个非英文方案」：方案按文件名排序，
            // 装上拼音后第一个非英文是 pinyin——五笔用户切一次英文再切回来就掉进全拼。
            val lastId = statePrefs.getString(KEY_LAST_CHINESE, null)
            val target = active?.takeIf { it.id != ENGLISH_SCHEMA_ID }
                ?: schemas.firstOrNull { it.id == lastId }
                ?: schemas.firstOrNull { it.id == DEFAULT_CHINESE_SCHEMA_ID }
                ?: schemas.firstOrNull { it.id != ENGLISH_SCHEMA_ID }
                ?: return
            session.runCommand(EngineCmd.SelectSchema(target.index))
            return
        }
        active?.let { statePrefs.edit().putString(KEY_LAST_CHINESE, it.id).apply() }
        val english = schemas.firstOrNull { it.id == ENGLISH_SCHEMA_ID }
        session.runCommand(english?.let { EngineCmd.SelectSchema(it.index) } ?: EngineCmd.English)
    }

    /** Hex R5C3 一键切方案：虎码 ⇄ 魔虎自然码（组码态先经 Space 安全落定当前候选防丢字与 Stage-2 失配）。 */
    private fun toggleChineseScheme() {
        if ((session as? DeferredSession)?.let { !it.ready || it.busy } == true) return
        val schemas = session.schemas()
        val tiger = schemas.firstOrNull { it.id == DEFAULT_CHINESE_SCHEMA_ID }
        val mohu = schemas.firstOrNull { it.id == MOHU_ZRM_SCHEMA_ID }
        if (tiger == null || mohu == null) {
            showToast(if (mohu == null) "未安装魔虎自然码词库" else "未安装虎码词库")
            return
        }
        val active = schemas.firstOrNull { it.active }
        val currentChinese = if (latinInput || active?.id == ENGLISH_SCHEMA_ID) {
            statePrefs.getString(KEY_LAST_CHINESE, DEFAULT_CHINESE_SCHEMA_ID)
        } else {
            active?.id ?: DEFAULT_CHINESE_SCHEMA_ID
        }
        val target = if (currentChinese == MOHU_ZRM_SCHEMA_ID) tiger else mohu
        if (composing && !directInput) {
            engineKey(KeyAction.Space, shifted = false, source = KeySource.TOUCH)
            if (composing) {
                if (loadedCandidates.isNotEmpty()) {
                    engineKey(KeyAction.Space, shifted = false, source = KeySource.TOUCH)
                } else {
                    engineKey(KeyAction.Enter, shifted = false, source = KeySource.TOUCH)
                }
            }
        }
        selectSchemaFromKey(schemas, target, settle = false)
    }

    // ── 系统输入法列表里的当前方案（子类型）────────────────────────

    private val schemaSubtypes by lazy { SchemaSubtypes(this) }

    /** 用户在系统切换器里选了方案、但核心还没就绪：就绪后再切 */
    private var pendingSystemSchema: String? = null

    /**
     * 已按系统切换器里的选择发了切方案、引擎还没报到位：期间推来的状态还是旧方案，
     * 不能拿它去同步系统（会把用户刚选的子类型又改回去）
     */
    private var awaitingSchema: String? = null
    private var awaitingSince = 0L

    /**
     * 方案变了就同步系统当前子类型（[SchemaSubtypes]）。系统那边先被用户改过、还没切过来的，
     * 先按用户的选择切方案，切完的状态推送会再走到这里同步。
     */
    private fun syncSubtypes(schemas: List<SchemaEntry>, currentId: String?) {
        if (schemas.isEmpty()) return
        pendingSystemSchema?.let { wanted ->
            pendingSystemSchema = null
            if (applySystemSchema(schemas, wanted)) return
        }
        awaitingSchema?.let { wanted ->
            // 引擎拒绝了这次切换（或首次编词库太久）也不能一直不同步：等够了就放弃
            val stale = SystemClock.uptimeMillis() - awaitingSince > AWAIT_SCHEMA_MAX_MS
            if (currentId != wanted && !stale) return
            awaitingSchema = null
        }
        schemaSubtypes.sync(schemas, currentId)
    }

    /** 切到系统子类型对应的方案；已是当前方案或没这个方案时不动。@return 是否发了切换 */
    private fun applySystemSchema(schemas: List<SchemaEntry>, id: String): Boolean {
        val current = schemas.getOrNull(currentSchemaIndex(schemas))
        if (current?.id == id) return false
        val target = schemas.firstOrNull { it.id == id } ?: return false
        awaitingSchema = id
        awaitingSince = SystemClock.uptimeMillis()
        selectSchemaFromKey(schemas, target)
        return true
    }

    // 进程冷启动时**不**按系统当前子类型改方案，以引擎记住的为准、再同步给系统：
    // 系统在切回本输入法（`ime set`、别的输入法切过来）时按它自己的子类型历史挑一个，
    // 不一定是用户刚选的——实测按它来会把五笔无端切成英文。只认会话里的回调。

    override fun onCurrentInputMethodSubtypeChanged(newSubtype: InputMethodSubtype) {
        super.onCurrentInputMethodSubtypeChanged(newSubtype)
        // 自己同步过去的那次回调：方案本来就是它，不再切（防回环）
        if (schemaSubtypes.consumeSelfSwitch(newSubtype)) return
        val id = SchemaSubtypes.schemaOf(newSubtype.extraValue) ?: return
        val schemas = session.schemas()
        if (schemas.isEmpty()) {
            pendingSystemSchema = id
            return
        }
        applySystemSchema(schemas, id)
    }

    /** 键盘自己的小状态（设备加密存储，锁屏 Direct Boot 下安全可读），如中英切换前的中文方案 */
    private val statePrefs by lazy { com.windinput.ime.core.DataDirs.deviceProtectedPrefs(this, "ime_state") }

    /**
     * 长按中英键：直接弹方案选择卡片（五笔 / 全拼 / 双拼 / 英文…），点一下就切。
     *
     * 此前是打开快捷面板——方案只占面板顶上一行，还得再点一下，而快捷面板本来就有工具栏
     * 入口。卡片与候选长按菜单同一个组件，点外面只收卡片、不按到底下的键。
     * 切方案走 [DeferredSession] 的后台线程（首次切到拼音要现编词库），不卡主线程。
     */
    override fun onKeyLongPress(action: KeyAction) {
        if (action == KeyAction.Enter) {
            if (keyboardWindow?.keyboardView?.enterLongPressNewlineEnabled == true) {
                if (composing && !directInput) {
                    engineKey(KeyAction.Enter, shifted = false, source = KeySource.TOUCH)
                }
                clearGlidePostCommitUi()
                deleteUndo.invalidate()
                englishSpaceFsm.onCursorMovedOrReset()
                resetEnglishCursorTracking()
                currentInputConnection?.commitText("\n", 1)
            }
            return
        }
        if (action == KeyAction.Space) {
            // 长按空格：切输入法（Gboard 的习惯）或语音（豆包、搜狗的习惯），见设置「长按空格」。
            // 有编码时先丢掉——不然弹出系统选择框回来，编码还悬在条区上
            abandonComposition()
            when (userConfig.getString("ui.android.space_long_press", "none")) {
                "voice" -> if (voiceInputAvailable()) onVoiceInput() else onSwitchInputMethod()
                "switch_ime" -> onSwitchInputMethod()
            }
            return
        }
        if (action != KeyAction.SwitchLang) return
        if (!showSchemaPicker("切换方案")) {
            quickPanelWindow?.let { windowManager?.show(it) } // 核心没起来：退回快捷面板
        }
    }

    /**
     * 首次使用：第一次在普通文本框里弹出键盘时，先弹方案卡片让用户选（豆包、微信首次都先问
     * 键盘类型）。出厂默认是全拼，五笔、双拼用户在这里一眼就能换。
     *
     * 只弹一次（真弹出来了才记下，不管选没选）：关掉就当默认够用，之后随时长按中英键再换。
     * 标记单独一个 prefs 文件——ime_state 在测试脚本里会被整个删掉重置方案，不能连带它。
     * 核心还没起来时不弹（拿不到方案列表），就绪回调里会再试一次。
     *
     * 此前「记过上次中文方案 = 升级上来的老用户」也直接记成已弹：新用户在密码框 / 网址框里
     * 先按了一下中英键就会记下上次方案，之后卡片永远不出——没看到就算弹过。去掉了。
     */
    private fun maybeShowFirstRunPicker() {
        if (onboardingPrefs.getBoolean(KEY_FIRST_PICK_SHOWN, false)) return
        val info = currentInputEditorInfo ?: return
        val cls = info.inputType and android.text.InputType.TYPE_MASK_CLASS
        if (cls != android.text.InputType.TYPE_CLASS_TEXT || suspendsLearning(info.inputType, 0)) return
        val bar = barView ?: return
        // 条区要先量好才能定位卡片
        bar.post {
            if (onboardingPrefs.getBoolean(KEY_FIRST_PICK_SHOWN, false)) return@post
            // 排进来到执行之间键盘可能已经收起：此时弹出用户看不到，标记却记上了
            if (!isInputViewShown || currentInputEditorInfo == null) return@post
            if (showSchemaPicker("选一个输入方案（以后长按中英键随时换）", dismissOnOutside = false)) {
                onboardingPrefs.edit().putBoolean(KEY_FIRST_PICK_SHOWN, true).apply()
            }
        }
    }

    private val onboardingPrefs by lazy {
        com.windinput.ime.core.DataDirs.deviceProtectedPrefs(this, "ime_onboarding")
    }

    private fun showSchemaPicker(title: String, dismissOnOutside: Boolean = true): Boolean {
        val bar = barView ?: return false
        if (bar.width <= 0) return false
        val schemas = session.schemas()
        if (schemas.isEmpty()) return false
        val current = currentSchemaIndex(schemas)
        val entries = schemas.mapIndexed { i, s ->
            com.windinput.ime.core.CandidateMenuEntry(
                label = KeyboardChoices.menuLabelOf(s),
                action = i.toString(),
                enabled = i != current,
                current = i == current,
            )
        } + com.windinput.ime.core.CandidateMenuEntry(SWITCH_IME_LABEL, ACTION_SWITCH_IME, enabled = true)
        candidateMenu?.dismiss()
        schemaPicker?.dismiss()
        schemaPicker = CandidateMenuPopup(bar).also { menu ->
            menu.show(title, entries, dismissOnOutside) { entry ->
                if (entry.action == ACTION_SWITCH_IME) {
                    onSwitchInputMethod()
                    return@show
                }
                entry.action.toIntOrNull()?.let(schemas::getOrNull)
                    ?.let { s -> selectSchemaFromKey(schemas, s) }
            }
        }
        return schemaPicker?.isShowing == true
    }

    /** 方案列表里「当前」那项的下标。英文模式下引擎报的 active 仍是切走前的中文方案，当前要算英文 */
    private fun currentSchemaIndex(schemas: List<SchemaEntry>): Int {
        val english = latinInput
        return schemas.indexOfFirst {
            if (english) it.id == ENGLISH_SCHEMA_ID else it.active && it.id != ENGLISH_SCHEMA_ID
        }
    }

    private fun selectSchemaFromKey(
        schemas: List<SchemaEntry>,
        target: SchemaEntry,
        settle: Boolean = true,
    ) {
        editorSceneState.onManualLangSwitch(editorSession)
        sceneSavedChineseSchemaId = null
        if (target.id != ENGLISH_SCHEMA_ID) {
            statePrefs.edit().putString(KEY_LAST_CHINESE, target.id).apply()
        } else {
            schemas.firstOrNull { it.active && it.id != ENGLISH_SCHEMA_ID }
                ?.let { statePrefs.edit().putString(KEY_LAST_CHINESE, it.id).apply() }
        }
        if (settle) settleBeforeSwitch()
        keyboardWindow?.keyboardView?.let { kv ->
            kv.nextKeyLegalMask = 0
            kv.hexOddTailBrake = false
        }
        discardCalibrationPending()
        session.runCommand(EngineCmd.SelectSchema(target.index))
    }

    override fun longPressOptions(action: KeyAction): KeyboardView.KeyOptions? {
        if (action != KeyAction.SwitchLang) return null
        val schemas = session.schemas()
        if (schemas.isEmpty()) return null
        return KeyboardView.KeyOptions(
            labels = schemas.map(KeyboardChoices::menuLabelOf) + SWITCH_IME_LABEL,
            selected = currentSchemaIndex(schemas).coerceAtLeast(0),
        )
    }

    override fun onLongPressOption(action: KeyAction, index: Int?) {
        if (action != KeyAction.SwitchLang || index == null) return
        val schemas = session.schemas()
        when {
            index >= schemas.size -> {
                abandonComposition()
                onSwitchInputMethod()
            }
            else -> selectSchemaFromKey(schemas, schemas[index])
        }
    }

    /** 空格 / 蜂巢网格横向滑动：组码态移动句中改字游标并展开编辑器，空闲态移动宿主文本光标并按真实位移分级震动 */
    override fun onCursorMove(delta: Int) {
        if (delta == 0) return
        clearGlidePostCommitUi()
        recentGlideCommittedText = ""
        recentGlideCommittedAtMs = 0L
        englishSpaceFsm.onCursorMovedOrReset()
        resetEnglishCursorTracking()
        val dir = if (delta > 0) 1 else -1
        var moved = false
        if (composing && !directInput) {
            val action = if (dir > 0) KeyAction.Right else KeyAction.Left
            repeat(kotlin.math.abs(delta)) {
                if (composing) {
                    val beforeSpan = currentAmendUi.focusSpanIndex
                    val beforePhase = currentAmendUi.phase
                    val beforeRaw = currentAmendUi.focusRawCode
                    engineKey(action, shifted = false, source = KeySource.TOUCH)
                    if (currentAmendUi.focusSpanIndex != beforeSpan ||
                        currentAmendUi.phase != beforePhase ||
                        currentAmendUi.focusRawCode != beforeRaw
                    ) {
                        moved = true
                    }
                }
            }
        } else {
            val ic = currentInputConnection
            val keyCode = if (dir > 0) KeyEvent.KEYCODE_DPAD_RIGHT else KeyEvent.KEYCODE_DPAD_LEFT
            if (ic != null) {
                var hasSel = hasNonEmptySelection(ic)
                repeat(kotlin.math.abs(delta)) {
                    val adjacent = if (dir > 0) {
                        ic.getTextAfterCursor(1, 0)
                    } else {
                        ic.getTextBeforeCursor(1, 0)
                    }
                    if (hasSel || adjacent == null || adjacent.isNotEmpty()) {
                        moved = true
                        hasSel = false
                        sendDownUpKeyEvents(keyCode)
                    }
                }
            } else {
                repeat(kotlin.math.abs(delta)) { sendDownUpKeyEvents(keyCode) }
            }
        }
        val kv = keyboardWindow?.keyboardView
        if (moved) {
            cursorBoundaryHit = false
            lastCursorBoundaryDir = 0
            kv?.let { KeyHaptics.tap(it, KeyHaptics.FeedbackKind.TICK) }
        } else if (!cursorBoundaryHit || lastCursorBoundaryDir != dir) {
            cursorBoundaryHit = true
            lastCursorBoundaryDir = dir
            kv?.let { KeyHaptics.tap(it, KeyHaptics.FeedbackKind.BOUNDARY) }
        }
    }

    override fun onHexDeleteLeft() {
        discardCalibrationPending()
        if (glideActionQueue.onBackspaceWhilePending { glideEngine.cancelLatestInFlightCommit() }) {
            return
        }
        if (glideActionQueue.hasPendingCommits) {
            glideActionQueue.enqueueOrRun { onHexDeleteLeft() }
            return
        }
        if (tryUndoGlidedWord()) return
        clearGlidePostCommitUi()
        if (composing && !directInput) {
            engineKey(KeyAction.Backspace, shifted = false, source = KeySource.TOUCH)
            return
        }
        if (latinInput && !directInput && !fullWidth) {
            handleEnglishBackspace(KeyAction.Backspace, shifted = false)
            return
        }
        recordBackwardDelete { performKeyAction(KeyAction.Backspace, shifted = false) }
    }

    override fun onHexRestoreRight() {
        discardCalibrationPending()
        onBackspaceRestore()
    }

    override fun onHexLetterTapSample(
        ch: Char,
        touchX: Float,
        touchY: Float,
        cellCx: Float,
        cellCy: Float,
        cellRx: Float,
        cellRy: Float,
        eventTimeMs: Long,
    ) {
        if (glideActionQueue.hasPendingCommits || directInput || inSlotFocus ||
            manualIncognito || fieldSuspendsLearning
        ) return
        val kv = keyboardWindow?.keyboardView ?: return
        if (!kv.hexMode) return
        val posture = GripPosture.fromOneHandMode(oneHandMode())
        touchCalibrator.stageTap(
            posture = posture,
            ch = ch,
            touchX = touchX,
            touchY = touchY,
            cellCx = cellCx,
            cellCy = cellCy,
            cellRx = cellRx,
            cellRy = cellRy,
            density = resources.displayMetrics.density,
            nowMs = eventTimeMs,
        )
        suppressNextCalibConfirm = true
        syncCalibrationToKeyboard()
        flushTouchCalibration(force = false)
    }

    override fun onHexCalibrationDiscard() {
        discardCalibrationPending()
    }

    private fun loadTouchCalibration() {
        val enabled = userConfig.getBoolean(TouchCentroidCalibrator.CONFIG_KEY, true)
        val epoch = calibPrefs.getLong(TouchCentroidCalibrator.PREFS_RESET_EPOCH_KEY, 0L)
        if (!calibLoaded) {
            touchCalibrator.decode(calibPrefs.getString(TouchCentroidCalibrator.PREFS_DATA_KEY, null))
            loadedCalibResetEpoch = epoch
            calibLoaded = true
        } else if (epoch != loadedCalibResetEpoch) {
            touchCalibrator.clearAll()
            suppressNextCalibConfirm = false
            touchCalibrator.decode(calibPrefs.getString(TouchCentroidCalibrator.PREFS_DATA_KEY, null))
            loadedCalibResetEpoch = epoch
        }
        touchCalibrator.enabled = enabled
        lastCalibPosture = GripPosture.fromOneHandMode(oneHandMode())
        syncCalibrationToKeyboard()
    }

    private fun syncCalibrationToKeyboard() {
        val kv = keyboardWindow?.keyboardView ?: return
        if (!touchCalibrator.enabled) {
            kv.hexCalibrationOffsetsPx = null
            return
        }
        val posture = GripPosture.fromOneHandMode(oneHandMode())
        touchCalibrator.fillOffsetsPx(posture, resources.displayMetrics.density, calibOffsetsPx)
        kv.hexCalibrationOffsetsPx = calibOffsetsPx
    }

    private fun flushTouchCalibration(force: Boolean) {
        val currentEpoch = calibPrefs.getLong(TouchCentroidCalibrator.PREFS_RESET_EPOCH_KEY, 0L)
        if (calibLoaded && currentEpoch != loadedCalibResetEpoch) {
            touchCalibrator.clearAll()
            suppressNextCalibConfirm = false
            loadedCalibResetEpoch = currentEpoch
            syncCalibrationToKeyboard()
            return
        }
        if (!calibLoaded || !touchCalibrator.dirty) return
        if (!force && touchCalibrator.updatesSinceFlush < TouchCentroidCalibrator.FLUSH_EVERY_UPDATES) return
        val encoded = touchCalibrator.encode()
        touchCalibrator.markFlushed()
        calibPrefs.edit().putString(TouchCentroidCalibrator.PREFS_DATA_KEY, encoded).apply()
    }

    private fun confirmCalibrationPending(nowMs: Long = SystemClock.uptimeMillis()) {
        suppressNextCalibConfirm = false
        if (touchCalibrator.confirmPending(nowMs)) {
            syncCalibrationToKeyboard()
            flushTouchCalibration(force = false)
        }
    }

    private fun discardCalibrationPending() {
        suppressNextCalibConfirm = false
        touchCalibrator.discardPending()
    }

    /**
     * 退格左滑扩选：实时选中光标前 count 个字符。
     *
     * **有编码时不碰宿主文本**：用户正在打字，滑退格的意图是「这串码不要了」，
     * 不是删正文——此前会把编码留着、把输入框里的字选中删掉，与意图完全相反。
     * 有编码时整个手势等价于清空编码（抬手时做，见 [onBackspaceSwipeDelete]）。
     */
    override fun onBackspaceSelect(count: Int) {
        discardCalibrationPending()
        clearGlideState()
        if (composing || count <= 0) return
        val ic = currentInputConnection ?: return
        val extracted = ic.getExtractedText(ExtractedTextRequest(), 0) ?: return
        val text = extracted.text ?: return
        val base = extracted.startOffset.coerceAtLeast(0)
        val localEnd = extracted.selectionEnd.coerceIn(0, text.length)
        val localStart = offsetByCodePointsClamped(text, localEnd, -count)
        ic.setSelection(base + localStart, base + localEnd)
    }

    /** 退格滑动抬手：有编码 → 清空编码；否则删除选区 */
    override fun onBackspaceSwipeDelete() {
        discardCalibrationPending()
        clearGlideState()
        if (composing) {
            abandonComposition()
            return
        }
        val ic = currentInputConnection ?: return
        val selected = ic.getSelectedText(0)
        if (!selected.isNullOrEmpty()) {
            ic.commitText("", 1)
            recordDeleted(ic, selected.toString(), "")
        }
    }

    /**
     * 退格上滑（正上方）抬手：有编码 → 放弃编码；否则删光标前的全部，光标后的内容保留。
     * 有选区先删选区。同样包在批处理里，文本框撤销栈可整体找回
     */
    override fun onBackspaceDeleteBeforeCursor() {
        discardCalibrationPending()
        clearGlideState()
        if (composing) {
            abandonComposition()
            return
        }
        val ic = currentInputConnection ?: return
        ic.beginBatchEdit()
        val selected = ic.getSelectedText(0)?.toString().orEmpty()
        if (selected.isNotEmpty()) ic.commitText("", 1)
        val before = ic.getTextBeforeCursor(CLEAR_ALL_MAX, 0)?.toString().orEmpty()
        if (before.isNotEmpty()) ic.deleteSurroundingText(before.length, 0)
        ic.endBatchEdit()
        recordDeleted(ic, before + selected, "")
    }

    /** 面板里的退格键：单次删除沿用各面板原来的处理，滑动手势与键盘退格同一套宿主实现 */
    private fun panelBackspace(delete: () -> Unit) = object : BackspaceGesture.Listener {
        // 有编码（符号页保留条区，编码仍可见）时先交引擎退格，和键盘退格键一致；引擎不接再走面板自己的删除
        override fun onDelete() {
            discardCalibrationPending()
            if (composing && engineKey(KeyAction.Backspace, false)) return
            recordBackwardDelete(delete)
        }
        override fun longPressDelayMs() = longPressDelayMs.toLong()
        override fun onSelect(count: Int) = onBackspaceSelect(count)
        override fun onSelectionDelete() = onBackspaceSwipeDelete()
        override fun onDeleteBeforeCursor() = onBackspaceDeleteBeforeCursor()
        override fun onClearAll() = onBackspaceClearAll()
        override fun onRestoreDeleted() = onBackspaceRestore()
        override fun canRestoreDeleted() = this@WindInputImeService.canRestoreDeleted()
        override fun swipeEnabled() = backspaceSwipeOn
    }

    override fun symbolBackspaceGesture() = panelBackspace { onSymbolBackspace() }

    /**
     * 退格上滑后左移抬手：有编码 → 清空编码；否则清空整个输入框。
     */
    override fun onBackspaceClearAll() {
        discardCalibrationPending()
        clearGlideState()
        if (composing) {
            abandonComposition()
            return
        }
        val ic = currentInputConnection ?: return
        ic.beginBatchEdit()
        val selected = ic.getSelectedText(0)?.toString().orEmpty()
        if (selected.isNotEmpty()) ic.commitText("", 1)
        val before = ic.getTextBeforeCursor(CLEAR_ALL_MAX, 0)?.toString().orEmpty()
        val after = ic.getTextAfterCursor(CLEAR_ALL_MAX, 0)?.toString().orEmpty()
        if (before.length + after.length > 0) ic.deleteSurroundingText(before.length, after.length)
        ic.endBatchEdit()
        // 恢复后光标回原位：选区（若有）连同光标前的放回前段，光标后的放回后段
        recordDeleted(ic, before + selected, after)
    }

    /**
     * 退格单删（单击、连删的每一下）：删前删后各取光标，两次之间那段就是删掉的，记进 [deleteUndo]。
     * 有编码时退格删的是编码，不记；密码框不记（不在内存里留密码片段）；
     * 引擎这一下顺带往输入框写了字（回退替换等）也不记——那不是单纯的删除。
     */
    private fun recordBackwardDelete(delete: () -> Unit) {
        val ic = currentInputConnection
        val old = if (composing || directInput || ic == null) null else selectionOf(ic)
        if (ic == null || old == null) {
            delete()
            return
        }
        val before = ic.getTextBeforeCursor(UNDO_PEEK_CHARS, 0)?.toString().orEmpty()
        val selected = if (old[0] != old[1]) ic.getSelectedText(0)?.toString().orEmpty() else ""
        wroteText = false
        delete()
        if (wroteText) return
        // KEYCODE_DEL 由应用再投递一次才删，这里读到的可能还是删前的光标：那样 DeleteUndo 会等回报
        val now = selectionOf(ic) ?: return
        deleteUndo.onBackwardDelete(before, selected, old[0], old[1], now[0], now[1], SystemClock.uptimeMillis())
    }

    /** 扩选删 / 删光标前 / 清空之后：记一条，恢复点 = 删完后的光标 */
    private fun recordDeleted(ic: android.view.inputmethod.InputConnection, before: String, after: String) {
        if (directInput) return
        val now = selectionOf(ic) ?: return
        if (now[0] == now[1]) deleteUndo.record(before, after, now[0])
    }

    /** 选区的绝对位置 [起点, 终点]（与 onUpdateSelection 同口径）；拿不到返回 null */
    private fun selectionOf(ic: android.view.inputmethod.InputConnection): IntArray? {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            ic.getSurroundingText(0, 0, 0)?.let {
                if (it.offset >= 0) return intArrayOf(it.offset + it.selectionStart, it.offset + it.selectionEnd)
            }
        }
        val ext = ic.getExtractedText(ExtractedTextRequest(), 0) ?: return null
        return intArrayOf(ext.startOffset + ext.selectionStart, ext.startOffset + ext.selectionEnd)
    }

    /**
     * 退格下滑抬手：把最近一次删除放回原处（清空则先放光标前段、再放后段，光标停在中间）。
     * 恢复前同步核对光标仍在记录点，不在就作废不放——防止把旧内容插到别处
     */
    override fun onBackspaceRestore() {
        clearGlideState()
        if (composing) return
        val ic = currentInputConnection ?: return
        val sel = selectionOf(ic) ?: return
        val e = deleteUndo.take(sel[0], sel[1]) ?: return
        ic.beginBatchEdit()
        if (e.before.isNotEmpty()) ic.commitText(e.before, 1)
        // newCursorPosition = 0：光标停在后段开头，即两段之间
        if (e.after.isNotEmpty()) ic.commitText(e.after, 0)
        ic.endBatchEdit()
    }

    override fun canRestoreDeleted() = !composing && deleteUndo.canRestore

    // ── 工具栏 ───────────────────────────────────────────────────

    override fun onToolbarAction(action: BarView.ToolbarAction) {
        val wm = windowManager ?: return
        when (action) {
            BarView.ToolbarAction.QUICK_PANEL -> quickPanelWindow?.let { wm.show(it) }
            BarView.ToolbarAction.HIDE_IME -> requestHideSelf(0)
        }
    }

    override fun onClipboardPaste(text: String) {
        if (directInput) {
            activeClipboardSignature = null
            return
        }
        activeClipboardSignature?.let { clipboardTracker.markConsumed(it) }
        activeClipboardSignature = null
        clearGlidePostCommitUi()
        recentGlideCommittedText = ""
        recentGlideCommittedAtMs = 0L
        if (::glideEngine.isInitialized) glideEngine.clearWorkerContext()
        englishSpaceFsm.onCursorMovedOrReset()
        resetEnglishCursorTracking()
        deleteUndo.invalidate()
        currentInputConnection?.commitText(text, 1)
        reportPrecedingText()
        updateAutoCaps()
    }

    override fun onClipboardDismiss() {
        activeClipboardSignature?.let { clipboardTracker.markDismissed(it) }
        activeClipboardSignature = null
    }

    // ── 快捷功能面板 ─────────────────────────────────────────────

    override fun onQuickCommand(cmd: EngineCmd) {
        session.runCommand(cmd)
        if (cmd == EngineCmd.ReloadConfig) {
            refreshPanguSpacing()
            refreshDeveloperPack()
        }
    }

    override fun quickSchemas(): List<SchemaEntry> = session.schemas()

    override fun onOpenPanel(target: QuickPanelWindow.Target) {
        clearGlideState()
        val wm = windowManager ?: return
        when (target) {
            QuickPanelWindow.Target.KEYBOARD_SELECT -> keyboardSelectWindow?.let { wm.show(it) }
        }
    }

    // ── 键盘选择面板 ─────────────────────────────────────────────

    override fun onKeyboardSelectSchema(index: Int) {
        val schemas = session.schemas()
        schemas.firstOrNull { it.index == index }?.let { selectSchemaFromKey(schemas, it) }
    }

    override fun onKeyboardManage() = openSettings(SettingsActivity.PAGE_SCHEMA)

    override fun onOpenSettings() = openSettings()

    // ── 工具栏常驻按钮（快捷面板「编辑工具栏」里挑）──────────────────

    override fun toolbarPins(): List<ToolbarItem> =
        ToolbarItem.parse(userConfig.getString(ToolbarItem.CONFIG_KEY, ToolbarItem.DEFAULT_PINS))

    override fun onToolbarPinsChanged(pins: List<ToolbarItem>) {
        userConfig.put(ToolbarItem.CONFIG_KEY, ToolbarItem.format(pins))
        barView?.setPinned(visiblePins())
    }

    /** 实际摆上工具栏的：没有语音输入法时不摆语音，当前方案进不了临时拼音时不摆它 */
    private fun visiblePins(): List<ToolbarItem> = toolbarPins().filter {
        when (it) {
            ToolbarItem.VOICE -> voiceInputAvailable()
            ToolbarItem.TEMP_PINYIN -> tempPinyinAvailable()
            else -> true
        }
    }

    /** 临时拼音是码表方案里临时打一个拼音；拼音、双拼、英文方案用不上 */
    override fun tempPinyinAvailable(): Boolean {
        val active = session.schemas().firstOrNull { it.active } ?: return false
        return !latinInput && active.id !in NON_CODETABLE_SCHEMAS
    }

    override fun onToolbarItemFromPanel(item: ToolbarItem) {
        windowManager?.showKeyboard()
        onToolbarItem(item)
    }

    override fun onToolbarItem(item: ToolbarItem) {
        when (item) {
            ToolbarItem.KEYBOARD -> onOpenPanel(QuickPanelWindow.Target.KEYBOARD_SELECT)
            ToolbarItem.VOICE -> onVoiceInput()
            ToolbarItem.SWITCH_IME -> onSwitchInputMethod()
            ToolbarItem.SETTINGS -> onOpenSettings()
            ToolbarItem.ONE_HAND -> onToggleOneHand()
            ToolbarItem.INCOGNITO -> onToggleIncognito()
            ToolbarItem.TEMP_PINYIN -> sendLeadKey('`')
            ToolbarItem.QUICK_INPUT -> sendLeadKey(';')
        }
    }

    private fun sendLeadKey(key: Char) {
        if (directInput) return
        englishSpaceFsm.onCursorMovedOrReset()
        resetEnglishCursorTracking()
        if (composing) commitDirect("")
        // 工具栏按钮必须进模式：用 PHYSICAL 绕开「触摸 `;` 不是引导键」的开关
        engineKey(KeyAction.Text(key), shifted = false, source = KeySource.PHYSICAL)
    }

    /**
     * 系统输入法选择器。`switchToNextInputMethod` 是盲切，用户看不到切去了哪个；
     * 选择器列出全部已启用输入法，与 Gboard 地球键长按的行为一致。
     */
    override fun onSwitchInputMethod() {
        (getSystemService(INPUT_METHOD_SERVICE) as InputMethodManager).showInputMethodPicker()
    }

    override fun voiceInputAvailable(): Boolean = findVoiceInput() != null

    /** 输入框要求的无痕（应用置了 NO_PERSONALIZED_LEARNING、密码框），每个框重算 */
    private var fieldSuspendsLearning = false

    /**
     * 用户在快捷面板手动开的无痕。只活在本次键盘服务里、不落盘：
     * 忘了关的无痕会让输入法一直「学不会」，进程重启时自动回到正常更安全。
     */
    private var manualIncognito = false

    private fun applyLearningSuspended() {
        val suspended = manualIncognito || fieldSuspendsLearning
        if (suspended) discardCalibrationPending()
        session.setLearningSuspended(suspended)
        recentSymbolStore.paused = suspended
        barView?.setIncognito(suspended)
    }

    override fun incognito(): Boolean = manualIncognito

    override fun incognitoForced(): Boolean = fieldSuspendsLearning

    override fun onToggleIncognito() {
        manualIncognito = !manualIncognito
        applyLearningSuspended()
    }

    /**
     * 语音输入：**转发给系统里带 voice 子类型的输入法**（通常是 Google 语音输入），
     * 说完系统会切回本输入法。自研识别不做（docs/android-ime-features.md §9）。
     */
    override fun onVoiceInput() {
        val (id, subtype) = findVoiceInput() ?: run {
            showToast("没有可用的语音输入法")
            return
        }
        if (android.os.Build.VERSION.SDK_INT >= 28) {
            switchInputMethod(id, subtype)
        } else {
            val token = window?.window?.attributes?.token ?: return
            @Suppress("DEPRECATION")
            (getSystemService(INPUT_METHOD_SERVICE) as InputMethodManager)
                .setInputMethodAndSubtype(token, id, subtype)
        }
    }

    /**
     * 在已启用的输入法里找第一个 `voice` 模式的子类型。
     *
     * 只看**已启用**的：没启用的输入法系统不允许切过去，列出来也是点不通的入口。
     * `allowsImplicitlySelectedSubtypes = true` 是必须的——语音输入法一般不会被
     * 用户手动勾选子类型，全靠系统隐式选中。
     */
    private fun findVoiceInput(): Pair<String, InputMethodSubtype>? {
        val imm = getSystemService(INPUT_METHOD_SERVICE) as InputMethodManager
        for (imi in imm.enabledInputMethodList) {
            val subtype = imm.getEnabledInputMethodSubtypeList(imi, true)
                .firstOrNull { it.mode == "voice" } ?: continue
            return imi.id to subtype
        }
        return null
    }

    /**
     * 打开设置页。
     *
     * `NEW_TASK` 是必须的：输入法服务不是 Activity，没有任务栈可挂；
     * 同时收起键盘，否则设置页起来后键盘悬在上面挡住内容。
     * 给了 [page] / [sub] 就直接进那一页：另加 `CLEAR_TASK` 新开一个设置页，已开着的设置页
     * 停在别处时也落到这一页（路由只在创建时从 intent 读）。
     */
    private fun openSettings(page: String? = null) {
        requestHideSelf(0)
        val intent = android.content.Intent(this, SettingsActivity::class.java)
            .addFlags(android.content.Intent.FLAG_ACTIVITY_NEW_TASK)
        if (page != null) {
            intent.addFlags(android.content.Intent.FLAG_ACTIVITY_CLEAR_TASK)
                .putExtra(SettingsActivity.EXTRA_PAGE, page)
        }
        startActivity(intent)
    }

    override fun onToggleExpanded() {
        if (glideCandidatesInBar) return
        val wm = windowManager ?: return
        if (wm.current === expandedCandidatesWindow) {
            wm.showKeyboard()
        } else {
            expandedCandidatesWindow?.let { wm.show(it) }
        }
    }

    override fun onExpandedCandidateSelected(index: Int) {
        onExpandedCandidateSelected(index, loadedCandidates.getOrNull(index).orEmpty())
    }

    override fun onExpandedCandidateSelected(index: Int, expectedText: String) {
        confirmCalibrationPending()
        barView?.notifyCandidateTapped(currentAmendUi.isAmending)
        session.candidateSelectedMatching(index, expectedText, candidateRevision, autoSpace = true)
        windowManager?.showKeyboard()
    }

    override fun onBackToKeyboard() {
        windowManager?.showKeyboard()
    }

    // ── 分类符号页 ───────────────────────────────────────────────

    override fun onSymbolSelected(symbol: String) {
        confirmCalibrationPending()
        commitDirect(symbol)
    }

    /** 符号页开着时条区候选行放最近用过的符号（点了直接上屏）；为 false 时条区照常 */
    private var symbolHistoryInBar = false

    override fun onSymbolPageShown(shown: Boolean) {
        if (shown) {
            if (composing) return
            val recent = recentSymbolStore.list()
            if (recent.isEmpty()) return
            clearGlideBarStateOnly()
            symbolHistoryInBar = true
            loadedCandidates = recent
            loadedComments = emptyList()
            loadedSegments = emptyList()
            candidateTotal = recent.size
            barView?.setCandidateFrame(recent, preedit = "", modeLabel = "", page = 1, totalPages = 1)
            oneHandStrip?.candidateRail?.setCandidates(emptyList())
            syncSpaceRulerEligibility()
        } else if (symbolHistoryInBar) {
            symbolHistoryInBar = false
            loadedCandidates = emptyList()
            candidateTotal = 0
            barView?.setCandidateFrame(emptyList(), preedit = "", modeLabel = "", page = 1, totalPages = 1)
            oneHandStrip?.candidateRail?.setCandidates(emptyList())
            syncSpaceRulerEligibility()
        }
    }

    override fun onSymbolBackspace() {
        sendDownUpKeyEvents(KeyEvent.KEYCODE_DEL)
    }

    /** 回到进来前的那一层：键盘窗口的层没动过，123 层或数字键盘原样还在 */
    override fun onSymbolBack() {
        windowManager?.showKeyboard()
    }

    override fun isSymbolLocked(): Boolean = userConfig.getBoolean("ui.android.symbol_lock", false)

    override fun onSymbolLockChanged(locked: Boolean) = userConfig.put("ui.android.symbol_lock", locked)

    /**
     * 不经引擎、原样上屏（数字键盘、符号页）。
     * 有编码时先把首选上屏，再接这个字符；补码态下按 Space 整句上屏后再接符号。
     */
    private fun commitDirect(text: String) {
        clearGlidePostCommitUi()
        recentGlideCommittedText = ""
        recentGlideCommittedAtMs = 0L
        if (::glideEngine.isInitialized) glideEngine.clearWorkerContext()
        englishSpaceFsm.onCursorMovedOrReset()
        resetEnglishCursorTracking()
        deleteUndo.invalidate()
        if (composing && !directInput) {
            if (currentAmendUi.isAmending) {
                session.keyPressed(KeyAction.Space, false)
            } else if (loadedCandidates.isNotEmpty()) {
                session.candidateSelectedMatching(0, loadedCandidates[0], candidateRevision, autoSpace = false)
            } else {
                session.keyPressed(KeyAction.Enter, false)
            }
        }
        currentInputConnection?.commitText(text, 1)
    }

    // ── 英文滑行输入（FUTO Swipe）─────────────────────────────────

    private fun maybePrewarmGlide() {
        if (!::glideEngine.isInitialized || !canGlideInCurrentMode) return
        if ((session as? DeferredSession)?.ready == false) return
        glideEngine.prewarm(keyboardWindow?.keyboardView?.currentGlideLayout())
    }

    private fun endsWithCjkOrSentencePunct(text: String): Boolean {
        if (text.isEmpty()) return false
        var idx = text.length
        while (idx > 0) {
            val cp = text.codePointBefore(idx)
            val ch = if (Character.charCount(cp) == 1) cp.toChar() else '\u0000'
            if (ch.isWhitespace()) {
                idx -= Character.charCount(cp)
                continue
            }
            return GlidePostProcessor.isCjkCodePoint(cp) ||
                (ch != '\u0000' && ch in ".!?，。！？；：、（）【】《》「」『』—…")
        }
        return false
    }

    private fun shouldAllowWorkerCarryover(
        beforeCursor: String,
        nowMs: Long = SystemClock.uptimeMillis(),
    ): Boolean {
        if (endsWithCjkOrSentencePunct(beforeCursor)) return false
        if (glideActionQueue.hasPendingCommits) return true
        return recentGlideCommittedText.isNotEmpty() &&
            (nowMs - recentGlideCommittedAtMs) in 0L..RECENT_GLIDE_TAIL_TTL_MS
    }

    override fun onGlideLayoutChanged(spec: GlideGeometry.LayoutSpec) {
        if (::glideEngine.isInitialized) {
            glideEngine.updateLayout(spec)
        }
    }

    override fun onGlidePreview(
        spec: GlideGeometry.LayoutSpec,
        x: FloatArray,
        y: FloatArray,
        t: LongArray,
        count: Int,
        shiftMode: GlideShiftMode,
    ) {
        if (!::glideEngine.isInitialized || !canGlideInCurrentMode) return
        glideDraggingNow = true
        // 中文组码态拖动预览不覆盖中文候选栏（取消时中文预编辑毫发无伤）
        if (composing) return
        val previewEditorSession = editorSession
        val previewLatin = latinInput
        val liveBefore = currentInputConnection
            ?.getTextBeforeCursor(GLIDE_LOCAL_CONTEXT_CHARS, 0)?.toString().orEmpty()
        val beforeCursor = effectiveBeforeCursor(liveBefore)
        val allowCarryover = shouldAllowWorkerCarryover(beforeCursor)
        val contextWords = if (manualIncognito || fieldSuspendsLearning) {
            emptyList()
        } else {
            GlidePostProcessor.extractContextWords(beforeCursor)
        }
        val leadingSpace = GlidePostProcessor.needsLeadingSpace(
            textBeforeCursor = beforeCursor,
            autoSpaceEnabled = effectiveAutoSpace,
            panguSpacingEnabled = panguSpacingEnabled,
        )
        val effShift = computeEffectiveGlideShift(shiftMode, beforeCursor, leadingSpace)

        glideEngine.requestPreview(
            layout = spec,
            rawX = x,
            rawY = y,
            rawT = t,
            pointCount = count,
            contextWords = contextWords,
            allowWorkerCarryover = allowCarryover,
        ) { word ->
            if (previewEditorSession != editorSession ||
                !canGlideInCurrentMode ||
                previewLatin != latinInput ||
                composing ||
                !glideDraggingNow
            ) {
                return@requestPreview
            }
            if (word.isNullOrBlank()) return@requestPreview
            val formatted = GlidePostProcessor.applyCapitalization(word.trim(), effShift)
            showGlideBar(listOf(formatted), preview = true)
        }
    }

    override fun onGlideCommit(
        spec: GlideGeometry.LayoutSpec,
        x: FloatArray,
        y: FloatArray,
        t: LongArray,
        count: Int,
        shiftMode: GlideShiftMode,
    ) {
        glideDraggingNow = false
        if (!::glideEngine.isInitialized || !canGlideInCurrentMode) {
            clearGlideBarOnly()
            return
        }
        if (!latinInput && inSlotFocus) {
            clearGlideBarOnly()
            return
        }
        val commitEditorSession = editorSession
        val commitLatin = latinInput
        val icAtStart = currentInputConnection ?: run {
            clearGlideBarOnly()
            return
        }
        val liveStartBefore = icAtStart.getTextBeforeCursor(GLIDE_LOCAL_CONTEXT_CHARS, 0)?.toString().orEmpty()
        val beforeCursor = effectiveBeforeCursor(liveStartBefore)
        val allowCarryover = shouldAllowWorkerCarryover(beforeCursor)
        val contextWords = if (manualIncognito || fieldSuspendsLearning) {
            emptyList()
        } else {
            GlidePostProcessor.extractContextWords(beforeCursor)
        }

        glideActionQueue.onCommitStarted()
        glideEngine.requestCommit(
            layout = spec,
            rawX = x,
            rawY = y,
            rawT = t,
            pointCount = count,
            contextWords = contextWords,
            allowWorkerCarryover = allowCarryover,
        ) { rawWords ->
            try {
                if (commitEditorSession != editorSession || !canGlideInCurrentMode) {
                    clearGlidePostCommitUi()
                    return@requestCommit
                }
                if (!latinInput && inSlotFocus) {
                    clearGlideBarOnly()
                    return@requestCommit
                }
                val ic = currentInputConnection ?: run {
                    clearGlidePostCommitUi()
                    return@requestCommit
                }
                if (rawWords.isEmpty()) {
                    if (!glideDraggingNow) clearGlideBarOnly()
                    updateAutoCaps()
                    return@requestCommit
                }
                // 中文组码态抬手提交：先安全落定当前中文候选（走 Space 保证 Stage-2 Top-1 一致且零丢字）
                val flushedChinese = if (composing && !latinInput) {
                    val capture = StringBuilder()
                    commitCapture = capture
                    try {
                        engineKey(KeyAction.Space, shifted = false, source = KeySource.TOUCH)
                        if (composing) {
                            if (loadedCandidates.isNotEmpty()) {
                                engineKey(KeyAction.Space, shifted = false, source = KeySource.TOUCH)
                            } else {
                                engineKey(KeyAction.Enter, shifted = false, source = KeySource.TOUCH)
                            }
                        }
                    } finally {
                        commitCapture = null
                    }
                    recentGlideCommittedText = ""
                    recentGlideCommittedAtMs = 0L
                    capture.toString()
                } else {
                    ""
                }
                val nowMs = SystemClock.uptimeMillis()
                val rawLiveBefore = ic.getTextBeforeCursor(GLIDE_LOCAL_CONTEXT_CHARS, 0)?.toString().orEmpty()
                var beforeForSpace = effectiveBeforeCursor(rawLiveBefore, nowMs)
                if (flushedChinese.isNotEmpty() && !beforeForSpace.endsWith(flushedChinese)) {
                    beforeForSpace += flushedChinese
                }
                if (commitLatin && latinInput && !fullWidth) {
                    val preMut = englishSpaceFsm.onBeforeGlideCommit(
                        beforeForSpace,
                        autoCapStandaloneI = effectiveAutoCapStandaloneI,
                    )
                    if (preMut.deleteBefore > 0 || preMut.commitText.isNotEmpty()) {
                        applyEnglishMutation(preMut, beforeForSpace, rawLiveBefore, nowMs)
                        val kept = if (preMut.deleteBefore > 0) {
                            beforeForSpace.dropLast(preMut.deleteBefore.coerceAtMost(beforeForSpace.length))
                        } else {
                            beforeForSpace
                        }
                        beforeForSpace = kept + preMut.commitText
                    }
                }
                val leadingSpace = GlidePostProcessor.needsLeadingSpace(
                    textBeforeCursor = beforeForSpace,
                    autoSpaceEnabled = effectiveAutoSpace,
                    panguSpacingEnabled = panguSpacingEnabled,
                )
                val effShift = computeEffectiveGlideShift(shiftMode, beforeForSpace, leadingSpace)
                val rejected = lastRejectedGlideWord
                lastRejectedGlideWord = null
                val state = GlidePostProcessor.buildCommitState(
                    rawCandidates = rawWords,
                    shiftMode = effShift,
                    leadingSpace = leadingSpace,
                    rejectedTopWord = rejected,
                )
                if (state == null) {
                    if (!glideDraggingNow) clearGlideBarOnly()
                    updateAutoCaps()
                    return@requestCommit
                }
                val originalTop = rawWords.firstOrNull()?.trim()
                if (!rejected.isNullOrEmpty() &&
                    !originalTop.isNullOrEmpty() &&
                    !state.committedWord.equals(originalTop, ignoreCase = true)
                ) {
                    glideEngine.notifyWordReplaced(originalTop, state.committedWord)
                }
                deleteUndo.invalidate()
                val textToCommit = state.committedTextWithSpace
                confirmCalibrationPending(nowMs)
                val selBefore = selectionOf(ic)
                ic.commitText(textToCommit, 1)
                recordRecentGlideCommit(rawLiveBefore, textToCommit, nowMs)
                if (latinInput) {
                    englishSpaceFsm.onGlideCommitted(hadTrailingSpace = false)
                }
                if (selBefore != null) {
                    englishCursorTracker.recordEdit(
                        selStart = selBefore[0],
                        selEnd = selBefore[1],
                        deleteBefore = 0,
                        insertLen = textToCommit.length,
                        nowMs = nowMs,
                    )
                    glideCommitAnchor = englishCursorTracker.expectedCursor
                } else {
                    val fallbackAnchor = selectionOf(ic)?.takeIf { it[0] == it[1] }?.get(0)
                    glideCommitAnchor = fallbackAnchor
                    if (fallbackAnchor != null) {
                        englishCursorTracker.recordAbsolute(
                            expected = fallbackAnchor,
                            nowMs = nowMs,
                            base = (fallbackAnchor - textToCommit.length).coerceAtLeast(0),
                        )
                    } else {
                        englishCursorTracker.reset()
                    }
                }
                glideCommitState = state
                // 连续快滑时词 2 已在拖动预览：照常落盘词 1，但绝不覆写词 2 的实时预览
                if (!glideDraggingNow) {
                    if (state.alternatives.isNotEmpty()) {
                        showGlideBar(state.alternatives, preview = false)
                    } else {
                        clearGlideBarOnly()
                    }
                }
                val afterText = beforeForSpace + textToCommit
                reportPrecedingText(overrideText = afterText.takeLast(96))
                updateAutoCaps(overrideBefore = afterText)
            } finally {
                glideActionQueue.onCommitFinished()
            }
        }
    }

    override fun onGlideCancel() {
        glideDraggingNow = false
        if (::glideEngine.isInitialized) {
            glideEngine.cancelPreviewOnly()
        }
        if (glidePreviewActive || glideCandidatesInBar || glideCommitState != null) {
            val commitState = glideCommitState
            if (commitState != null && !composing && !symbolHistoryInBar && commitState.alternatives.isNotEmpty()) {
                showGlideBar(commitState.alternatives, preview = false)
            } else {
                clearGlideBarOnly()
            }
        }
    }

    private fun computeEffectiveGlideShift(
        requested: GlideShiftMode,
        beforeCursor: String,
        leadingSpace: Boolean,
    ): GlideShiftMode {
        // 中文态滑行仅尊重用户显式 Shift/CapsLock，不走英文句首自动大写
        if (!latinInput) return requested
        val info = currentInputEditorInfo
        val allowAutoCap = autoCapEnabled && info != null && !noAutoCapField(info)
        val inputType = info?.inputType ?: 0
        if (allowAutoCap && (inputType and InputType.TYPE_TEXT_FLAG_CAP_CHARACTERS) != 0) {
            return GlideShiftMode.LOCKED
        }
        val capSentences = allowAutoCap && (inputType and InputType.TYPE_TEXT_FLAG_CAP_SENTENCES) != 0
        val capWords = allowAutoCap && (inputType and InputType.TYPE_TEXT_FLAG_CAP_WORDS) != 0
        return GlidePostProcessor.effectiveShiftMode(
            requested = requested,
            textBeforeCursor = beforeCursor,
            leadingSpace = leadingSpace,
            capSentences = capSentences,
            capWords = capWords,
        )
    }

    private fun onGlideAlternativeSelected(index: Int) {
        val state = glideCommitState ?: run {
            clearGlidePostCommitUi()
            return
        }
        val oldWord = state.committedWord
        val (picked, deleteCp, nextState) = state.pickAlternative(index) ?: return
        val ic = currentInputConnection ?: run {
            clearGlidePostCommitUi()
            return
        }
        val before = ic.getTextBeforeCursor(oldWord.length, 0)?.toString()
        if (before != null && before != oldWord) {
            clearGlidePostCommitUi()
            return
        }
        val nowMs = SystemClock.uptimeMillis()
        val liveFullBefore = ic.getTextBeforeCursor(GLIDE_LOCAL_CONTEXT_CHARS, 0)?.toString().orEmpty()
        val selBefore = selectionOf(ic)
        val oldLen = oldWord.length
        deleteUndo.invalidate()
        ic.beginBatchEdit()
        try {
            ic.deleteSurroundingTextInCodePoints(deleteCp, 0)
            ic.commitText(picked, 1)
        } finally {
            ic.endBatchEdit()
        }
        lastRejectedGlideWord = null
        glideEngine.notifyWordReplaced(oldWord, picked)
        if (latinInput) {
            englishSpaceFsm.onGlideAlternativePicked(hasTrailingSpace = false)
        }
        val replacedTail = if (nextState.leadingSpaceCount > 0) " $picked" else picked
        recentGlideCommittedText = replacedTail.takeLast(64)
        recentGlideCommittedAtMs = nowMs
        val baseCursor = selBefore?.takeIf { it[0] == it[1] }?.get(0) ?: glideCommitAnchor
        if (selBefore != null) {
            englishCursorTracker.recordEdit(
                selStart = selBefore[0],
                selEnd = selBefore[1],
                deleteBefore = oldLen,
                insertLen = picked.length,
                nowMs = nowMs,
            )
            glideCommitAnchor = englishCursorTracker.expectedCursor
        } else {
            val fallbackAnchor = baseCursor?.let { (it - oldLen + picked.length).coerceAtLeast(0) }
                ?: selectionOf(ic)?.takeIf { it[0] == it[1] }?.get(0)
            glideCommitAnchor = fallbackAnchor
            if (fallbackAnchor != null) {
                englishCursorTracker.recordAbsolute(
                    expected = fallbackAnchor,
                    nowMs = nowMs,
                    base = baseCursor ?: fallbackAnchor,
                )
            } else {
                englishCursorTracker.reset()
            }
        }
        glideCommitState = nextState
        showGlideBar(nextState.alternatives, preview = false)
        val prefix = liveFullBefore.dropLast(oldLen.coerceAtMost(liveFullBefore.length))
        val afterText = prefix + picked
        reportPrecedingText(overrideText = afterText.takeLast(96))
        updateAutoCaps(overrideBefore = afterText)
    }

    /**
     * 滑行后立即按退格（或蜂巢左滑首步）：整词删除刚上屏的滑行词（含自动补出的前导空格），
     * 并写入 [deleteUndo] 以便退格下滑一键恢复；同时记录被撤回词，重滑同词优先升 #2。
     */
    private fun tryUndoGlidedWord(): Boolean {
        val state = glideCommitState ?: return false
        if (composing || directInput) {
            clearGlidePostCommitUi()
            return false
        }
        val ic = currentInputConnection ?: return false
        val selected = ic.getSelectedText(0)
        if (!selected.isNullOrEmpty()) {
            clearGlidePostCommitUi()
            return false
        }
        val expected = state.committedTextWithSpace
        val before = ic.getTextBeforeCursor(expected.length, 0)?.toString()
        if (before != null && before != expected) {
            clearGlidePostCommitUi()
            return false
        }
        val selBefore = selectionOf(ic)
        val undoBase = selBefore?.takeIf { it[0] == it[1] }?.get(0) ?: glideCommitAnchor
        val expectedAnchor = undoBase?.let { (it - expected.length).coerceAtLeast(0) }
        val undoneWord = state.committedWord
        clearGlidePostCommitUi(keepRejectedWord = true)
        recentGlideCommittedText = ""
        lastRejectedGlideWord = undoneWord
        glideEngine.notifyWordUndone(undoneWord)
        if (latinInput) {
            englishSpaceFsm.onEnglishBackspace(consumedByGlideUndo = true, textBeforeCursor = expected)
        }
        ic.beginBatchEdit()
        try {
            ic.deleteSurroundingTextInCodePoints(state.totalUndoCodePoints, 0)
        } finally {
            ic.endBatchEdit()
        }
        val undoNowMs = SystemClock.uptimeMillis()
        val resolvedUndoAnchor = if (selBefore != null) {
            englishCursorTracker.recordEdit(
                selStart = selBefore[0],
                selEnd = selBefore[1],
                deleteBefore = expected.length,
                insertLen = 0,
                nowMs = undoNowMs,
            )
        } else if (expectedAnchor != null) {
            englishCursorTracker.recordAbsolute(
                expected = expectedAnchor,
                nowMs = undoNowMs,
                base = undoBase,
            )
            expectedAnchor
        } else {
            englishCursorTracker.reset()
            null
        }
        if (resolvedUndoAnchor != null) {
            if (!directInput) deleteUndo.record(expected, "", resolvedUndoAnchor)
        } else {
            recordDeleted(ic, expected, "")
        }
        reportPrecedingText()
        updateAutoCaps()
        return true
    }

    private fun onGlideSelectionUpdate(newSelStart: Int, newSelEnd: Int) {
        if (englishCursorTracker.onSelectionUpdate(newSelStart, newSelEnd, SystemClock.uptimeMillis())) {
            recentGlideCommittedText = ""
            recentGlideCommittedAtMs = 0L
            if (glideCommitState != null) {
                clearGlidePostCommitUi()
            }
            englishSpaceFsm.onCursorMovedOrReset()
        }
    }

    private fun showGlideBar(items: List<String>, preview: Boolean) {
        symbolHistoryInBar = false
        glideCandidatesInBar = items.isNotEmpty()
        glidePreviewActive = preview && items.isNotEmpty()
        loadedCandidates = items
        loadedComments = emptyList()
        loadedSegments = emptyList()
        candidateTotal = items.size
        barView?.setCandidateFrame(
            items = items,
            preedit = "",
            modeLabel = "",
            page = 1,
            totalPages = 1,
            allowExpand = false,
            highlightFirst = preview,
        )
        oneHandStrip?.candidateRail?.setCandidates(emptyList())
        syncSpaceRulerEligibility()
    }

    private fun clearGlideBarOnly() {
        val wasInBar = glideCandidatesInBar
        glideCandidatesInBar = false
        glidePreviewActive = false
        if (wasInBar && !composing && !symbolHistoryInBar) {
            loadedCandidates = emptyList()
            loadedComments = emptyList()
            loadedSegments = emptyList()
            candidateTotal = 0
            barView?.setCandidateFrame(
                items = emptyList(),
                preedit = "",
                modeLabel = "",
                page = 1,
                totalPages = 1,
            )
            syncSpaceRulerEligibility()
        }
    }

    private fun clearGlideBarStateOnly() {
        glideCandidatesInBar = false
        glidePreviewActive = false
        glideCommitState = null
        glideCommitAnchor = null
    }

    private fun clearGlidePostCommitUi(keepRejectedWord: Boolean = false) {
        glideCommitState = null
        glideCommitAnchor = null
        if (!keepRejectedWord) {
            lastRejectedGlideWord = null
        }
        clearGlideBarOnly()
    }

    private fun clearGlideState(cancelCommits: Boolean = true) {
        if (cancelCommits) {
            if (::glideEngine.isInitialized) {
                glideEngine.cancelPending()
            }
            glideActionQueue.clearAll()
            glideDraggingNow = false
            recentGlideCommittedText = ""
            recentGlideCommittedAtMs = 0L
        }
        clearGlidePostCommitUi()
    }
}
