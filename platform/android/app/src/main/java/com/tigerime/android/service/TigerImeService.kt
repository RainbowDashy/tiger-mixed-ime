package com.tigerime.android.service

import android.content.BroadcastReceiver
import android.content.ClipData
import android.content.ClipDescription
import android.content.ClipboardManager
import android.content.ComponentCallbacks2
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.res.Configuration
import android.graphics.Color
import android.inputmethodservice.InputMethodService
import android.os.Build
import android.os.SystemClock
import android.text.InputType
import android.view.KeyEvent
import android.view.View
import android.view.ViewGroup
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputConnection
import android.view.inputmethod.InputMethodManager
import android.widget.FrameLayout
import android.widget.LinearLayout
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import com.tigerime.android.bridge.DecodeConfig
import com.tigerime.android.bridge.EngineRuntimeState
import com.tigerime.android.bridge.KeyActionJson
import com.tigerime.android.bridge.SessionSnapshot
import com.tigerime.android.bridge.TigerEngineManager
import com.tigerime.android.bridge.TigerJson
import com.tigerime.android.bridge.TigerPreferences
import com.tigerime.android.ui.bar.PreeditCandidateBar
import com.tigerime.android.ui.keyboard.EnterIconKind
import com.tigerime.android.ui.keyboard.KeyboardLayer
import com.tigerime.android.ui.keyboard.KeyboardView
import com.tigerime.android.ui.panel.TextEditPanel
import com.tigerime.android.ui.settings.MainActivity
import com.tigerime.android.ui.theme.KeyboardPalette
import com.tigerime.android.ui.theme.KeyboardTheme
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.launch

class TigerImeService : InputMethodService() {

    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)

    private lateinit var prefs: TigerPreferences
    private lateinit var palette: KeyboardPalette

    private var rootContainer: LinearLayout? = null
    private var preeditBar: PreeditCandidateBar? = null
    private var keyboardView: KeyboardView? = null
    private var textEditPanel: TextEditPanel? = null
    private var isTextEditPanelOpen: Boolean = false

    private val packageSessions = LinkedHashMap<String, Long>(16, 0.75f, true)
    private var activePackage: String = "default"
    private var activeSessionId: Long = 0L
    private var lastSnapshot: SessionSnapshot? = null

    private var isPasswordOrRawField: Boolean = false
    private var isRawNullType: Boolean = false
    private var isIncognitoNoLearn: Boolean = false
    private var currentImeAction: Int = EditorInfo.IME_ACTION_UNSPECIFIED
    private var hasRecentEngineCommit: Boolean = false

    // Android 12+ privacy-friendly clipboard suggestion cache (checks ClipDescription.timestamp
    // before reading primaryClip so re-focusing text fields never spams system clipboard toasts!)
    private var cachedClipTimestamp: Long = -1L
    private var cachedClipText: String? = null
    private var dismissedClipTimestamp: Long = -1L

    // Suppress echo loops when our own commitText / setComposingText triggers onUpdateSelection
    private var suppressSelectionSyncDepth: Int = 0
    private var currentSelStart: Int = -1
    private var currentSelEnd: Int = -1

    private val refinedObserver: (Long, Long) -> Unit = { sessionId, revision ->
        if (sessionId == activeSessionId && sessionId != 0L) {
            val curRev = lastSnapshot?.revision ?: 0L
            if (revision >= curRev) {
                val refined = TigerEngineManager.pollRefined(sessionId, revision)
                if (refined != null) {
                    applySnapshot(refined, fromBackgroundRefinement = true)
                }
            }
        }
    }

    private val userUnlockReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context, intent: Intent?) {
            if (intent?.action == Intent.ACTION_USER_UNLOCKED) {
                packageSessions.clear()
                activeSessionId = 0L
                TigerEngineManager.ensureLoadedAsync(applicationContext)
            }
        }
    }

    override fun onCreate() {
        super.onCreate()
        prefs = TigerPreferences(this)
        palette = KeyboardTheme.resolve(this, prefs.themeMode)

        TigerEngineManager.addRefinedObserver(refinedObserver)
        TigerEngineManager.ensureLoadedAsync(this)

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            registerReceiver(
                userUnlockReceiver,
                IntentFilter(Intent.ACTION_USER_UNLOCKED),
                Context.RECEIVER_NOT_EXPORTED,
            )
        } else {
            @Suppress("UnspecifiedRegisterReceiverFlag")
            registerReceiver(userUnlockReceiver, IntentFilter(Intent.ACTION_USER_UNLOCKED))
        }

        serviceScope.launch {
            TigerEngineManager.state.collectLatest { state ->
                when (state) {
                    is EngineRuntimeState.Ready -> {
                        if (currentInputEditorInfo != null) {
                            ensureSessionForEditor(currentInputEditorInfo)
                            refreshToolbarQuickStates()
                        }
                        updateSpacebarHint()
                    }
                    is EngineRuntimeState.Loading, EngineRuntimeState.Uninitialized -> {
                        keyboardView?.modeHintLabel = "加载中…"
                    }
                    is EngineRuntimeState.Failed -> {
                        keyboardView?.modeHintLabel = "英文"
                    }
                }
            }
        }
    }

    override fun onDestroy() {
        TigerEngineManager.removeRefinedObserver(refinedObserver)
        runCatching { unregisterReceiver(userUnlockReceiver) }
        serviceScope.cancel()
        super.onDestroy()
    }

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        palette = KeyboardTheme.resolve(this, prefs.themeMode)
        rootContainer?.setBackgroundColor(palette.keyboardBg)
        preeditBar?.updatePalette(palette)
        keyboardView?.updatePalette(palette)
        textEditPanel?.updatePalette(palette)
        syncImeNavigationBarAppearance()
    }

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        if (level >= ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN) {
            if (TigerEngineManager.isReady()) {
                TigerEngineManager.bridgeRequestJson("GET", "/api/stats")
            }
        }
    }

    // Never cover the whole screen in landscape mode — keep host app visible!
    override fun onEvaluateFullscreenMode(): Boolean = false

    override fun onCreateInputView(): View {
        palette = KeyboardTheme.resolve(this, prefs.themeMode)

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            clipChildren = false
            clipToPadding = false
            setBackgroundColor(palette.keyboardBg)
            layoutParams = ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }

        val bar = PreeditCandidateBar(this, palette).apply {
            hapticEnabled = prefs.hapticEnabled
            bottomOffsetDp = prefs.bottomOffsetDp
            listener = barListener
        }

        val bodyFrame = FrameLayout(this).apply {
            clipChildren = false
            clipToPadding = false
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }

        val kb = KeyboardView(this, palette).apply {
            hapticStrength = prefs.hapticStrength
            soundEnabled = prefs.soundOnKeypress
            popupEnabled = prefs.keyPopupEnabled
            showNumberRow = prefs.showNumberRow
            keyboardHeightDp = prefs.keyboardHeightDp
            bottomOffsetDp = prefs.bottomOffsetDp
            longPressDelayMs = prefs.longPressDelayMs.toLong()
            oneHandedMode = prefs.oneHandedMode
            listener = keyboardListener
        }

        val editPad = TextEditPanel(this, palette).apply {
            hapticEnabled = prefs.hapticEnabled
            bottomOffsetDp = prefs.bottomOffsetDp
            listener = textEditListener
        }

        bodyFrame.addView(kb)
        // Mount TextEditPanel & Expandable Candidate Grid over the exact same FrameLayout height as KeyboardView
        bodyFrame.addView(editPad)
        bodyFrame.addView(bar.expandedPanel)

        root.addView(bar)
        root.addView(bodyFrame)

        ViewCompat.setOnApplyWindowInsetsListener(root) { view, insets ->
            val sysBars = insets.getInsets(
                WindowInsetsCompat.Type.navigationBars() or WindowInsetsCompat.Type.displayCutout()
            )
            view.setPadding(sysBars.left, 0, sysBars.right, sysBars.bottom)
            insets
        }

        rootContainer = root
        preeditBar = bar
        keyboardView = kb
        textEditPanel = editPad
        isTextEditPanelOpen = false

        syncImeNavigationBarAppearance()
        updateSpacebarHint()
        refreshToolbarQuickStates()
        return root
    }

    private fun syncImeNavigationBarAppearance() {
        val imeWin = window?.window ?: return
        WindowCompat.setDecorFitsSystemWindows(imeWin, false)
        @Suppress("DEPRECATION")
        imeWin.navigationBarColor = Color.TRANSPARENT
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            imeWin.isNavigationBarContrastEnforced = false
        }
        val root = rootContainer ?: imeWin.decorView
        WindowCompat.getInsetsController(imeWin, root).isAppearanceLightNavigationBars = !palette.isDark
    }

    override fun onStartInput(attribute: EditorInfo?, restarting: Boolean) {
        super.onStartInput(attribute, restarting)
        TigerEngineManager.ensureLoadedAsync(this)
        inspectEditorInfo(attribute)
        currentSelStart = attribute?.initialSelStart ?: -1
        currentSelEnd = attribute?.initialSelEnd ?: -1
        hasRecentEngineCommit = false
        ensureSessionForEditor(attribute)
        syncHostLeftContext()
    }

    override fun onStartInputView(info: EditorInfo?, restarting: Boolean) {
        super.onStartInputView(info, restarting)
        // Reload user UI preferences cleanly
        palette = KeyboardTheme.resolve(this, prefs.themeMode)
        rootContainer?.setBackgroundColor(palette.keyboardBg)
        syncImeNavigationBarAppearance()

        setTextEditPanelVisible(false)

        preeditBar?.apply {
            hapticEnabled = prefs.hapticEnabled
            bottomOffsetDp = prefs.bottomOffsetDp
            updatePalette(palette)
        }
        keyboardView?.apply {
            updatePalette(palette)
            hapticStrength = prefs.hapticStrength
            soundEnabled = prefs.soundOnKeypress
            popupEnabled = prefs.keyPopupEnabled
            showNumberRow = prefs.showNumberRow
            keyboardHeightDp = prefs.keyboardHeightDp
            bottomOffsetDp = prefs.bottomOffsetDp
            longPressDelayMs = prefs.longPressDelayMs.toLong()
            oneHandedMode = prefs.oneHandedMode
        }
        textEditPanel?.apply {
            hapticEnabled = prefs.hapticEnabled
            bottomOffsetDp = prefs.bottomOffsetDp
            updatePalette(palette)
        }

        inspectEditorInfo(info)
        val desiredLayer = when (info?.inputType?.and(InputType.TYPE_MASK_CLASS)) {
            InputType.TYPE_CLASS_NUMBER,
            InputType.TYPE_CLASS_PHONE,
            InputType.TYPE_CLASS_DATETIME -> KeyboardLayer.NUMPAD
            else -> KeyboardLayer.QWERTY
        }
        keyboardView?.setKeyboardLayer(desiredLayer)
        ensureSessionForEditor(info)
        syncHostLeftContext()
        refreshToolbarQuickStates()
    }

    override fun onFinishInputView(finishingInput: Boolean) {
        clearPendingPreeditOnExit()
        setTextEditPanelVisible(false)
        super.onFinishInputView(finishingInput)
    }

    override fun onFinishInput() {
        clearPendingPreeditOnExit()
        super.onFinishInput()
    }

    override fun onUpdateSelection(
        oldSelStart: Int,
        oldSelEnd: Int,
        newSelStart: Int,
        newSelEnd: Int,
        candidatesStart: Int,
        candidatesEnd: Int,
    ) {
        super.onUpdateSelection(oldSelStart, oldSelEnd, newSelStart, newSelEnd, candidatesStart, candidatesEnd)
        currentSelStart = newSelStart
        currentSelEnd = newSelEnd

        if (suppressSelectionSyncDepth > 0) {
            return
        }

        if (lastSnapshot?.hasActivePreedit == true &&
            (!prefs.inlineComposingText || candidatesStart == -1)
        ) {
            resetEnginePreeditOnly()
        }
        hasRecentEngineCommit = false
        syncHostLeftContext()
    }

    // Physical / Bluetooth keyboard Scheme-A support (tablets, foldables, DeX)
    override fun onKeyDown(keyCode: Int, event: KeyEvent): Boolean {
        if (!isInputViewShown || isPasswordOrRawField) {
            return super.onKeyDown(keyCode, event)
        }
        if (event.isCtrlPressed || event.isAltPressed || event.isMetaPressed) {
            return super.onKeyDown(keyCode, event)
        }

        val composing = lastSnapshot?.hasActivePreedit == true
        when (keyCode) {
            KeyEvent.KEYCODE_SPACE -> {
                if (!composing) return super.onKeyDown(keyCode, event)
                handleSpacePress()
                return true
            }
            KeyEvent.KEYCODE_ENTER, KeyEvent.KEYCODE_NUMPAD_ENTER -> {
                if (!composing) return super.onKeyDown(keyCode, event)
                handleEnterPress()
                return true
            }
            KeyEvent.KEYCODE_DEL -> {
                if (!composing) {
                    if (hasRecentEngineCommit && activeSessionId != 0L && !isIncognitoNoLearn) {
                        TigerEngineManager.processKeyFast(activeSessionId, KeyActionJson.BACKSPACE, false)
                        hasRecentEngineCommit = false
                    }
                    return super.onKeyDown(keyCode, event)
                }
                handleBackspacePress()
                return true
            }
            KeyEvent.KEYCODE_ESCAPE -> {
                if (composing) {
                    resetEnginePreeditOnly()
                    return true
                }
                return super.onKeyDown(keyCode, event)
            }
            KeyEvent.KEYCODE_PAGE_DOWN -> {
                if (composing) {
                    dispatchEngineAction(KeyActionJson.PAGE_NEXT)
                    return true
                }
            }
            KeyEvent.KEYCODE_PAGE_UP -> {
                if (composing) {
                    dispatchEngineAction(KeyActionJson.PAGE_PREV)
                    return true
                }
            }
        }

        val unicode = event.unicodeChar
        if (unicode > 0) {
            val ch = unicode.toChar()
            val mode = lastSnapshot?.mode ?: "idle"
            val inLiteralSpan = mode == "verbatim_span" || mode == "cap_span"
            if (composing && !inLiteralSpan && !event.isShiftPressed) {
                if (ch == '=') {
                    dispatchEngineAction(KeyActionJson.PAGE_NEXT)
                    return true
                }
                if (ch == '-') {
                    dispatchEngineAction(KeyActionJson.PAGE_PREV)
                    return true
                }
                if (ch in '1'..'9') {
                    dispatchEngineAction(KeyActionJson.selectCandidate(ch - '0'))
                    return true
                }
            }
            if (ch.isLetter() || ch in ";'`/, .?!\"-_:" || composing) {
                handleTextInput(ch.toString())
                return true
            }
        }
        return super.onKeyDown(keyCode, event)
    }

    // -------------------------------------------------------------------------
    // Touch Keyboard, Toolbar, & TextEditPanel Listeners
    // -------------------------------------------------------------------------

    private val keyboardListener = object : KeyboardView.Listener {
        override fun onTextInput(text: String) = handleTextInput(text)
        override fun onBackspace() = handleBackspacePress()
        override fun onClearPreedit() {
            if (lastSnapshot?.hasActivePreedit == true) {
                resetEnginePreeditOnly()
            } else {
                handleBackspacePress()
            }
        }
        override fun onSpace() = handleSpacePress()
        override fun onEnter() = handleEnterPress()
        override fun onMoveCursor(deltaChars: Int) = moveCursorRelative(deltaChars)
        override fun onSwitchInputMethod() {
            getSystemService(InputMethodManager::class.java)?.showInputMethodPicker()
        }
        override fun onOneHandedModeChanged(newMode: String) {
            prefs.oneHandedMode = newMode
            refreshToolbarQuickStates()
        }
    }

    private val textEditListener = object : TextEditPanel.Listener {
        override fun onCursorMove(dpadKeyCode: Int, selecting: Boolean) {
            sendMetaKeyEvent(dpadKeyCode, shiftHeld = selecting)
            syncHostLeftContext()
        }

        override fun onMoveLineBoundary(toEnd: Boolean, selecting: Boolean) {
            val keyCode = if (toEnd) KeyEvent.KEYCODE_MOVE_END else KeyEvent.KEYCODE_MOVE_HOME
            sendMetaKeyEvent(keyCode, shiftHeld = selecting)
            syncHostLeftContext()
        }

        override fun onSelectAll() {
            currentInputConnection?.performContextMenuAction(android.R.id.selectAll)
        }

        override fun onCut() {
            currentInputConnection?.performContextMenuAction(android.R.id.cut)
            syncHostLeftContext()
        }

        override fun onCopy() {
            currentInputConnection?.performContextMenuAction(android.R.id.copy)
        }

        override fun onPaste() {
            currentInputConnection?.performContextMenuAction(android.R.id.paste)
            syncHostLeftContext()
        }

        override fun onBackspace() {
            handleBackspacePress()
        }

        override fun onClosePanel() {
            setTextEditPanelVisible(false)
        }
    }

    private val barListener = object : PreeditCandidateBar.Listener {
        override fun onSelectCandidate(oneBasedIndex: Int) {
            dispatchEngineAction(KeyActionJson.selectCandidate(oneBasedIndex))
        }

        override fun onForgetCandidateHabit(surfaceText: String) {
            val escaped = surfaceText.replace("\\", "\\\\").replace("\"", "\\\"")
            TigerEngineManager.bridgeRequestJson("POST", "/api/habits/forget", """{"query":"$escaped"}""")
            // Refresh live preedit lattice so invalidated store_revision takes immediate effect!
            if (activeSessionId != 0L) {
                val cfg = TigerEngineManager.getSessionConfig(activeSessionId)
                if (cfg != null) {
                    val refreshed = TigerEngineManager.setSessionConfig(activeSessionId, cfg)
                    if (refreshed != null) {
                        applySnapshot(refreshed, fromBackgroundRefinement = false)
                    }
                }
            }
            val short = if (surfaceText.length > 6) surfaceText.take(6) + "…" else surfaceText
            preeditBar?.showStatusNotice("已忘却「$short」")
        }

        override fun onCopyCandidateText(surfaceText: String) {
            val cm = getSystemService(ClipboardManager::class.java)
            cm?.setPrimaryClip(ClipData.newPlainText("tiger-candidate", surfaceText))
            dismissedClipTimestamp = cm?.primaryClipDescription?.timestamp ?: System.currentTimeMillis()
            preeditBar?.showStatusNotice("已复制")
        }

        override fun onPagePrev() {
            dispatchEngineAction(KeyActionJson.PAGE_PREV)
        }

        override fun onPageNext() {
            dispatchEngineAction(KeyActionJson.PAGE_NEXT)
        }

        override fun onBackspace() {
            handleBackspacePress()
        }

        override fun onClearPreedit() {
            resetEnginePreeditOnly()
        }

        override fun onTriggerReverseLookup() {
            setTextEditPanelVisible(false)
            keyboardView?.setKeyboardLayer(KeyboardLayer.QWERTY)
            handleTextInput("`")
        }

        override fun onToggleTwoCode() {
            toggleEngineBooleanConfig { cfg -> cfg.copy(enable1JianStem2 = !cfg.enable1JianStem2) }
        }

        override fun onToggleTraditional() {
            toggleEngineBooleanConfig { cfg -> cfg.copy(traditionalOutput = !cfg.traditionalOutput) }
        }

        override fun onToggleTextEditPanel() {
            setTextEditPanelVisible(!isTextEditPanelOpen)
        }

        override fun onCycleOneHandedMode() {
            val next = when (prefs.oneHandedMode) {
                "off" -> "right"
                "right" -> "left"
                else -> "off"
            }
            prefs.oneHandedMode = next
            keyboardView?.oneHandedMode = next
            refreshToolbarQuickStates()
        }

        override fun onPasteClipboard(text: String) {
            dismissedClipTimestamp = cachedClipTimestamp
            commitDirectToHost(text)
            syncHostLeftContext()
            refreshToolbarQuickStates()
        }

        override fun onDismissClipboard() {
            dismissedClipTimestamp = cachedClipTimestamp
            refreshToolbarQuickStates()
        }

        override fun onSwitchNextIme() {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                if (!switchToNextInputMethod(false)) {
                    getSystemService(InputMethodManager::class.java)?.showInputMethodPicker()
                }
            } else {
                getSystemService(InputMethodManager::class.java)?.showInputMethodPicker()
            }
        }

        override fun onOpenSettings() {
            val intent = Intent(this@TigerImeService, MainActivity::class.java).apply {
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            startActivity(intent)
        }

        override fun onHideKeyboard() {
            requestHideSelf(0)
        }

        override fun onExpandedChanged(expanded: Boolean) {
            syncBodyVisibility()
        }
    }

    private fun setTextEditPanelVisible(visible: Boolean) {
        if (isTextEditPanelOpen == visible) return
        isTextEditPanelOpen = visible
        if (!visible) {
            textEditPanel?.resetSelectionAnchor()
        }
        syncBodyVisibility()
        refreshToolbarQuickStates()
    }

    private fun syncBodyVisibility() {
        val gridExpanded = preeditBar?.isExpanded == true
        textEditPanel?.visibility = if (!gridExpanded && isTextEditPanelOpen) View.VISIBLE else View.GONE
        keyboardView?.visibility = if (gridExpanded || isTextEditPanelOpen) View.INVISIBLE else View.VISIBLE
    }

    // -------------------------------------------------------------------------
    // Core Dispatch & InputConnection Mechanics
    // -------------------------------------------------------------------------

    private fun handleTextInput(text: String) {
        if (text.isEmpty()) return
        if (isTextEditPanelOpen) setTextEditPanelVisible(false)

        if (isPasswordOrRawField ||
            keyboardView?.layer == KeyboardLayer.NUMPAD ||
            !TigerEngineManager.isReady() ||
            activeSessionId == 0L
        ) {
            commitDirectToHost(text)
            return
        }

        val composing = lastSnapshot?.hasActivePreedit == true

        if (text.length > 1) {
            if (composing) {
                dispatchEngineAction(KeyActionJson.SPACE)
            }
            commitDirectToHost(text)
            return
        }

        val ch = text[0]
        if (ch.code > 127) {
            if (composing) {
                dispatchEngineAction(KeyActionJson.SPACE)
            }
            commitDirectToHost(text)
            return
        }

        if (ch.isDigit() && !composing) {
            commitDirectToHost(text)
            syncHostLeftContext()
            return
        }

        val mode = lastSnapshot?.mode ?: "idle"
        if (ch.isDigit() && composing && mode != "verbatim_span" && mode != "cap_span") {
            dispatchEngineAction(KeyActionJson.SPACE)
            commitDirectToHost(text)
            syncHostLeftContext()
            return
        }

        val snap = TigerEngineManager.processKeyFast(
            activeSessionId,
            KeyActionJson.charOf(ch),
            secureInput = false,
        )
        if (snap == null) {
            commitDirectToHost(text)
            return
        }

        applySnapshot(snap, fromBackgroundRefinement = false)

        if (snap.committed == null && !snap.hasActivePreedit) {
            commitDirectToHost(text)
            syncHostLeftContext()
        }
    }

    private fun handleSpacePress() {
        if (!isPasswordOrRawField &&
            activeSessionId != 0L &&
            lastSnapshot?.hasActivePreedit == true
        ) {
            dispatchEngineAction(KeyActionJson.SPACE)
        } else {
            commitDirectToHost(" ")
        }
    }

    private fun handleEnterPress() {
        if (!isPasswordOrRawField &&
            activeSessionId != 0L &&
            lastSnapshot?.hasActivePreedit == true
        ) {
            // Scheme-A: Enter while composing commits raw ASCII without switching modes!
            dispatchEngineAction(KeyActionJson.ENTER)
            return
        }
        performHostEnterOrAction()
    }

    private fun handleBackspacePress() {
        if (!isPasswordOrRawField &&
            activeSessionId != 0L &&
            lastSnapshot?.hasActivePreedit == true
        ) {
            dispatchEngineAction(KeyActionJson.BACKSPACE)
            return
        }

        if (!isPasswordOrRawField && !isIncognitoNoLearn && hasRecentEngineCommit && activeSessionId != 0L) {
            TigerEngineManager.processKeyFast(activeSessionId, KeyActionJson.BACKSPACE, false)
            hasRecentEngineCommit = false
        }
        deleteOneUnitFromHost()
        syncHostLeftContext()
    }

    private fun dispatchEngineAction(actionJson: String) {
        if (activeSessionId == 0L) return
        val snap = TigerEngineManager.processKeyFast(activeSessionId, actionJson, secureInput = false) ?: return
        applySnapshot(snap, fromBackgroundRefinement = false)
    }

    private fun applySnapshot(snapshot: SessionSnapshot, fromBackgroundRefinement: Boolean) {
        lastSnapshot = snapshot
        keyboardView?.isComposing = snapshot.hasActivePreedit
        if (snapshot.hasActivePreedit && isTextEditPanelOpen) {
            setTextEditPanelVisible(false)
        }
        preeditBar?.renderSnapshot(snapshot)
        updateSpacebarHint()

        val ic = currentInputConnection ?: return
        withSuppressedSelectionSync(ic) {
            if (!snapshot.committed.isNullOrEmpty()) {
                if (prefs.inlineComposingText) {
                    ic.commitText(snapshot.committed, 1)
                } else {
                    ic.finishComposingText()
                    ic.commitText(snapshot.committed, 1)
                }
                hasRecentEngineCommit = true
            } else if (prefs.inlineComposingText) {
                if (snapshot.hasActivePreedit) {
                    val inlineText = snapshot.preeditSegments
                        .mapNotNull { it.display.takeIf(String::isNotEmpty) }
                        .joinToString(" ")
                        .ifEmpty { snapshot.rawDisplay }
                    ic.setComposingText(inlineText, 1)
                } else if (!fromBackgroundRefinement) {
                    ic.finishComposingText()
                }
            }
        }
    }

    private fun resetEnginePreeditOnly() {
        if (activeSessionId != 0L) {
            val snap = TigerEngineManager.processKeyFast(activeSessionId, KeyActionJson.ESCAPE, false)
            lastSnapshot = snap
            keyboardView?.isComposing = snap?.hasActivePreedit == true
            preeditBar?.renderSnapshot(snap)
        } else {
            lastSnapshot = null
            keyboardView?.isComposing = false
            preeditBar?.renderSnapshot(null)
        }
        if (prefs.inlineComposingText) {
            currentInputConnection?.let { ic ->
                withSuppressedSelectionSync(ic) {
                    ic.finishComposingText()
                }
            }
        }
        updateSpacebarHint()
    }

    private fun clearPendingPreeditOnExit() {
        if (lastSnapshot?.hasActivePreedit == true) {
            resetEnginePreeditOnly()
        }
        preeditBar?.setExpandedState(false)
    }

    private fun commitDirectToHost(text: String) {
        val ic = currentInputConnection ?: return
        hasRecentEngineCommit = false
        if (isRawNullType && text.length == 1) {
            sendKeyChar(text[0])
            return
        }
        withSuppressedSelectionSync(ic) {
            ic.commitText(text, 1)
        }
    }

    private fun deleteOneUnitFromHost() {
        val ic = currentInputConnection ?: return
        if (isRawNullType) {
            sendDownUpKeyEvents(KeyEvent.KEYCODE_DEL)
            return
        }
        withSuppressedSelectionSync(ic) {
            val selected = ic.getSelectedText(0)
            if (!selected.isNullOrEmpty()) {
                ic.commitText("", 1)
                return@withSuppressedSelectionSync
            }
            val before = ic.getTextBeforeCursor(2, 0)
            if (before.isNullOrEmpty()) {
                sendDownUpKeyEvents(KeyEvent.KEYCODE_DEL)
                return@withSuppressedSelectionSync
            }
            val deleteCount = if (before.length == 2 &&
                Character.isHighSurrogate(before[0]) &&
                Character.isLowSurrogate(before[1])
            ) {
                2
            } else {
                1
            }
            ic.deleteSurroundingText(deleteCount, 0)
        }
    }

    private fun moveCursorRelative(deltaChars: Int) {
        if (deltaChars == 0) return
        if (lastSnapshot?.hasActivePreedit == true) return
        val ic = currentInputConnection ?: return
        if (isRawNullType) {
            val keyCode = if (deltaChars < 0) KeyEvent.KEYCODE_DPAD_LEFT else KeyEvent.KEYCODE_DPAD_RIGHT
            repeat(kotlin.math.abs(deltaChars)) { sendDownUpKeyEvents(keyCode) }
            return
        }
        if (currentSelStart >= 0 && currentSelEnd == currentSelStart) {
            val target = (currentSelStart + deltaChars).coerceAtLeast(0)
            withSuppressedSelectionSync(ic) {
                ic.setSelection(target, target)
            }
            currentSelStart = target
            currentSelEnd = target
            syncHostLeftContext()
        } else {
            val keyCode = if (deltaChars < 0) KeyEvent.KEYCODE_DPAD_LEFT else KeyEvent.KEYCODE_DPAD_RIGHT
            sendDownUpKeyEvents(keyCode)
        }
    }

    private fun sendMetaKeyEvent(keyCode: Int, shiftHeld: Boolean) {
        val ic = currentInputConnection ?: return
        if (!shiftHeld) {
            sendDownUpKeyEvents(keyCode)
            return
        }
        val now = SystemClock.uptimeMillis()
        val meta = KeyEvent.META_SHIFT_ON or KeyEvent.META_SHIFT_LEFT_ON
        ic.sendKeyEvent(KeyEvent(now, now, KeyEvent.ACTION_DOWN, keyCode, 0, meta))
        ic.sendKeyEvent(KeyEvent(now, now + 4L, KeyEvent.ACTION_UP, keyCode, 0, meta))
    }

    private fun performHostEnterOrAction() {
        val ic = currentInputConnection ?: return
        val info = currentInputEditorInfo
        val noEnterAction = ((info?.imeOptions ?: 0) and EditorInfo.IME_FLAG_NO_ENTER_ACTION) != 0
        if (!noEnterAction && currentImeAction in listOf(
                EditorInfo.IME_ACTION_SEARCH,
                EditorInfo.IME_ACTION_SEND,
                EditorInfo.IME_ACTION_GO,
                EditorInfo.IME_ACTION_NEXT,
                EditorInfo.IME_ACTION_DONE,
            )
        ) {
            if (ic.performEditorAction(currentImeAction)) {
                return
            }
        }
        sendDownUpKeyEvents(KeyEvent.KEYCODE_ENTER)
    }

    private inline fun withSuppressedSelectionSync(ic: InputConnection, block: () -> Unit) {
        suppressSelectionSyncDepth++
        ic.beginBatchEdit()
        try {
            block()
        } finally {
            ic.endBatchEdit()
            suppressSelectionSyncDepth--
        }
    }

    // -------------------------------------------------------------------------
    // Session, Context, Clipboard, & EditorInfo Helpers
    // -------------------------------------------------------------------------

    private fun inspectEditorInfo(info: EditorInfo?) {
        if (info == null) {
            isPasswordOrRawField = false
            isRawNullType = false
            isIncognitoNoLearn = false
            currentImeAction = EditorInfo.IME_ACTION_UNSPECIFIED
            keyboardView?.enterIconKind = EnterIconKind.RETURN
            keyboardView?.enterLabel = ""
            return
        }

        val inputType = info.inputType
        val cls = inputType and InputType.TYPE_MASK_CLASS
        val variation = inputType and InputType.TYPE_MASK_VARIATION

        isRawNullType = inputType == InputType.TYPE_NULL
        val isPassword = when (cls) {
            InputType.TYPE_CLASS_TEXT -> variation in listOf(
                InputType.TYPE_TEXT_VARIATION_PASSWORD,
                InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD,
                InputType.TYPE_TEXT_VARIATION_WEB_PASSWORD,
            )
            InputType.TYPE_CLASS_NUMBER -> variation == InputType.TYPE_NUMBER_VARIATION_PASSWORD
            else -> false
        }
        isPasswordOrRawField = isPassword || isRawNullType
        isIncognitoNoLearn = (info.imeOptions and EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING) != 0

        val noEnterAction = (info.imeOptions and EditorInfo.IME_FLAG_NO_ENTER_ACTION) != 0
        currentImeAction = if (noEnterAction) {
            EditorInfo.IME_ACTION_NONE
        } else {
            info.imeOptions and EditorInfo.IME_MASK_ACTION
        }

        keyboardView?.enterIconKind = when (currentImeAction) {
            EditorInfo.IME_ACTION_SEARCH -> EnterIconKind.SEARCH
            EditorInfo.IME_ACTION_SEND -> EnterIconKind.SEND
            EditorInfo.IME_ACTION_GO -> EnterIconKind.GO
            EditorInfo.IME_ACTION_NEXT -> EnterIconKind.NEXT
            EditorInfo.IME_ACTION_DONE -> EnterIconKind.DONE
            else -> EnterIconKind.RETURN
        }
        val customActionLabel = info.actionLabel?.toString()?.trim()?.takeIf { it.length in 1..4 }
        keyboardView?.enterLabel = customActionLabel ?: ""
    }

    private fun ensureSessionForEditor(info: EditorInfo?) {
        if (!TigerEngineManager.isReady()) return
        val pkg = info?.packageName?.takeIf { it.isNotBlank() } ?: "default"
        activePackage = pkg

        var sid = packageSessions[pkg] ?: 0L
        if (sid == 0L || TigerEngineManager.getSessionConfig(sid) == null) {
            sid = TigerEngineManager.createSession()
            if (sid != 0L) {
                packageSessions[pkg] = sid
                if (packageSessions.size > 16) {
                    val eldest = packageSessions.entries.first()
                    if (eldest.key != pkg) {
                        TigerEngineManager.destroySession(eldest.value)
                        packageSessions.remove(eldest.key)
                    }
                }
            }
        }
        activeSessionId = sid

        if (sid != 0L) {
            val baseCfg = runCatching {
                TigerJson.decodeFromString(
                    DecodeConfig.serializer(),
                    TigerEngineManager.bridgeRequestJson("GET", "/api/config"),
                )
            }.getOrNull() ?: TigerEngineManager.getSessionConfig(sid)

            if (baseCfg != null) {
                val targetCfg = baseCfg.copy(
                    enableUserLearning = baseCfg.enableUserLearning && !isIncognitoNoLearn,
                )
                lastSnapshot = TigerEngineManager.setSessionConfig(sid, targetCfg)
                keyboardView?.isComposing = lastSnapshot?.hasActivePreedit == true
                preeditBar?.renderSnapshot(lastSnapshot)
            }
        }
        updateSpacebarHint()
    }

    private fun syncHostLeftContext() {
        if (isPasswordOrRawField || activeSessionId == 0L) return
        val left = currentInputConnection?.getTextBeforeCursor(64, 0)?.toString() ?: ""
        TigerEngineManager.syncContext(activeSessionId, left)
    }

    private fun toggleEngineBooleanConfig(transform: (DecodeConfig) -> DecodeConfig) {
        if (!TigerEngineManager.isReady()) return
        val raw = TigerEngineManager.bridgeRequestJson("GET", "/api/config")
        val current = runCatching {
            TigerJson.decodeFromString(DecodeConfig.serializer(), raw)
        }.getOrNull() ?: return
        val updated = transform(current)
        val body = TigerJson.encodeToString(DecodeConfig.serializer(), updated)
        TigerEngineManager.bridgeRequestJson("POST", "/api/config", body)

        if (activeSessionId != 0L && isIncognitoNoLearn) {
            TigerEngineManager.setSessionConfig(
                activeSessionId,
                updated.copy(enableUserLearning = false),
            )
        }
        refreshToolbarQuickStates()
        updateSpacebarHint()
    }

    private fun refreshToolbarQuickStates() {
        val cfg = if (activeSessionId != 0L) {
            TigerEngineManager.getSessionConfig(activeSessionId)
        } else {
            null
        }
        val clipText = if (!isPasswordOrRawField) readFreshClipboardSuggestion() else null
        preeditBar?.updateQuickStates(
            twoCode = cfg?.enable1JianStem2 ?: true,
            traditional = cfg?.traditionalOutput ?: false,
            clipboardText = clipText,
            textEditPanelOpen = isTextEditPanelOpen,
            oneHandMode = prefs.oneHandedMode,
            passwordOrRaw = isPasswordOrRawField,
            incognito = isIncognitoNoLearn,
        )
    }

    /**
     * Checks `ClipDescription.timestamp` BEFORE touching `primaryClip` so re-focusing inputs never
     * triggers Android 12+ clipboard access notifications unless the user just copied fresh text
     * within the last 3 minutes!
     */
    private fun readFreshClipboardSuggestion(): String? {
        return runCatching {
            val cm = getSystemService(ClipboardManager::class.java) ?: return null
            if (!cm.hasPrimaryClip()) return null
            val desc = cm.primaryClipDescription ?: return null
            val isText = desc.hasMimeType(ClipDescription.MIMETYPE_TEXT_PLAIN) ||
                desc.hasMimeType(ClipDescription.MIMETYPE_TEXT_HTML)
            if (!isText) return null

            // Suppress sensitive clips flagged as passwords/OTPs on Android 13+
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                val isSensitive = desc.extras?.getBoolean(ClipDescription.EXTRA_IS_SENSITIVE, false) == true
                if (isSensitive) return null
            }

            val ts = desc.timestamp
            if (ts <= 0L) return null
            if (ts == dismissedClipTimestamp) return null

            val ageMs = System.currentTimeMillis() - ts
            if (ageMs < -5_000L || ageMs > 180_000L) return null

            if (ts == cachedClipTimestamp) {
                return cachedClipText
            }

            val text = cm.primaryClip?.getItemAt(0)?.text?.toString()?.trim()
            cachedClipTimestamp = ts
            cachedClipText = if (!text.isNullOrEmpty() && text.length <= 120) text else null
            cachedClipText
        }.getOrNull()
    }

    private fun updateSpacebarHint() {
        val kb = keyboardView ?: return
        if (isPasswordOrRawField) {
            kb.modeHintLabel = ""
            return
        }
        val state = TigerEngineManager.state.value
        if (state !is EngineRuntimeState.Ready) {
            kb.modeHintLabel = if (state is EngineRuntimeState.Failed) "英文" else "加载中…"
            return
        }
        kb.modeHintLabel = when (lastSnapshot?.mode) {
            "verbatim_span", "cap_span" -> "EN"
            "reverse_lookup" -> "拼音反查"
            else -> "虎码"
        }
    }
}
