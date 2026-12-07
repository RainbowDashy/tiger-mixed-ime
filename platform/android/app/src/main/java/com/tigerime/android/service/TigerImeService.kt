package com.tigerime.android.service

import android.content.BroadcastReceiver
import android.content.ClipData
import android.content.ClipDescription
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.res.Configuration
import android.inputmethodservice.InputMethodService
import android.os.Build
import android.os.SystemClock
import android.text.InputType
import android.util.Log
import android.view.KeyEvent
import android.view.View
import android.view.ViewGroup
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputConnection
import android.view.inputmethod.InputMethodManager
import android.widget.FrameLayout
import android.widget.LinearLayout
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import com.tigerime.android.bridge.DecodeConfig
import com.tigerime.android.bridge.EngineRuntimeState
import com.tigerime.android.bridge.KeyActionJson
import com.tigerime.android.bridge.SessionSnapshot
import com.tigerime.android.bridge.TigerEngineManager
import com.tigerime.android.bridge.TigerJson
import com.tigerime.android.bridge.TigerPreferences
import com.tigerime.android.ui.bar.PreeditCandidateBar
import com.tigerime.android.ui.configureSystemBars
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
import kotlin.math.abs

class TigerImeService : InputMethodService() {

    private companion object {
        const val TAG = "TigerIME"
        val ACTIONABLE_IME_ACTIONS = intArrayOf(
            EditorInfo.IME_ACTION_SEARCH, EditorInfo.IME_ACTION_SEND, EditorInfo.IME_ACTION_GO,
            EditorInfo.IME_ACTION_NEXT, EditorInfo.IME_ACTION_DONE,
        )
    }

    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private lateinit var prefs: TigerPreferences
    private lateinit var palette: KeyboardPalette

    private var rootContainer: LinearLayout? = null
    private var preeditBar: PreeditCandidateBar? = null
    private var keyboardView: KeyboardView? = null
    private var textEditPanel: TextEditPanel? = null
    private var isTextEditPanelOpen = false

    private val packageSessions = LinkedHashMap<String, Long>(16, 0.75f, true)
    private var activeSessionId = 0L
    private var observedEngineGeneration = 0L
    private var lastSnapshot: SessionSnapshot? = null

    private var isPasswordOrRawField = false
    private var isRawNullType = false
    private var isIncognitoNoLearn = false
    private var currentImeAction = EditorInfo.IME_ACTION_UNSPECIFIED
    private var hasRecentEngineCommit = false

    // Check ClipDescription.timestamp before reading primaryClip to avoid Android 12+ clipboard toast spam.
    private var cachedClipTimestamp = -1L
    private var cachedClipText: String? = null
    private var dismissedClipTimestamp = -1L

    private var suppressSelectionSyncDepth = 0
    private var currentSelStart = -1
    private var currentSelEnd = -1

    private val refinedObserver: (Long, Long) -> Unit = { sessionId, revision ->
        if (sessionId == activeSessionId && sessionId != 0L && revision >= (lastSnapshot?.revision ?: 0L)) {
            TigerEngineManager.pollRefined(sessionId, revision)?.let { applySnapshot(it, true) }
        }
    }

    private val reloadObserver: (Long) -> Unit = { generation ->
        if (generation != observedEngineGeneration) {
            observedEngineGeneration = generation
            packageSessions.clear()
            activeSessionId = 0L
            lastSnapshot = null
            if (currentInputEditorInfo != null) {
                ensureSessionForEditor(currentInputEditorInfo)
                syncHostLeftContext()
                refreshToolbarQuickStates()
            }
        }
    }

    private val userUnlockReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context, intent: Intent?) {
            if (intent?.action == Intent.ACTION_USER_UNLOCKED) {
                packageSessions.clear(); activeSessionId = 0L
                TigerEngineManager.ensureLoadedAsync(applicationContext)
            }
        }
    }

    override fun onCreate() {
        super.onCreate()
        prefs = TigerPreferences(this)
        palette = KeyboardTheme.resolve(this, prefs.themeMode)
        TigerEngineManager.addRefinedObserver(refinedObserver)
        TigerEngineManager.addReloadObserver(reloadObserver)
        TigerEngineManager.ensureLoadedAsync(this)

        val filter = IntentFilter(Intent.ACTION_USER_UNLOCKED)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) registerReceiver(userUnlockReceiver, filter, Context.RECEIVER_NOT_EXPORTED)
        else @Suppress("UnspecifiedRegisterReceiverFlag") registerReceiver(userUnlockReceiver, filter)

        serviceScope.launch {
            TigerEngineManager.state.collectLatest { state ->
                when (state) {
                    is EngineRuntimeState.Ready -> {
                        if (state.generation != observedEngineGeneration) {
                            observedEngineGeneration = state.generation
                            packageSessions.clear()
                            activeSessionId = 0L
                            lastSnapshot = null
                        }
                        if (currentInputEditorInfo != null) {
                            ensureSessionForEditor(currentInputEditorInfo)
                            refreshToolbarQuickStates()
                        }
                        updateSpacebarHint()
                    }
                    EngineRuntimeState.Loading, EngineRuntimeState.Uninitialized -> keyboardView?.modeHintLabel = "加载中…"
                    is EngineRuntimeState.Failed -> {
                        Log.w(TAG, "Engine runtime failed: ${state.message}")
                        keyboardView?.modeHintLabel = "英文"
                    }
                }
            }
        }
    }

    override fun onDestroy() {
        TigerEngineManager.removeRefinedObserver(refinedObserver)
        TigerEngineManager.removeReloadObserver(reloadObserver)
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

    override fun onEvaluateFullscreenMode(): Boolean = false

    override fun onCreateInputView(): View {
        palette = KeyboardTheme.resolve(this, prefs.themeMode)
        val bar = PreeditCandidateBar(this, palette).apply { listener = barListener }
        val kb = KeyboardView(this, palette).apply { listener = keyboardListener }
        val editPad = TextEditPanel(this, palette).apply { listener = textEditListener }
        val bodyFrame = FrameLayout(this).apply {
            clipChildren = false; clipToPadding = false
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
            addView(kb); addView(editPad); addView(bar.expandedPanel)
        }
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL; clipChildren = false; clipToPadding = false
            setBackgroundColor(palette.keyboardBg)
            layoutParams = ViewGroup.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
            addView(bar); addView(bodyFrame)
        }

        ViewCompat.setOnApplyWindowInsetsListener(root) { view, insets ->
            val sys = insets.getInsets(WindowInsetsCompat.Type.navigationBars() or WindowInsetsCompat.Type.displayCutout())
            view.setPadding(sys.left, 0, sys.right, sys.bottom)
            insets
        }

        rootContainer = root; preeditBar = bar; keyboardView = kb; textEditPanel = editPad; isTextEditPanelOpen = false
        applyUserPreferencesToViews()
        syncImeNavigationBarAppearance()
        updateSpacebarHint()
        refreshToolbarQuickStates()
        return root
    }

    private fun applyUserPreferencesToViews() {
        preeditBar?.apply { hapticStrength = prefs.hapticStrength; bottomOffsetDp = prefs.bottomOffsetDp; updatePalette(palette) }
        keyboardView?.apply {
            updatePalette(palette); hapticStrength = prefs.hapticStrength; soundEnabled = prefs.soundOnKeypress
            popupEnabled = prefs.keyPopupEnabled; showNumberRow = prefs.showNumberRow
            keyboardHeightDp = prefs.keyboardHeightDp; bottomOffsetDp = prefs.bottomOffsetDp
            longPressDelayMs = prefs.longPressDelayMs.toLong(); oneHandedMode = prefs.oneHandedMode
        }
        textEditPanel?.apply { hapticStrength = prefs.hapticStrength; bottomOffsetDp = prefs.bottomOffsetDp; updatePalette(palette) }
    }

    private fun syncImeNavigationBarAppearance() {
        val imeWin = window?.window ?: return
        imeWin.configureSystemBars(palette.isDark, includeStatusBar = false, anchor = rootContainer ?: imeWin.decorView)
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
        palette = KeyboardTheme.resolve(this, prefs.themeMode)
        rootContainer?.setBackgroundColor(palette.keyboardBg)
        syncImeNavigationBarAppearance()
        setTextEditPanelVisible(false)
        applyUserPreferencesToViews()
        inspectEditorInfo(info)
        val desiredLayer = when (info?.inputType?.and(InputType.TYPE_MASK_CLASS)) {
            InputType.TYPE_CLASS_NUMBER, InputType.TYPE_CLASS_PHONE, InputType.TYPE_CLASS_DATETIME -> KeyboardLayer.NUMPAD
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
        oldSelStart: Int, oldSelEnd: Int, newSelStart: Int, newSelEnd: Int, candidatesStart: Int, candidatesEnd: Int,
    ) {
        super.onUpdateSelection(oldSelStart, oldSelEnd, newSelStart, newSelEnd, candidatesStart, candidatesEnd)
        currentSelStart = newSelStart; currentSelEnd = newSelEnd
        if (suppressSelectionSyncDepth > 0) return
        if (lastSnapshot?.hasActivePreedit == true && (!prefs.inlineComposingText || candidatesStart == -1)) {
            resetEnginePreeditOnly()
        }
        hasRecentEngineCommit = false
        syncHostLeftContext()
    }

    override fun onKeyDown(keyCode: Int, event: KeyEvent): Boolean {
        if (!isInputViewShown || isPasswordOrRawField || event.isCtrlPressed || event.isAltPressed || event.isMetaPressed) {
            return super.onKeyDown(keyCode, event)
        }
        val composing = lastSnapshot?.hasActivePreedit == true
        when (keyCode) {
            KeyEvent.KEYCODE_SPACE -> if (composing) { handleSpacePress(); return true } else return super.onKeyDown(keyCode, event)
            KeyEvent.KEYCODE_ENTER, KeyEvent.KEYCODE_NUMPAD_ENTER -> if (composing) { handleEnterPress(); return true } else return super.onKeyDown(keyCode, event)
            KeyEvent.KEYCODE_DEL -> {
                if (!composing) {
                    if (hasRecentEngineCommit && activeSessionId != 0L && !isIncognitoNoLearn) {
                        TigerEngineManager.processKeyFast(activeSessionId, KeyActionJson.BACKSPACE, false)
                        hasRecentEngineCommit = false
                    }
                    return super.onKeyDown(keyCode, event)
                }
                handleBackspacePress(); return true
            }
            KeyEvent.KEYCODE_ESCAPE -> if (composing) { resetEnginePreeditOnly(); return true } else return super.onKeyDown(keyCode, event)
            KeyEvent.KEYCODE_PAGE_DOWN -> if (composing) { dispatchEngineAction(KeyActionJson.PAGE_NEXT); return true }
            KeyEvent.KEYCODE_PAGE_UP -> if (composing) { dispatchEngineAction(KeyActionJson.PAGE_PREV); return true }
        }

        val unicode = event.unicodeChar
        if (unicode in 0x21..0x7E && activeSessionId != 0L && TigerEngineManager.isReady()) {
            val ch = unicode.toChar()
            val mode = lastSnapshot?.mode ?: "idle"
            val inLiteralSpan = mode == "verbatim_span" || mode == "cap_span"
            if (composing && !inLiteralSpan && !event.isShiftPressed) {
                when (ch) {
                    '=' -> { dispatchEngineAction(KeyActionJson.PAGE_NEXT); return true }
                    '-' -> { dispatchEngineAction(KeyActionJson.PAGE_PREV); return true }
                }
            }
            if (composing || isIdleTriggerChar(ch)) {
                val snap = TigerEngineManager.processKeyFast(activeSessionId, KeyActionJson.charOf(ch), false)
                if (snap != null) {
                    applySnapshot(snap, false)
                    if (composing || snap.committed != null || snap.hasActivePreedit) {
                        return true
                    }
                }
            }
        }
        return super.onKeyDown(keyCode, event)
    }

    private fun isIdleTriggerChar(ch: Char): Boolean =
        (ch in 'a'..'z') || (ch in 'A'..'Z') || ch in ";'`/,.?!:\"()[]<>"

    private val keyboardListener = object : KeyboardView.Listener {
        override fun onTextInput(text: String) = handleTextInput(text)
        override fun onBackspace() = handleBackspacePress()
        override fun onClearPreedit() { if (lastSnapshot?.hasActivePreedit == true) resetEnginePreeditOnly() else handleBackspacePress() }
        override fun onSpace() = handleSpacePress()
        override fun onEnter() = handleEnterPress()
        override fun onMoveCursor(deltaChars: Int) = moveCursorRelative(deltaChars)
        override fun onSwitchInputMethod() { getSystemService(InputMethodManager::class.java)?.showInputMethodPicker() }
        override fun onOneHandedModeChanged(newMode: String) { prefs.oneHandedMode = newMode; refreshToolbarQuickStates() }
    }

    private val textEditListener = object : TextEditPanel.Listener {
        override fun onCursorMove(dpadKeyCode: Int, selecting: Boolean) { sendMetaKeyEvent(dpadKeyCode, selecting); syncHostLeftContext() }
        override fun onMoveLineBoundary(toEnd: Boolean, selecting: Boolean) {
            sendMetaKeyEvent(if (toEnd) KeyEvent.KEYCODE_MOVE_END else KeyEvent.KEYCODE_MOVE_HOME, selecting)
            syncHostLeftContext()
        }
        override fun onSelectAll() { currentInputConnection?.performContextMenuAction(android.R.id.selectAll) }
        override fun onCut() { currentInputConnection?.performContextMenuAction(android.R.id.cut); syncHostLeftContext() }
        override fun onCopy() { currentInputConnection?.performContextMenuAction(android.R.id.copy) }
        override fun onPaste() { currentInputConnection?.performContextMenuAction(android.R.id.paste); syncHostLeftContext() }
        override fun onBackspace() = handleBackspacePress()
        override fun onClosePanel() = setTextEditPanelVisible(false)
    }

    private val barListener = object : PreeditCandidateBar.Listener {
        override fun onSelectCandidate(oneBasedIndex: Int) = dispatchEngineAction(KeyActionJson.selectCandidate(oneBasedIndex))
        override fun onForgetCandidateHabit(surfaceText: String) {
            val escaped = surfaceText.replace("\\", "\\\\").replace("\"", "\\\"")
            val resp = TigerEngineManager.bridgeRequestJson("POST", "/api/habits/forget", """{"query":"$escaped"}""")
            if (TigerEngineManager.isErrorJson(resp)) { Log.w(TAG, "Forget habit failed: $resp"); return }
            if (activeSessionId != 0L) {
                TigerEngineManager.getSessionConfig(activeSessionId)?.let { cfg ->
                    TigerEngineManager.setSessionConfig(activeSessionId, cfg)?.let { applySnapshot(it, false) }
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
        override fun onPagePrev() = dispatchEngineAction(KeyActionJson.PAGE_PREV)
        override fun onPageNext() = dispatchEngineAction(KeyActionJson.PAGE_NEXT)
        override fun onBackspace() = handleBackspacePress()
        override fun onClearPreedit() = resetEnginePreeditOnly()
        override fun onTriggerReverseLookup() {
            setTextEditPanelVisible(false); keyboardView?.setKeyboardLayer(KeyboardLayer.QWERTY); handleTextInput("`")
        }
        override fun onToggleTwoCode() = toggleEngineBooleanConfig { it.copy(enable1JianStem2 = !it.enable1JianStem2) }
        override fun onToggleTraditional() = toggleEngineBooleanConfig { it.copy(traditionalOutput = !it.traditionalOutput) }
        override fun onToggleTextEditPanel() = setTextEditPanelVisible(!isTextEditPanelOpen)
        override fun onCycleOneHandedMode() {
            val next = when (prefs.oneHandedMode) { "off" -> "right"; "right" -> "left"; else -> "off" }
            prefs.oneHandedMode = next; keyboardView?.oneHandedMode = next; refreshToolbarQuickStates()
        }
        override fun onPasteClipboard(text: String) {
            dismissedClipTimestamp = cachedClipTimestamp; commitDirectToHost(text); syncHostLeftContext(); refreshToolbarQuickStates()
        }
        override fun onDismissClipboard() { dismissedClipTimestamp = cachedClipTimestamp; refreshToolbarQuickStates() }
        override fun onSwitchNextIme() {
            if (Build.VERSION.SDK_INT < Build.VERSION_CODES.P || !switchToNextInputMethod(false)) {
                getSystemService(InputMethodManager::class.java)?.showInputMethodPicker()
            }
        }
        override fun onOpenSettings() {
            startActivity(Intent(this@TigerImeService, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
        }
        override fun onHideKeyboard() = requestHideSelf(0)
        override fun onExpandedChanged(expanded: Boolean) = syncBodyVisibility()
    }

    private fun setTextEditPanelVisible(visible: Boolean) {
        if (isTextEditPanelOpen == visible) return
        isTextEditPanelOpen = visible
        if (!visible) textEditPanel?.resetSelectionAnchor()
        syncBodyVisibility()
        refreshToolbarQuickStates()
    }

    private fun syncBodyVisibility() {
        val gridExpanded = preeditBar?.isExpanded == true
        textEditPanel?.visibility = if (!gridExpanded && isTextEditPanelOpen) View.VISIBLE else View.GONE
        keyboardView?.visibility = if (gridExpanded || isTextEditPanelOpen) View.INVISIBLE else View.VISIBLE
    }

    private fun handleTextInput(text: String) {
        if (text.isEmpty()) return
        if (isTextEditPanelOpen) setTextEditPanelVisible(false)
        if (isPasswordOrRawField || keyboardView?.layer == KeyboardLayer.NUMPAD || !TigerEngineManager.isReady() || activeSessionId == 0L) {
            commitDirectToHost(text); return
        }

        val composing = lastSnapshot?.hasActivePreedit == true
        if (text.length > 1 || text[0].code > 127) {
            if (composing) dispatchEngineAction(KeyActionJson.SPACE)
            commitDirectToHost(text); return
        }

        val ch = text[0]
        val mode = lastSnapshot?.mode ?: "idle"
        if (ch.isDigit() && (!composing || (mode != "verbatim_span" && mode != "cap_span" && mode != "quick_symbol"))) {
            if (composing) dispatchEngineAction(KeyActionJson.SPACE)
            commitDirectToHost(text); syncHostLeftContext(); return
        }

        val snap = TigerEngineManager.processKeyFast(activeSessionId, KeyActionJson.charOf(ch), false)
        if (snap == null) {
            Log.w(TAG, "processKeyFast returned null for session $activeSessionId")
            commitDirectToHost(text); return
        }
        applySnapshot(snap, false)
        if (snap.committed == null && !snap.hasActivePreedit) {
            commitDirectToHost(text); syncHostLeftContext()
        }
    }

    private fun handleSpacePress() {
        if (!isPasswordOrRawField && activeSessionId != 0L && lastSnapshot?.hasActivePreedit == true) dispatchEngineAction(KeyActionJson.SPACE)
        else commitDirectToHost(" ")
    }

    private fun handleEnterPress() {
        if (!isPasswordOrRawField && activeSessionId != 0L && lastSnapshot?.hasActivePreedit == true) dispatchEngineAction(KeyActionJson.ENTER)
        else performHostEnterOrAction()
    }

    private fun handleBackspacePress() {
        if (!isPasswordOrRawField && activeSessionId != 0L && lastSnapshot?.hasActivePreedit == true) {
            dispatchEngineAction(KeyActionJson.BACKSPACE); return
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
        val snap = TigerEngineManager.processKeyFast(activeSessionId, actionJson, false) ?: return
        applySnapshot(snap, false)
    }

    private fun applySnapshot(snapshot: SessionSnapshot, fromBackgroundRefinement: Boolean) {
        lastSnapshot = snapshot
        keyboardView?.isComposing = snapshot.hasActivePreedit
        if (snapshot.hasActivePreedit && isTextEditPanelOpen) setTextEditPanelVisible(false)
        preeditBar?.renderSnapshot(snapshot)
        updateSpacebarHint()

        val ic = currentInputConnection ?: return
        withSuppressedSelectionSync(ic) {
            if (!snapshot.committed.isNullOrEmpty()) {
                if (!prefs.inlineComposingText) ic.finishComposingText()
                ic.commitText(snapshot.committed, 1)
                hasRecentEngineCommit = true
            } else if (prefs.inlineComposingText) {
                if (snapshot.hasActivePreedit) {
                    val inlineText = snapshot.preeditSegments.mapNotNull { it.display.takeIf(String::isNotEmpty) }
                        .joinToString(" ").ifEmpty { snapshot.rawDisplay }
                    ic.setComposingText(inlineText, 1)
                } else if (!fromBackgroundRefinement) {
                    ic.finishComposingText()
                }
            }
        }
    }

    private fun resetEnginePreeditOnly() {
        val snap = if (activeSessionId != 0L) TigerEngineManager.processKeyFast(activeSessionId, KeyActionJson.ESCAPE, false) else null
        lastSnapshot = snap
        keyboardView?.isComposing = snap?.hasActivePreedit == true
        preeditBar?.renderSnapshot(snap)
        if (prefs.inlineComposingText) currentInputConnection?.let { ic -> withSuppressedSelectionSync(ic) { ic.finishComposingText() } }
        updateSpacebarHint()
    }

    private fun clearPendingPreeditOnExit() {
        if (lastSnapshot?.hasActivePreedit == true) resetEnginePreeditOnly()
        preeditBar?.setExpandedState(false)
    }

    private fun commitDirectToHost(text: String) {
        val ic = currentInputConnection ?: return
        hasRecentEngineCommit = false
        if (isRawNullType && text.length == 1) { sendKeyChar(text[0]); return }
        withSuppressedSelectionSync(ic) { ic.commitText(text, 1) }
    }

    private fun deleteOneUnitFromHost() {
        val ic = currentInputConnection ?: return
        if (isRawNullType) { sendDownUpKeyEvents(KeyEvent.KEYCODE_DEL); return }
        withSuppressedSelectionSync(ic) {
            if (!ic.getSelectedText(0).isNullOrEmpty()) { ic.commitText("", 1); return@withSuppressedSelectionSync }
            val before = ic.getTextBeforeCursor(2, 0)
            if (before.isNullOrEmpty()) { sendDownUpKeyEvents(KeyEvent.KEYCODE_DEL); return@withSuppressedSelectionSync }
            val count = if (before.length == 2 && Character.isHighSurrogate(before[0]) && Character.isLowSurrogate(before[1])) 2 else 1
            ic.deleteSurroundingText(count, 0)
        }
    }

    private fun moveCursorRelative(deltaChars: Int) {
        if (deltaChars == 0 || lastSnapshot?.hasActivePreedit == true) return
        val ic = currentInputConnection ?: return
        val keyCode = if (deltaChars < 0) KeyEvent.KEYCODE_DPAD_LEFT else KeyEvent.KEYCODE_DPAD_RIGHT
        if (isRawNullType) {
            repeat(abs(deltaChars)) { sendDownUpKeyEvents(keyCode) }
        } else if (currentSelStart >= 0 && currentSelEnd == currentSelStart) {
            val target = (currentSelStart + deltaChars).coerceAtLeast(0)
            withSuppressedSelectionSync(ic) { ic.setSelection(target, target) }
            currentSelStart = target; currentSelEnd = target
            syncHostLeftContext()
        } else {
            sendDownUpKeyEvents(keyCode)
        }
    }

    private fun sendMetaKeyEvent(keyCode: Int, shiftHeld: Boolean) {
        val ic = currentInputConnection ?: return
        if (!shiftHeld) { sendDownUpKeyEvents(keyCode); return }
        val now = SystemClock.uptimeMillis()
        val meta = KeyEvent.META_SHIFT_ON or KeyEvent.META_SHIFT_LEFT_ON
        ic.sendKeyEvent(KeyEvent(now, now, KeyEvent.ACTION_DOWN, keyCode, 0, meta))
        ic.sendKeyEvent(KeyEvent(now, now + 4L, KeyEvent.ACTION_UP, keyCode, 0, meta))
    }

    private fun performHostEnterOrAction() {
        val ic = currentInputConnection ?: return
        val noEnterAction = ((currentInputEditorInfo?.imeOptions ?: 0) and EditorInfo.IME_FLAG_NO_ENTER_ACTION) != 0
        if (!noEnterAction && currentImeAction in ACTIONABLE_IME_ACTIONS && ic.performEditorAction(currentImeAction)) return
        sendDownUpKeyEvents(KeyEvent.KEYCODE_ENTER)
    }

    private inline fun withSuppressedSelectionSync(ic: InputConnection, block: () -> Unit) {
        suppressSelectionSyncDepth++; ic.beginBatchEdit()
        try { block() } finally { ic.endBatchEdit(); suppressSelectionSyncDepth-- }
    }

    private fun inspectEditorInfo(info: EditorInfo?) {
        if (info == null) {
            isPasswordOrRawField = false; isRawNullType = false; isIncognitoNoLearn = false
            currentImeAction = EditorInfo.IME_ACTION_UNSPECIFIED
            keyboardView?.enterIconKind = EnterIconKind.RETURN; keyboardView?.enterLabel = ""
            return
        }
        val inputType = info.inputType
        val cls = inputType and InputType.TYPE_MASK_CLASS
        val variation = inputType and InputType.TYPE_MASK_VARIATION
        isRawNullType = inputType == InputType.TYPE_NULL
        val isPassword = when (cls) {
            InputType.TYPE_CLASS_TEXT -> variation == InputType.TYPE_TEXT_VARIATION_PASSWORD ||
                variation == InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD ||
                variation == InputType.TYPE_TEXT_VARIATION_WEB_PASSWORD
            InputType.TYPE_CLASS_NUMBER -> variation == InputType.TYPE_NUMBER_VARIATION_PASSWORD
            else -> false
        }
        isPasswordOrRawField = isPassword || isRawNullType
        isIncognitoNoLearn = (info.imeOptions and EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING) != 0
        val noEnterAction = (info.imeOptions and EditorInfo.IME_FLAG_NO_ENTER_ACTION) != 0
        currentImeAction = if (noEnterAction) EditorInfo.IME_ACTION_NONE else (info.imeOptions and EditorInfo.IME_MASK_ACTION)

        keyboardView?.enterIconKind = when (currentImeAction) {
            EditorInfo.IME_ACTION_SEARCH -> EnterIconKind.SEARCH
            EditorInfo.IME_ACTION_SEND -> EnterIconKind.SEND
            EditorInfo.IME_ACTION_GO -> EnterIconKind.GO
            EditorInfo.IME_ACTION_NEXT -> EnterIconKind.NEXT
            EditorInfo.IME_ACTION_DONE -> EnterIconKind.DONE
            else -> EnterIconKind.RETURN
        }
        keyboardView?.enterLabel = info.actionLabel?.toString()?.trim()?.takeIf { it.length in 1..4 } ?: ""
    }

    private fun ensureSessionForEditor(info: EditorInfo?) {
        if (!TigerEngineManager.isReady()) return
        val currentGen = TigerEngineManager.currentGeneration()
        if (currentGen != observedEngineGeneration) {
            observedEngineGeneration = currentGen
            packageSessions.clear()
            activeSessionId = 0L
            lastSnapshot = null
        }
        val pkg = info?.packageName?.takeIf { it.isNotBlank() } ?: "default"
        var sid = packageSessions[pkg] ?: 0L
        if (sid == 0L || TigerEngineManager.getSessionConfig(sid) == null) {
            sid = TigerEngineManager.createSession()
            if (sid != 0L) {
                packageSessions[pkg] = sid
                if (packageSessions.size > 16) {
                    val eldest = packageSessions.entries.first()
                    if (eldest.key != pkg) { TigerEngineManager.destroySession(eldest.value); packageSessions.remove(eldest.key) }
                }
            }
        }
        activeSessionId = sid
        if (sid != 0L) {
            val rawCfg = TigerEngineManager.bridgeRequestJson("GET", "/api/config")
            val baseCfg = TigerEngineManager.decodeOrLog("getConfig", rawCfg, DecodeConfig.serializer())
                ?: TigerEngineManager.getSessionConfig(sid)
            if (baseCfg != null) {
                lastSnapshot = TigerEngineManager.setSessionConfig(sid, baseCfg.copy(enableUserLearning = baseCfg.enableUserLearning && !isIncognitoNoLearn))
                keyboardView?.isComposing = lastSnapshot?.hasActivePreedit == true
                preeditBar?.renderSnapshot(lastSnapshot)
            }
        }
        updateSpacebarHint()
    }

    private fun syncHostLeftContext() {
        if (isPasswordOrRawField || activeSessionId == 0L) return
        TigerEngineManager.syncContext(activeSessionId, currentInputConnection?.getTextBeforeCursor(64, 0)?.toString() ?: "")
    }

    private fun toggleEngineBooleanConfig(transform: (DecodeConfig) -> DecodeConfig) {
        if (!TigerEngineManager.isReady()) return
        val current = TigerEngineManager.decodeOrLog("getConfig", TigerEngineManager.bridgeRequestJson("GET", "/api/config"), DecodeConfig.serializer()) ?: return
        val updated = transform(current)
        val resp = TigerEngineManager.bridgeRequestJson("POST", "/api/config", TigerJson.encodeToString(DecodeConfig.serializer(), updated))
        if (TigerEngineManager.isErrorJson(resp)) { Log.w(TAG, "Save config failed: $resp"); return }
        if (activeSessionId != 0L && isIncognitoNoLearn) {
            TigerEngineManager.setSessionConfig(activeSessionId, updated.copy(enableUserLearning = false))
        }
        refreshToolbarQuickStates()
        updateSpacebarHint()
    }

    private fun refreshToolbarQuickStates() {
        val cfg = if (activeSessionId != 0L) TigerEngineManager.getSessionConfig(activeSessionId) else null
        preeditBar?.updateQuickStates(
            twoCode = cfg?.enable1JianStem2 ?: true,
            traditional = cfg?.traditionalOutput ?: false,
            clipboardText = if (!isPasswordOrRawField) readFreshClipboardSuggestion() else null,
            textEditPanelOpen = isTextEditPanelOpen,
            oneHandMode = prefs.oneHandedMode,
            passwordOrRaw = isPasswordOrRawField,
            incognito = isIncognitoNoLearn,
        )
    }

    private fun readFreshClipboardSuggestion(): String? = runCatching {
        val cm = getSystemService(ClipboardManager::class.java) ?: return null
        if (!cm.hasPrimaryClip()) return null
        val desc = cm.primaryClipDescription ?: return null
        if (!desc.hasMimeType(ClipDescription.MIMETYPE_TEXT_PLAIN) && !desc.hasMimeType(ClipDescription.MIMETYPE_TEXT_HTML)) return null
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU && desc.extras?.getBoolean(ClipDescription.EXTRA_IS_SENSITIVE, false) == true) return null

        val ts = desc.timestamp
        if (ts <= 0L || ts == dismissedClipTimestamp) return null
        val ageMs = System.currentTimeMillis() - ts
        if (ageMs < -5_000L || ageMs > 180_000L) return null
        if (ts == cachedClipTimestamp) return cachedClipText

        val text = cm.primaryClip?.getItemAt(0)?.text?.toString()?.trim()
        cachedClipTimestamp = ts
        cachedClipText = if (!text.isNullOrEmpty() && text.length <= 120) text else null
        cachedClipText
    }.getOrNull()

    private fun updateSpacebarHint() {
        val kb = keyboardView ?: return
        if (isPasswordOrRawField) { kb.modeHintLabel = ""; return }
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
