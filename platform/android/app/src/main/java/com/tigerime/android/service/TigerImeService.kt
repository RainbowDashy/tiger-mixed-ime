package com.tigerime.android.service

import android.content.BroadcastReceiver
import android.content.ClipboardManager
import android.content.ComponentCallbacks2
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.res.Configuration
import android.inputmethodservice.InputMethodService
import android.os.Build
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
import com.tigerime.android.ui.keyboard.KeyboardLayer
import com.tigerime.android.ui.keyboard.KeyboardView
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

    private val packageSessions = LinkedHashMap<String, Long>(16, 0.75f, true)
    private var activePackage: String = "default"
    private var activeSessionId: Long = 0L
    private var lastSnapshot: SessionSnapshot? = null

    private var isPasswordOrRawField: Boolean = false
    private var isRawNullType: Boolean = false
    private var isIncognitoNoLearn: Boolean = false
    private var currentImeAction: Int = EditorInfo.IME_ACTION_UNSPECIFIED
    private var hasRecentEngineCommit: Boolean = false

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
                // Upgrade from Direct Boot DE storage to full CE user storage (`user_habits.db`, `config.json`)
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
                        keyboardView?.modeHintLabel = "正在加载词库…"
                    }
                    is EngineRuntimeState.Failed -> {
                        keyboardView?.modeHintLabel = "直通模式 (引擎异常)"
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
    }

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        if (level >= ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN) {
            TigerEngineManager.isReady().let { ready ->
                if (ready) {
                    TigerEngineManager.bridgeRequestJson("GET", "/api/stats")
                }
            }
        }
    }

    // Never cover the whole screen in landscape mode — keep host app visible!
    override fun onEvaluateFullscreenMode(): Boolean = false

    override fun onCreateInputView(): View {
        // Opt into edge-to-edge window insets so navigation gesture bar never overlaps bottom row
        window?.window?.let { imeWin ->
            WindowCompat.setDecorFitsSystemWindows(imeWin, false)
        }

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
            hapticEnabled = prefs.hapticEnabled
            soundEnabled = prefs.soundOnKeypress
            popupEnabled = prefs.keyPopupEnabled
            keyboardHeightDp = prefs.keyboardHeightDp
            listener = keyboardListener
        }

        bodyFrame.addView(kb)
        // Mount expandable candidate grid over the exact same FrameLayout height as KeyboardView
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
        updateSpacebarHint()
        refreshToolbarQuickStates()
        return root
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
        // Reload user UI preferences in case the user just returned from Settings
        palette = KeyboardTheme.resolve(this, prefs.themeMode)
        rootContainer?.setBackgroundColor(palette.keyboardBg)
        preeditBar?.updatePalette(palette)
        keyboardView?.apply {
            updatePalette(palette)
            hapticEnabled = prefs.hapticEnabled
            soundEnabled = prefs.soundOnKeypress
            popupEnabled = prefs.keyPopupEnabled
            keyboardHeightDp = prefs.keyboardHeightDp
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

        // User tapped elsewhere in the text field or selected a range: clear stale preedit & re-sync context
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
    // Touch Keyboard & Toolbar Listeners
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
    }

    private val barListener = object : PreeditCandidateBar.Listener {
        override fun onSelectCandidate(oneBasedIndex: Int) {
            dispatchEngineAction(KeyActionJson.selectCandidate(oneBasedIndex))
        }

        override fun onPagePrev() {
            dispatchEngineAction(KeyActionJson.PAGE_PREV)
        }

        override fun onPageNext() {
            dispatchEngineAction(KeyActionJson.PAGE_NEXT)
        }

        override fun onClearPreedit() {
            resetEnginePreeditOnly()
        }

        override fun onQuickText(text: String) {
            handleTextInput(text)
        }

        override fun onTriggerReverseLookup() {
            keyboardView?.setKeyboardLayer(KeyboardLayer.QWERTY)
            handleTextInput("`")
        }

        override fun onToggleTwoCode() {
            toggleEngineBooleanConfig { cfg -> cfg.copy(enable1JianStem2 = !cfg.enable1JianStem2) }
        }

        override fun onToggleTraditional() {
            toggleEngineBooleanConfig { cfg -> cfg.copy(traditionalOutput = !cfg.traditionalOutput) }
        }

        override fun onPasteClipboard(text: String) {
            commitDirectToHost(text)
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

        override fun onExpandedChanged(expanded: Boolean) {
            keyboardView?.visibility = if (expanded) View.INVISIBLE else View.VISIBLE
        }
    }

    // -------------------------------------------------------------------------
    // Core Dispatch & InputConnection Mechanics
    // -------------------------------------------------------------------------

    private fun handleTextInput(text: String) {
        if (text.isEmpty()) return

        // Direct passthrough in password fields, raw terminals, numpad layer, or while engine boots
        if (isPasswordOrRawField ||
            keyboardView?.layer == KeyboardLayer.NUMPAD ||
            !TigerEngineManager.isReady() ||
            activeSessionId == 0L
        ) {
            commitDirectToHost(text)
            return
        }

        val composing = lastSnapshot?.hasActivePreedit == true

        // Multi-char symbol (e.g., full-width symbol from SYMBOLS_2): commit pending preedit first, then insert
        if (text.length > 1) {
            if (composing) {
                dispatchEngineAction(KeyActionJson.SPACE)
            }
            commitDirectToHost(text)
            return
        }

        val ch = text[0]
        // Non-ASCII symbols (`，。？！【】¥…`) bypass ASCII lattice after committing any active preedit
        if (ch.code > 127) {
            if (composing) {
                dispatchEngineAction(KeyActionJson.SPACE)
            }
            commitDirectToHost(text)
            return
        }

        // Digits on QWERTY flick or SYMBOLS_1: when Idle, insert literal digit directly (preserves `3.14` context!)
        if (ch.isDigit() && !composing) {
            commitDirectToHost(text)
            syncHostLeftContext()
            return
        }

        // If composing in non-literal mode and user flicks a digit `1..9`, commit #1 first then insert the digit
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

        // If Idle and engine neither opened preedit nor committed smart punctuation, insert literal char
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

        // Idle Backspace: trigger SQLite negative-feedback correction if user immediately deletes a committed phrase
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
                    val inlineText = snapshot.candidates.firstOrNull()?.text ?: snapshot.rawDisplay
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
            preeditBar?.renderSnapshot(snap)
        } else {
            lastSnapshot = null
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
            // Surrogate-pair aware UTF-16 deletion so emojis delete cleanly in a single tap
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
    // Session, Context, & EditorInfo Helpers
    // -------------------------------------------------------------------------

    private fun inspectEditorInfo(info: EditorInfo?) {
        if (info == null) {
            isPasswordOrRawField = false
            isRawNullType = false
            isIncognitoNoLearn = false
            currentImeAction = EditorInfo.IME_ACTION_UNSPECIFIED
            keyboardView?.enterLabel = "⏎"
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
        keyboardView?.enterLabel = when (currentImeAction) {
            EditorInfo.IME_ACTION_SEARCH -> "搜索"
            EditorInfo.IME_ACTION_SEND -> "发送"
            EditorInfo.IME_ACTION_GO -> "前往"
            EditorInfo.IME_ACTION_NEXT -> "下一项"
            EditorInfo.IME_ACTION_DONE -> "完成"
            else -> "⏎"
        }
    }

    private fun ensureSessionForEditor(info: EditorInfo?) {
        if (!TigerEngineManager.isReady()) return
        val pkg = info?.packageName?.takeIf { it.isNotBlank() } ?: "default"
        activePackage = pkg

        var sid = packageSessions[pkg] ?: 0L
        if (sid == 0L || TigerEngineManager.getSessionConfig(sid) == null) {
            sid = TigerEngineManager.createSession(pkg)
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
                val isDevApp = isDeveloperPackage(pkg)
                val targetCfg = baseCfg.copy(
                    appProfile = if (isDevApp) "developer" else baseCfg.appProfile,
                    enableUserLearning = baseCfg.enableUserLearning && !isIncognitoNoLearn,
                )
                lastSnapshot = TigerEngineManager.setSessionConfig(sid, targetCfg)
                preeditBar?.renderSnapshot(lastSnapshot)
            }
        }
        updateSpacebarHint()
    }

    private fun isDeveloperPackage(pkg: String): Boolean {
        val lower = pkg.lowercase()
        return lower.contains("termux") ||
            lower.contains("connectbot") ||
            lower.contains("juicessh") ||
            lower.contains("acode") ||
            lower.contains("spck") ||
            lower.contains("git")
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

        // Ensure current session preserves incognito guard if active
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
        val clipText = if (!isPasswordOrRawField) readShortClipboardText() else null
        preeditBar?.updateQuickStates(
            twoCode = cfg?.enable1JianStem2 ?: true,
            traditional = cfg?.traditionalOutput ?: false,
            clipboardText = clipText,
        )
    }

    private fun readShortClipboardText(): String? {
        return runCatching {
            val cm = getSystemService(ClipboardManager::class.java) ?: return null
            if (!cm.hasPrimaryClip()) return null
            val item = cm.primaryClip?.getItemAt(0) ?: return null
            val text = item.text?.toString()?.trim() ?: return null
            if (text.isNotEmpty() && text.length <= 120) text else null
        }.getOrNull()
    }

    private fun updateSpacebarHint() {
        val kb = keyboardView ?: return
        if (isPasswordOrRawField) {
            kb.modeHintLabel = "安全直通"
            return
        }
        val state = TigerEngineManager.state.value
        if (state !is EngineRuntimeState.Ready) {
            kb.modeHintLabel = if (state is EngineRuntimeState.Failed) "直通模式" else "词库加载中…"
            return
        }
        val mode = lastSnapshot?.mode ?: "idle"
        kb.modeHintLabel = when (mode) {
            "verbatim_span" -> "英文胶囊 · 空格上屏"
            "cap_span" -> "大写英文 · ' 闭合"
            "reverse_lookup" -> "拼音拆根 · 空格上屏"
            "quick_symbol" -> "快符短语 · 空格上屏"
            "dual_track" -> "空格上屏首选"
            else -> {
                val twoCode = lastSnapshot?.config?.enable1JianStem2
                    ?: state.status.defaultConfig.enable1JianStem2
                val prefix = if (twoCode) "虎码2码" else "虎码混输"
                val nnTag = if (state.status.stats.hasNeural) " · 神经精排" else ""
                "$prefix$nnTag"
            }
        }
    }
}
