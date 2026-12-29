// Modified 2026-12-14 for tiger-mixed-ime: initializes WindCore with "tiger" default schema
// and tiger-core AsyncEngineHost Stage-2 async neural refinement callbacks.

package com.windinput.ime.core

import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import com.windinput.ime.keyboard.KeyAction
import java.io.File
import uniffi.wind_android.UiEventListener
import uniffi.wind_android.WindCore

/**
 * Rust core session backed by `tiger-core` (`AsyncEngineHost`) via UniFFI (`uniffi.wind_android`).
 *
 * - Forward path: key / candidate select -> synchronous `KeyResult` (`EditOp` stream) + Stage-1 `CandidateUpdate`
 * - Reverse path: Stage-2 neural worker callback -> `UiEventListener.onCandidates` posted onto main looper
 */
class RustSession(
    internal val core: WindCore,
) : ImeSession {

    companion object {
        private const val TAG = "RustSession"
        private const val FRAME_BUDGET_US = 16_000L

        @Volatile
        private var verboseLog = false

        @Volatile
        private var instance: RustSession? = null

        @Synchronized
        fun getOrCreate(dataDir: File, userRoot: File?, localRoot: File): RustSession? {
            instance?.let { existing ->
                if (!existing.core.isFallbackEngine()) {
                    Log.i(TAG, "复用已有 Tiger 核心（IME 服务重建）")
                    if (userRoot != null) {
                        runCatching { existing.mountUserDir(userRoot) }
                    }
                    return existing
                }
                // Never permanently cache a 2-char dummy fallback engine.
                instance = null
            }
            val created = create(dataDir, userRoot, localRoot) ?: return null
            if (created.core.isFallbackEngine()) {
                Log.e(TAG, "Tiger 核心退化为兜底词库，不缓存单例，等待下次重试")
                return null
            }
            instance = created
            return created
        }

        fun mountUserDirIfInitialized(userDir: File): Boolean {
            val cur = instance ?: return false
            return cur.mountUserDir(userDir)
        }

        private fun create(dataDir: File, userRoot: File?, localRoot: File): RustSession? {
            return try {
                userRoot?.mkdirs()
                localRoot.mkdirs()
                val prefsFile = userRoot?.let { File(it, "mobile_engine_prefs.json") }
                val level = LogLevel.read(prefsFile, dataDir)
                verboseLog = LogLevel.verbose(level)
                uniffi.wind_android.initLogging(level)
                var sessionRef: RustSession? = null
                val core = WindCore(
                    dataDir.absolutePath,
                    userRoot?.absolutePath ?: "",
                    localRoot.absolutePath,
                    "tiger",
                    object : UiEventListener {
                        override fun onCandidates(update: uniffi.wind_android.CandidateUpdate) {
                            sessionRef?.dispatchCandidate(
                                update.seq.toLong(),
                                toUiCandidates(update),
                            )
                        }

                        override fun onHideCandidates(seq: kotlin.ULong) {
                            sessionRef?.dispatchCandidate(
                                seq.toLong(),
                                UiEvent.Candidates(composing = false, hasCandidates = false),
                            )
                        }

                        override fun onStatus(status: uniffi.wind_android.InputStatus) {
                            sessionRef?.dispatchStatus(
                                status.seq.toLong(),
                                toUiStatus(status),
                            )
                        }

                        override fun onToast(text: String) {
                            sessionRef?.dispatchToast(text)
                        }
                    },
                )
                Log.i(TAG, "Tiger Rust core ready: data=${dataDir.absolutePath} unlocked=${userRoot != null}")
                val session = RustSession(core)
                sessionRef = session
                // Sync initial status right after sessionRef is wired so constructor on_status is never lost.
                val initial = core.currentStatus()
                session.dispatchStatus(initial.seq.toLong(), toUiStatus(initial))
                session
            } catch (e: Throwable) {
                Log.e(TAG, "Tiger Rust core init failed, falling back to FakeSession", e)
                null
            }
        }

        private fun toUiCandidates(update: uniffi.wind_android.CandidateUpdate): UiEvent.Candidates =
            UiEvent.Candidates(
                composing = update.composing,
                hasCandidates = update.hasCandidates,
                preedit = update.preedit,
                preeditCaret = update.preeditCaret.toInt(),
                modeLabel = update.modeLabel,
                selected = update.selected.toInt(),
                page = update.page.toInt(),
                totalPages = update.totalPages.toInt(),
                revision = update.revision.toLong(),
                refinedNeedsAck = update.refinedNeedsAck,
                neuralPending = update.neuralPending,
                preeditSegments = update.preeditSegments.map(::toPreeditSegment),
                amendUi = toAmendUiState(update.amendUi),
            )

        private fun toPreeditSegment(seg: uniffi.wind_android.PreeditSegmentInfo): PreeditSegment =
            PreeditSegment(
                display = seg.display,
                surface = seg.surface,
                suspectLevel = seg.suspectLevel.toInt(),
                focusKind = when (seg.focusKind) {
                    uniffi.wind_android.PreeditFocusKind.NONE -> PreeditFocusKind.NONE
                    uniffi.wind_android.PreeditFocusKind.SOFT_SUSPECT -> PreeditFocusKind.SOFT_SUSPECT
                    uniffi.wind_android.PreeditFocusKind.LOCKED_SOLID -> PreeditFocusKind.LOCKED_SOLID
                    uniffi.wind_android.PreeditFocusKind.AMEND_PREVIEW -> PreeditFocusKind.AMEND_PREVIEW
                    uniffi.wind_android.PreeditFocusKind.PINNED -> PreeditFocusKind.PINNED
                },
                spanIndex = seg.spanIndex?.toInt(),
            )

        private fun toAmendUiState(info: uniffi.wind_android.AmendUiInfo): AmendUiState =
            AmendUiState(
                phase = when (info.phase) {
                    uniffi.wind_android.AmendPhase.NORMAL -> AmendPhase.NORMAL
                    uniffi.wind_android.AmendPhase.SLOT_EMPTY -> AmendPhase.SLOT_EMPTY
                    uniffi.wind_android.AmendPhase.CAPSULE_AUX1 -> AmendPhase.CAPSULE_AUX1
                    uniffi.wind_android.AmendPhase.CAPSULE_AUX2_HOLD -> AmendPhase.CAPSULE_AUX2_HOLD
                    uniffi.wind_android.AmendPhase.LOCKED_FOCUS -> AmendPhase.LOCKED_FOCUS
                },
                auxKeys = info.auxKeys,
                focusSpanIndex = info.focusSpanIndex?.toInt(),
                pinnedCount = info.pinnedCount.toInt(),
                warning = info.warning,
                digitPinsOnly = info.digitPinsOnly,
                canAmend = info.canAmend,
            )

        private fun toUiStatus(status: uniffi.wind_android.InputStatus): UiEvent.Status =
            UiEvent.Status(
                chineseMode = status.chineseMode,
                iconLabel = status.iconLabel,
                latinInput = status.latinInput,
                fullWidth = status.fullWidth,
                chinesePunct = status.chinesePunct,
                s2tEnabled = status.s2tEnabled,
                s2tShown = status.s2tShown,
            )

        private fun toCandidateOverrideItem(
            info: uniffi.wind_android.CandidateOverrideInfo,
        ): CandidateOverrideItem =
            CandidateOverrideItem(
                scheme = info.scheme,
                code = info.code,
                surface = info.surface,
                kind = when (info.kind) {
                    uniffi.wind_android.CandidateOverrideKind.PIN -> CandidateOverrideKind.PIN
                    uniffi.wind_android.CandidateOverrideKind.HIDE -> CandidateOverrideKind.HIDE
                },
                pinSlot = info.pinSlot.toInt(),
                updatedAt = info.updatedAt.toLong(),
            )
    }

    override var listener: ((UiEvent) -> Unit)? = null
        set(value) {
            field = value
            val cached = lastStatus
            if (value != null && cached != null) {
                if (Looper.myLooper() == Looper.getMainLooper()) {
                    value.invoke(cached)
                } else {
                    mainHandler.post { listener?.invoke(cached) }
                }
            }
        }

    private val mainHandler = Handler(Looper.getMainLooper())
    private var lastCandidateSeq = 0L
    private var lastStatusSeq = 0L
    private var deferCandidateDepth = 0
    private var deferredCandidate: Pair<Long, UiEvent.Candidates>? = null
    @Volatile
    private var lastStatus: UiEvent.Status? = null

    private fun dispatchCandidate(seq: Long, event: UiEvent.Candidates) {
        if (Looper.myLooper() == Looper.getMainLooper()) {
            if (deferCandidateDepth > 0) {
                val cur = deferredCandidate
                if (cur == null || seq >= cur.first) {
                    deferredCandidate = seq to event
                }
            } else {
                applyCandidateOnMain(seq, event)
            }
        } else {
            mainHandler.post { applyCandidateOnMain(seq, event) }
        }
    }

    private fun <T> withDeferredCandidates(
        block: () -> T,
        onResult: (T) -> Unit,
    ): T {
        if (Looper.myLooper() != Looper.getMainLooper()) {
            val result = block()
            onResult(result)
            return result
        }
        deferCandidateDepth++
        val result: T
        try {
            result = block()
            onResult(result)
        } finally {
            deferCandidateDepth--
            if (deferCandidateDepth == 0) {
                val pending = deferredCandidate
                deferredCandidate = null
                if (pending != null) {
                    applyCandidateOnMain(pending.first, pending.second)
                }
            }
        }
        return result
    }

    private fun dispatchEdits(ops: List<uniffi.wind_android.EditOp>) {
        if (ops.isEmpty()) return
        val event = UiEvent.Edits(ops.map(::toEditOp))
        if (Looper.myLooper() == Looper.getMainLooper()) {
            listener?.invoke(event)
        } else {
            mainHandler.post { listener?.invoke(event) }
        }
    }

    private fun applyCandidateOnMain(seq: Long, event: UiEvent.Candidates) {
        if (seq < lastCandidateSeq) return
        if (event.refinedNeedsAck) {
            // Confirm on the Android main thread right before rendering so any concurrent keystroke
            // that arrived before the Looper delivered this frame wins without being dropped.
            val accepted = guard.run("ackRefined", false) {
                core.ackRefined(event.revision.toULong())
            }
            if (!accepted) return
        }
        lastCandidateSeq = seq
        listener?.invoke(if (event.refinedNeedsAck) event.copy(refinedNeedsAck = false) else event)
    }

    private fun dispatchStatus(seq: Long, event: UiEvent.Status) {
        if (Looper.myLooper() == Looper.getMainLooper()) {
            applyStatusOnMain(seq, event)
        } else {
            mainHandler.post { applyStatusOnMain(seq, event) }
        }
    }

    private fun applyStatusOnMain(seq: Long, event: UiEvent.Status) {
        if (seq < lastStatusSeq) return
        lastStatusSeq = seq
        lastStatus = event
        listener?.invoke(event)
    }

    private fun dispatchToast(text: String) {
        val event = UiEvent.Toast(text)
        if (Looper.myLooper() == Looper.getMainLooper()) {
            listener?.invoke(event)
        } else {
            mainHandler.post { listener?.invoke(event) }
        }
    }

    fun mountUserDir(userDir: File): Boolean = guard.run("mountUserDir", false) {
        userDir.mkdirs()
        core.mountUserDir(userDir.absolutePath)
        true
    }

    private val guard = CoreGuard { what, e, first ->
        Log.e(TAG, "核心调用 $what 出错，已兜住", e)
        if (first) dispatchToast("输入法核心出错，已恢复")
    }

    override fun focusGained() = guard.run("focusGained", Unit) { core.focusGained() }

    override fun focusLost() = guard.run("focusLost", Unit) { core.focusLost() }

    override fun setLearningSuspended(on: Boolean) =
        guard.run("setLearningSuspended", Unit) { core.setLearningSuspended(on) }

    override fun assocHold(hold: Boolean) = guard.run("assocHold", Unit) { core.assocHold(hold) }

    override fun setPrecedingText(text: String) =
        guard.run("setPrecedingText", Unit) { core.setPrecedingText(text) }

    override fun separatorKey(): Char? =
        guard.run<String?>("separatorKey", null) { core.separatorKey() }?.firstOrNull()

    override fun schemas(): List<SchemaEntry> =
        guard.run("schemas", emptyList()) { core.schemas() }.mapIndexed { i, s ->
            SchemaEntry(
                index = i,
                id = s.id,
                name = s.name,
                iconLabel = s.iconLabel,
                active = s.active,
            )
        }

    override fun shuangpinLayouts(): List<LayoutEntry> =
        guard.run("shuangpinLayouts", emptyList()) { core.shuangpinLayouts() }
            .map { LayoutEntry(id = it.id, name = it.name, active = it.active) }

    override fun runCommand(cmd: EngineCmd) {
        val native = when (cmd) {
            EngineCmd.English -> uniffi.wind_android.EngineCommand.English
            is EngineCmd.SelectSchema ->
                uniffi.wind_android.EngineCommand.SelectSchema(cmd.index.toUInt())
            EngineCmd.TogglePunct -> uniffi.wind_android.EngineCommand.TogglePunct
            EngineCmd.ToggleWidth -> uniffi.wind_android.EngineCommand.ToggleWidth
            EngineCmd.ToggleS2t -> uniffi.wind_android.EngineCommand.ToggleS2t
            EngineCmd.ReloadConfig -> uniffi.wind_android.EngineCommand.ReloadConfig
            is EngineCmd.SetShuangpinLayout ->
                uniffi.wind_android.EngineCommand.SetShuangpinLayout(cmd.id)
        }
        guard.run("runCommand($cmd)", Unit) { core.runCommand(native) }
    }

    override fun setAutoSpace(on: Boolean) {
        guard.run("setAutoSpace", Unit) { core.setAutoSpace(on) }
    }

    override fun setTouchQuickTrigger(on: Boolean) {
        guard.run("setTouchQuickTrigger", Unit) { core.setTouchQuickTrigger(on) }
    }

    override fun setTouchKeyBindings(spec: String) {
        guard.run("setTouchKeyBindings", Unit) { core.setTouchKeyBindings(spec) }
    }

    override fun setKeypad(on: Boolean) {
        val t0 = SystemClock.elapsedRealtimeNanos()
        withDeferredCandidates(
            block = { guard.run("setKeypad", null) { core.setKeypad(on) } },
            onResult = { result -> if (result != null) deliver(result, "setKeypad", t0) },
        )
    }

    override fun keypadActive(): Boolean = guard.run("keypadActive", false) { core.keypadActive() }

    override fun keypadSupported(schemaId: String): Boolean =
        guard.run("keypadSupported", false) { core.keypadSupported(schemaId) }

    override fun schemeEngineType(schemaId: String): String? =
        guard.run<String?>("schemeEngineType", null) {
            try {
                core.schemaSettings(schemaId).engineType
            } catch (e: uniffi.wind_android.ConfigException) {
                null
            }
        }

    override fun keyPressed(action: KeyAction, shifted: Boolean, source: KeySource): Boolean {
        if (action is KeyAction.Commit) {
            val t0 = SystemClock.elapsedRealtimeNanos()
            var consumed = false
            withDeferredCandidates(
                block = { guard.run("pressLiteral", null) { core.pressLiteral(action.text) } },
                onResult = { result -> if (result != null) consumed = deliver(result, "pressLiteral", t0) },
            )
            return consumed
        }
        val key = when (action) {
            is KeyAction.Text -> uniffi.wind_android.PressKey.Char(action.char.toString(), shifted)
            is KeyAction.Keypad -> uniffi.wind_android.PressKey.Keypad(action.key.toString())
            KeyAction.ClearInput -> {
                reset()
                return true
            }
            KeyAction.Space -> uniffi.wind_android.PressKey.Space
            KeyAction.Backspace -> uniffi.wind_android.PressKey.Backspace
            KeyAction.Enter -> uniffi.wind_android.PressKey.Enter
            KeyAction.Tab -> uniffi.wind_android.PressKey.Tab
            KeyAction.Left -> uniffi.wind_android.PressKey.Left
            KeyAction.Right -> uniffi.wind_android.PressKey.Right
            KeyAction.Escape -> uniffi.wind_android.PressKey.Escape
            else -> return false
        }
        val native = when (source) {
            KeySource.TOUCH -> uniffi.wind_android.KeySource.TOUCH
            KeySource.PHYSICAL -> uniffi.wind_android.KeySource.PHYSICAL
        }
        val t0 = SystemClock.elapsedRealtimeNanos()
        var consumed = false
        withDeferredCandidates(
            block = { guard.run("press", null) { core.press(key, native) } },
            onResult = { result -> if (result != null) consumed = deliver(result, "press", t0) },
        )
        return consumed
    }

    override fun candidateSelected(index: Int, autoSpace: Boolean): Boolean {
        if (index < 0) return false
        var consumed = false
        withDeferredCandidates(
            block = {
                guard.run("selectCandidate", null) {
                    if (autoSpace) core.selectCandidate(index.toUInt()) else core.selectCandidatePlain(index.toUInt())
                }
            },
            onResult = { result ->
                if (result != null) {
                    dispatchEdits(result.ops)
                    consumed = result.consumed
                }
            },
        )
        return consumed
    }

    override fun candidateSelectedMatching(
        index: Int,
        expectedText: String,
        expectedRevision: Long,
        autoSpace: Boolean,
    ): Boolean {
        if (index < 0) return false
        var consumed = false
        val rev = expectedRevision.coerceAtLeast(0L).toULong()
        withDeferredCandidates(
            block = {
                guard.run("selectCandidateMatching", null) {
                    core.selectCandidateMatching(index.toUInt(), expectedText, rev, autoSpace)
                }
            },
            onResult = { result ->
                if (result != null) {
                    dispatchEdits(result.ops)
                    consumed = result.consumed
                }
            },
        )
        return consumed
    }

    override fun triggerAmend(): Boolean {
        val t0 = SystemClock.elapsedRealtimeNanos()
        var consumed = false
        withDeferredCandidates(
            block = { guard.run("triggerAmend", null) { core.triggerAmend() } },
            onResult = { result -> if (result != null) consumed = deliver(result, "triggerAmend", t0) },
        )
        return consumed
    }

    override fun focusAmendSpan(spanIndex: Int): Boolean {
        if (spanIndex < 0) return false
        val t0 = SystemClock.elapsedRealtimeNanos()
        var consumed = false
        withDeferredCandidates(
            block = { guard.run("focusAmendSpan", null) { core.focusAmendSpan(spanIndex.toUInt()) } },
            onResult = { result -> if (result != null) consumed = deliver(result, "focusAmendSpan", t0) },
        )
        return consumed
    }

    override fun exitAmendCapsule(): Boolean {
        val t0 = SystemClock.elapsedRealtimeNanos()
        var consumed = false
        withDeferredCandidates(
            block = { guard.run("exitAmendCapsule", null) { core.exitAmendCapsule() } },
            onResult = { result -> if (result != null) consumed = deliver(result, "exitAmendCapsule", t0) },
        )
        return consumed
    }

    override fun cancelAmend(): Boolean {
        val t0 = SystemClock.elapsedRealtimeNanos()
        var consumed = false
        withDeferredCandidates(
            block = { guard.run("cancelAmend", null) { core.cancelAmend() } },
            onResult = { result -> if (result != null) consumed = deliver(result, "cancelAmend", t0) },
        )
        return consumed
    }

    override fun leadingReadings(): List<LeadingReading> =
        guard.run("leadingReadings", emptyList()) { core.leadingReadings() }
            .map { LeadingReading(it.label, it.head, it.origLen.toInt(), it.selected) }

    override fun setLeadingReading(reading: LeadingReading): Boolean {
        var applied = false
        withDeferredCandidates(
            block = {
                guard.run("setLeadingReading", null) {
                    core.setLeadingReading(reading.head, reading.origLen.toUInt())
                }
            },
            onResult = { result ->
                if (result != null) {
                    dispatchEdits(result.ops)
                    applied = true
                }
            },
        )
        return applied
    }

    override fun candidateMenu(index: Int): List<CandidateMenuEntry> {
        if (index < 0) return emptyList()
        return guard.run("candidateMenu", emptyList()) { core.candidateMenu(index.toUInt()) }
            .map { CandidateMenuEntry(it.label, it.action, it.enabled) }
    }

    override fun candidateTooltip(index: Int): List<TooltipSection> {
        if (index < 0) return emptyList()
        return guard.run("candidateTooltip", emptyList()) { core.candidateTooltip(index.toUInt()) }
            .map { TooltipSection(it.title, it.inline, it.lines) }
    }

    override fun candidateMenuRun(index: Int, action: String): Boolean =
        index >= 0 && guard.run("candidateMenuRun", false) { core.candidateMenuRun(index.toUInt(), action) }

    override fun pinCandidate(
        schemaId: String,
        code: String,
        surface: String,
        pinSlot: Int,
    ): CandidateOverrideItem? {
        if (pinSlot !in 1..20) return null
        return guard.run("pinCandidate", null) {
            try {
                toCandidateOverrideItem(core.pinCandidate(schemaId, code, surface, pinSlot.toUByte()))
            } catch (e: uniffi.wind_android.ConfigException) {
                Log.w(TAG, "pinCandidate rejected: ${e.message}")
                null
            }
        }
    }

    override fun unpinCandidate(schemaId: String, code: String, surface: String): Boolean =
        guard.run("unpinCandidate", false) {
            try {
                core.unpinCandidate(schemaId, code, surface)
            } catch (e: uniffi.wind_android.ConfigException) {
                Log.w(TAG, "unpinCandidate rejected: ${e.message}")
                false
            }
        }

    override fun hideCandidate(
        schemaId: String,
        code: String?,
        surface: String,
    ): CandidateOverrideItem? =
        guard.run("hideCandidate", null) {
            try {
                toCandidateOverrideItem(core.hideCandidate(schemaId, code, surface))
            } catch (e: uniffi.wind_android.ConfigException) {
                Log.w(TAG, "hideCandidate rejected: ${e.message}")
                null
            }
        }

    override fun unhideCandidate(schemaId: String, code: String?, surface: String): Boolean =
        guard.run("unhideCandidate", false) {
            try {
                core.unhideCandidate(schemaId, code, surface)
            } catch (e: uniffi.wind_android.ConfigException) {
                Log.w(TAG, "unhideCandidate rejected: ${e.message}")
                false
            }
        }

    override fun listCandidateOverrides(schemaId: String?): List<CandidateOverrideItem> =
        guard.run("listCandidateOverrides", emptyList()) {
            core.listCandidateOverrides(schemaId).map(::toCandidateOverrideItem)
        }

    override var candidateComments: Boolean = false

    override fun candidateWindow(offset: Int, limit: Int): CandidatePage {
        val t0 = SystemClock.elapsedRealtimeNanos()
        val w = guard.run("candidates", null) {
            if (candidateComments) {
                core.candidatesWithComments(offset.toUInt(), limit.toUInt())
            } else {
                core.candidates(offset.toUInt(), limit.toUInt())
            }
        } ?: return CandidatePage(emptyList(), offset, 0, 0)
        val costUs = (SystemClock.elapsedRealtimeNanos() - t0) / 1000
        if (costUs > FRAME_BUDGET_US) {
            Log.w(TAG, "候选拉取阻塞主线程 ${costUs}µs（超一帧）offset=$offset limit=$limit")
        }
        return CandidatePage(
            items = w.items,
            offset = w.offset.toInt(),
            total = w.total.toInt(),
            selected = w.selected.toInt(),
            comments = w.comments,
            segments = w.textSegments.map { segs -> segs.map { TextSegment(it.text, it.role) } },
            rebuilt = w.rebuilt,
            diffRanges = w.diffRanges.map { ranges ->
                ranges.map { DiffRange(it.charStart.toInt(), it.charEnd.toInt()) }
            },
            revision = w.revision.toLong(),
        )
    }

    override fun reset() {
        val t0 = SystemClock.elapsedRealtimeNanos()
        withDeferredCandidates(
            block = { guard.run("clearComposition", null) { core.clearComposition() } },
            onResult = { result -> if (result != null) deliver(result, "reset", t0) },
        )
    }

    private fun deliver(result: uniffi.wind_android.KeyResult, label: String, t0: Long): Boolean {
        val costUs = (SystemClock.elapsedRealtimeNanos() - t0) / 1000
        if (costUs > FRAME_BUDGET_US) {
            Log.w(TAG, "$label 阻塞主线程 ${costUs}µs（超一帧）")
        }
        if (verboseLog) {
            Log.d(
                TAG,
                "$label ${costUs}µs -> consumed=${result.consumed} " +
                    "ops=" + result.ops.joinToString { "k${it.kind}:'${it.text}'" },
            )
        }
        dispatchEdits(result.ops)
        return result.consumed
    }

    private fun toEditOp(op: uniffi.wind_android.EditOp): EditOp = when (op.kind.toInt()) {
        0 -> EditOp.Commit(op.text)
        1 -> EditOp.SetComposition(op.text, op.count.toInt())
        2 -> EditOp.DeleteBackward(op.count.toInt())
        3 -> EditOp.ReplaceBackward(op.count.toInt(), op.text)
        4 -> EditOp.MoveCursor(op.delta)
        else -> error("未知 EditOp.kind=${op.kind}，核心与 K 侧的判别位定义已漂移")
    }
}
