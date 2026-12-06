package com.tigerime.android.bridge

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.os.UserManager
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.concurrent.CopyOnWriteArraySet
import java.util.concurrent.locks.ReentrantReadWriteLock
import kotlin.concurrent.read
import kotlin.concurrent.write

sealed interface EngineRuntimeState {
    data object Uninitialized : EngineRuntimeState
    data object Loading : EngineRuntimeState
    data class Ready(val status: RuntimeStatus, val credentialStorageMounted: Boolean) : EngineRuntimeState
    data class Failed(val message: String) : EngineRuntimeState
}

/**
 * Thread-safe process-wide singleton owning the native Rust `AsyncEngineHost` handle.
 *
 * - Boots asynchronously on `Dispatchers.IO` so `InputMethodService.onCreate()` never ANRs.
 * - Supports Direct Boot (`userDir = null` before unlock, then seamless upgrade to `filesDir/user`).
 * - Applies mobile-friendly defaults on first launch (`app_profile = general`, `enable_1jian_stem2 = true`).
 * - Dispatches push Stage-2 `onRefinedReady(sessionId, revision)` notifications onto the main thread.
 */
object TigerEngineManager {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val mainHandler = Handler(Looper.getMainLooper())
    private val lock = ReentrantReadWriteLock()

    private var handle: Long = 0L
    private var mountedCredentialStorage: Boolean = false

    private val _state = MutableStateFlow<EngineRuntimeState>(EngineRuntimeState.Uninitialized)
    val state: StateFlow<EngineRuntimeState> = _state.asStateFlow()

    private val refinedObservers = CopyOnWriteArraySet<(Long, Long) -> Unit>()

    private val nativeListener = RefinedListener { sessionId, revision ->
        mainHandler.post {
            for (observer in refinedObservers) {
                observer(sessionId, revision)
            }
        }
    }

    fun addRefinedObserver(observer: (Long, Long) -> Unit) {
        refinedObservers.add(observer)
    }

    fun removeRefinedObserver(observer: (Long, Long) -> Unit) {
        refinedObservers.remove(observer)
    }

    fun ensureLoadedAsync(context: Context) {
        val appCtx = context.applicationContext
        val userUnlocked = isUserUnlocked(appCtx)
        lock.read {
            if (handle != 0L && (mountedCredentialStorage || !userUnlocked)) {
                return
            }
        }
        if (_state.value is EngineRuntimeState.Loading) return

        _state.value = EngineRuntimeState.Loading
        scope.launch {
            loadOrUpgradeBlocking(appCtx)
        }
    }

    suspend fun reloadSuspend(context: Context): Result<RuntimeStatus> = withContext(Dispatchers.IO) {
        val appCtx = context.applicationContext
        loadOrUpgradeBlocking(appCtx)
    }

    private fun loadOrUpgradeBlocking(appCtx: Context): Result<RuntimeStatus> {
        return runCatching {
            val engineDataDir = AssetInstaller.ensureInstalled(appCtx)
            val unlocked = isUserUnlocked(appCtx)
            val userDir: File? = if (unlocked) {
                File(appCtx.filesDir, "user").apply {
                    mkdirs()
                    File(this, "models").mkdirs()
                }
            } else {
                null
            }

            // Seed mobile-friendly defaults (`general` profile + 2-code `stem2` enabled) on very first install
            if (userDir != null) {
                val prefs = TigerPreferences(appCtx)
                val configFile = File(userDir, "config.json")
                if (!prefs.mobileDefaultsInitialized && !configFile.exists()) {
                    val mobileDefault = DecodeConfig(
                        appProfile = "general",
                        enable1JianStem2 = true,
                        englishTypoCorrect = false,
                        panguSpacing = true,
                        smartPunctuation = true,
                        enableUserLearning = true,
                    )
                    configFile.writeText(TigerJson.encodeToString(DecodeConfig.serializer(), mobileDefault))
                    prefs.mobileDefaultsInitialized = true
                }
            }

            val newHandle = TigerNative.nativeInit(
                engineDataDir.absolutePath,
                userDir?.absolutePath,
            )
            check(newHandle != 0L) {
                "Failed initializing native Tiger engine from ${engineDataDir.absolutePath}"
            }
            TigerNative.nativeSetRefinedListener(newHandle, nativeListener)

            val rawStatus = TigerNative.nativeBridgeRequestJson(newHandle, "GET", "/api/status", "")
            val status = TigerJson.decodeFromString(RuntimeStatus.serializer(), rawStatus)

            val oldHandle = lock.write {
                val prev = handle
                handle = newHandle
                mountedCredentialStorage = unlocked
                prev
            }
            if (oldHandle != 0L) {
                TigerNative.nativeFree(oldHandle)
            }

            _state.value = EngineRuntimeState.Ready(status, unlocked)
            status
        }.onFailure { err ->
            _state.value = EngineRuntimeState.Failed(err.message ?: "Unknown native init failure")
        }
    }

    fun isReady(): Boolean = lock.read { handle != 0L }

    fun createSession(appId: String?): Long = lock.read {
        if (handle == 0L) 0L else TigerNative.nativeCreateSession(handle, appId)
    }

    fun destroySession(sessionId: Long): Boolean = lock.read {
        if (handle == 0L || sessionId <= 0L) false
        else TigerNative.nativeDestroySession(handle, sessionId)
    }

    fun processKeyFast(sessionId: Long, actionJson: String, secureInput: Boolean): SessionSnapshot? = lock.read {
        if (handle == 0L || sessionId <= 0L) return null
        val raw = TigerNative.nativeProcessKeyFastJson(handle, sessionId, actionJson, secureInput) ?: return null
        runCatching { TigerJson.decodeFromString(SessionSnapshot.serializer(), raw) }.getOrNull()
    }

    fun processKeySync(sessionId: Long, actionJson: String, secureInput: Boolean): SessionSnapshot? = lock.read {
        if (handle == 0L || sessionId <= 0L) return null
        val raw = TigerNative.nativeProcessKeyJson(handle, sessionId, actionJson, secureInput) ?: return null
        runCatching { TigerJson.decodeFromString(SessionSnapshot.serializer(), raw) }.getOrNull()
    }

    fun pollRefined(sessionId: Long, afterRevision: Long): SessionSnapshot? = lock.read {
        if (handle == 0L || sessionId <= 0L) return null
        val raw = TigerNative.nativePollRefinedJson(handle, sessionId, afterRevision) ?: return null
        val parsed = runCatching {
            TigerJson.decodeFromString(PollRefinedResponse.serializer(), raw)
        }.getOrNull()
        if (parsed?.ready == true) parsed.snapshot else null
    }

    fun syncContext(sessionId: Long, surroundingLeft: String): Boolean = lock.read {
        if (handle == 0L || sessionId <= 0L) false
        else TigerNative.nativeSyncContext(handle, sessionId, surroundingLeft)
    }

    fun getSessionConfig(sessionId: Long): DecodeConfig? = lock.read {
        if (handle == 0L || sessionId <= 0L) return null
        val raw = TigerNative.nativeGetSessionConfigJson(handle, sessionId) ?: return null
        runCatching { TigerJson.decodeFromString(DecodeConfig.serializer(), raw) }.getOrNull()
    }

    fun setSessionConfig(sessionId: Long, config: DecodeConfig): SessionSnapshot? = lock.read {
        if (handle == 0L || sessionId <= 0L) return null
        val cfgJson = TigerJson.encodeToString(DecodeConfig.serializer(), config)
        val raw = TigerNative.nativeSetSessionConfigJson(handle, sessionId, cfgJson) ?: return null
        runCatching { TigerJson.decodeFromString(SessionSnapshot.serializer(), raw) }.getOrNull()
    }

    fun bridgeRequestJson(method: String, path: String, bodyJson: String = ""): String = lock.read {
        if (handle == 0L) return """{"error":"引擎正在初始化，请稍候…"}"""
        val resp = TigerNative.nativeBridgeRequestJson(handle, method, path, bodyJson)
        if ((path == "/api/reload" || path == "/api/config" || path == "/api/config/reset") && method.equals("POST", ignoreCase = true)) {
            refreshCachedStatusLocked()
        }
        resp
    }

    private fun refreshCachedStatusLocked() {
        if (handle == 0L) return
        val raw = TigerNative.nativeBridgeRequestJson(handle, "GET", "/api/status", "")
        runCatching {
            val status = TigerJson.decodeFromString(RuntimeStatus.serializer(), raw)
            _state.value = EngineRuntimeState.Ready(status, mountedCredentialStorage)
        }
    }

    private fun isUserUnlocked(context: Context): Boolean {
        val um = context.getSystemService(UserManager::class.java)
        return um?.isUserUnlocked ?: true
    }
}
