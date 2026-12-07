package com.tigerime.android.bridge

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.os.UserManager
import android.system.Os
import android.util.Log
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.serialization.KSerializer
import java.io.File
import java.util.Locale
import java.util.concurrent.CopyOnWriteArraySet
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.locks.ReentrantReadWriteLock
import kotlin.concurrent.read
import kotlin.concurrent.write

sealed interface EngineRuntimeState {
    data object Uninitialized : EngineRuntimeState
    data object Loading : EngineRuntimeState
    data class Ready(
        val status: RuntimeStatus,
        val credentialStorageMounted: Boolean,
        val generation: Long = 1L,
    ) : EngineRuntimeState
    data class Failed(val message: String) : EngineRuntimeState
}

object TigerEngineManager {
    private const val TAG = "TigerIME"
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val mainHandler = Handler(Looper.getMainLooper())
    private val lock = ReentrantReadWriteLock()
    private val loadMutex = Mutex()
    private val reloadGen = AtomicLong(0L)

    private var handle: Long = 0L
    private var mountedCredentialStorage: Boolean = false

    private val _state = MutableStateFlow<EngineRuntimeState>(EngineRuntimeState.Uninitialized)
    val state: StateFlow<EngineRuntimeState> = _state.asStateFlow()

    private val refinedObservers = CopyOnWriteArraySet<(Long, Long) -> Unit>()
    private val reloadObservers = CopyOnWriteArraySet<(Long) -> Unit>()
    private val nativeListener = RefinedListener { sessionId, revision ->
        mainHandler.post { refinedObservers.forEach { it(sessionId, revision) } }
    }

    fun addRefinedObserver(observer: (Long, Long) -> Unit) { refinedObservers.add(observer) }
    fun removeRefinedObserver(observer: (Long, Long) -> Unit) { refinedObservers.remove(observer) }
    fun addReloadObserver(observer: (Long) -> Unit) { reloadObservers.add(observer) }
    fun removeReloadObserver(observer: (Long) -> Unit) { reloadObservers.remove(observer) }
    fun currentGeneration(): Long = reloadGen.get()

    fun isErrorJson(raw: String): Boolean = raw.trimStart().startsWith("""{"error":""")

    fun <T> decodeOrLog(op: String, raw: String?, serializer: KSerializer<T>): T? {
        if (raw.isNullOrEmpty()) return null
        if (isErrorJson(raw)) {
            Log.w(TAG, "$op error response: $raw")
            return null
        }
        return runCatching { TigerJson.decodeFromString(serializer, raw) }
            .onFailure { Log.w(TAG, "$op JSON decode failed", it) }
            .getOrNull()
    }

    fun ensureLoadedAsync(context: Context) {
        val appCtx = context.applicationContext
        val userUnlocked = isUserUnlocked(appCtx)
        lock.read {
            if (handle != 0L && (mountedCredentialStorage || !userUnlocked)) return
        }
        scope.launch { ensureLoadedInternal(appCtx, forceReload = false) }
    }

    suspend fun ensureLoadedSuspend(context: Context): Result<RuntimeStatus> =
        withContext(Dispatchers.IO) { ensureLoadedInternal(context.applicationContext, forceReload = false) }

    suspend fun reloadSuspend(context: Context): Result<RuntimeStatus> =
        withContext(Dispatchers.IO) { ensureLoadedInternal(context.applicationContext, forceReload = true) }

    private suspend fun ensureLoadedInternal(appCtx: Context, forceReload: Boolean): Result<RuntimeStatus> =
        loadMutex.withLock {
            val unlockedNow = isUserUnlocked(appCtx)
            if (!forceReload) {
                val existingReady = lock.read {
                    if (handle != 0L && (mountedCredentialStorage || !unlockedNow)) {
                        (_state.value as? EngineRuntimeState.Ready)?.status
                    } else {
                        null
                    }
                }
                if (existingReady != null) return@withLock Result.success(existingReady)
            }
            if (lock.read { handle == 0L } || forceReload) {
                _state.value = EngineRuntimeState.Loading
            }
            loadOrUpgradeBlocking(appCtx)
        }

    private fun syncCustomModelEnv(userDir: File?) {
        val modelsDir = userDir?.let { File(it, "models") }
        val files = modelsDir?.listFiles()?.filter { it.isFile && !it.name.endsWith(".tmp") }.orEmpty()
        val customBin = files
            .filter { it.name.lowercase(Locale.ROOT).endsWith(".bin") }
            .maxByOrNull { it.lastModified() }
        val customTgrnn = files
            .filter { it.name.lowercase(Locale.ROOT).endsWith(".tgrnn") }
            .maxByOrNull { it.lastModified() }

        runCatching {
            if (customBin != null) Os.setenv("TIGER_FIVEGRAM_BIN", customBin.absolutePath, true)
            else Os.unsetenv("TIGER_FIVEGRAM_BIN")
            if (customTgrnn != null) Os.setenv("TIGER_NEURAL_BIN", customTgrnn.absolutePath, true)
            else Os.unsetenv("TIGER_NEURAL_BIN")
        }.onFailure { Log.w(TAG, "Failed updating custom model environment", it) }
    }

    private fun loadOrUpgradeBlocking(appCtx: Context): Result<RuntimeStatus> = runCatching {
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

        if (userDir != null) {
            val prefs = TigerPreferences(appCtx)
            val configFile = File(userDir, "config.json")
            if (!prefs.mobileDefaultsInitialized && !configFile.exists()) {
                configFile.writeText(TigerJson.encodeToString(DecodeConfig.serializer(), DecodeConfig()))
                prefs.mobileDefaultsInitialized = true
            }
        }

        syncCustomModelEnv(userDir)

        val newHandle = TigerNative.nativeInit(engineDataDir.absolutePath, userDir?.absolutePath)
        check(newHandle != 0L) { "Failed initializing native Tiger engine from ${engineDataDir.absolutePath}" }
        TigerNative.nativeSetRefinedListener(newHandle, nativeListener)

        val rawStatus = TigerNative.nativeBridgeRequestJson(newHandle, "GET", "/api/status", "")
            ?: error("nativeBridgeRequestJson(/api/status) returned null")
        check(!isErrorJson(rawStatus)) { "Engine status failed: $rawStatus" }
        val status = TigerJson.decodeFromString(RuntimeStatus.serializer(), rawStatus)

        val (oldHandle, gen) = lock.write {
            val prev = handle
            handle = newHandle
            mountedCredentialStorage = unlocked
            prev to reloadGen.incrementAndGet()
        }
        if (oldHandle != 0L) TigerNative.nativeFree(oldHandle)

        _state.value = EngineRuntimeState.Ready(status, unlocked, gen)
        mainHandler.post { reloadObservers.forEach { it(gen) } }
        status
    }.onFailure { err ->
        Log.w(TAG, "Engine load failed", err)
        val fallbackStatus = lock.read {
            if (handle != 0L) {
                TigerNative.nativeBridgeRequestJson(handle, "GET", "/api/status", "")
                    ?.let { decodeOrLog("fallbackStatus", it, RuntimeStatus.serializer()) }
            } else {
                null
            }
        }
        if (fallbackStatus != null) {
            _state.value = EngineRuntimeState.Ready(fallbackStatus, mountedCredentialStorage, reloadGen.get())
        } else {
            _state.value = EngineRuntimeState.Failed(err.message ?: "Unknown native init failure")
        }
    }

    fun isReady(): Boolean = lock.read { handle != 0L }

    fun createSession(): Long = lock.read {
        if (handle == 0L) 0L else TigerNative.nativeCreateSession(handle)
    }

    fun destroySession(sessionId: Long): Boolean = lock.read {
        handle != 0L && sessionId > 0L && TigerNative.nativeDestroySession(handle, sessionId)
    }

    fun processKeyFast(sessionId: Long, actionJson: String, secureInput: Boolean): SessionSnapshot? = lock.read {
        if (handle == 0L || sessionId <= 0L) return null
        val raw = TigerNative.nativeProcessKeyFastJson(handle, sessionId, actionJson, secureInput)
        decodeOrLog("processKeyFast", raw, SessionSnapshot.serializer())
    }

    fun pollRefined(sessionId: Long, afterRevision: Long): SessionSnapshot? = lock.read {
        if (handle == 0L || sessionId <= 0L) return null
        val raw = TigerNative.nativePollRefinedJson(handle, sessionId, afterRevision)
        val parsed = decodeOrLog("pollRefined", raw, PollRefinedResponse.serializer())
        if (parsed?.ready == true) parsed.snapshot else null
    }

    fun syncContext(sessionId: Long, surroundingLeft: String): Boolean = lock.read {
        handle != 0L && sessionId > 0L && TigerNative.nativeSyncContext(handle, sessionId, surroundingLeft)
    }

    fun getSessionConfig(sessionId: Long): DecodeConfig? = lock.read {
        if (handle == 0L || sessionId <= 0L) return null
        decodeOrLog("getSessionConfig", TigerNative.nativeGetSessionConfigJson(handle, sessionId), DecodeConfig.serializer())
    }

    fun setSessionConfig(sessionId: Long, config: DecodeConfig): SessionSnapshot? = lock.read {
        if (handle == 0L || sessionId <= 0L) return null
        val cfgJson = TigerJson.encodeToString(DecodeConfig.serializer(), config)
        decodeOrLog("setSessionConfig", TigerNative.nativeSetSessionConfigJson(handle, sessionId, cfgJson), SessionSnapshot.serializer())
    }

    fun bridgeRequestJson(method: String, path: String, bodyJson: String = ""): String = lock.read {
        if (handle == 0L) return """{"error":"引擎正在初始化，请稍候…"}"""
        val cleanPath = path.trim().substringBefore('?')
        var resp = TigerNative.nativeBridgeRequestJson(handle, method, path, bodyJson)
            ?: """{"error":"原生桥接返回空响应"}"""
        if (isErrorJson(resp)) {
            Log.w(TAG, "bridgeRequestJson $method $path failed: $resp")
        } else if (method.equals("POST", ignoreCase = true)) {
            if (cleanPath == "/api/config/reset") {
                val baseReset = decodeOrLog("resetConfig", resp, DecodeConfig.serializer()) ?: DecodeConfig()
                val mobileReset = baseReset.copy(enable1JianStem2 = true)
                val mobileJson = TigerJson.encodeToString(DecodeConfig.serializer(), mobileReset)
                val patched = TigerNative.nativeBridgeRequestJson(handle, "POST", "/api/config", mobileJson)
                if (!patched.isNullOrEmpty() && !isErrorJson(patched)) {
                    resp = patched
                }
            }
            if (cleanPath in setOf("/api/reload", "/api/config", "/api/config/reset", "/api/packs/toggle")) {
                val gen = if (cleanPath == "/api/reload") {
                    reloadGen.incrementAndGet().also { nextGen ->
                        mainHandler.post { reloadObservers.forEach { it(nextGen) } }
                    }
                } else {
                    reloadGen.get()
                }
                val raw = TigerNative.nativeBridgeRequestJson(handle, "GET", "/api/status", "")
                decodeOrLog("refreshStatus", raw, RuntimeStatus.serializer())?.let { status ->
                    _state.value = EngineRuntimeState.Ready(status, mountedCredentialStorage, gen)
                }
            }
        }
        resp
    }

    private fun isUserUnlocked(context: Context): Boolean =
        context.getSystemService(UserManager::class.java)?.isUserUnlocked ?: true
}
