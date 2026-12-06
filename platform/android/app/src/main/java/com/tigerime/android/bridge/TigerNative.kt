package com.tigerime.android.bridge

fun interface RefinedListener {
    fun onRefinedReady(sessionId: Long, revision: Long)
}

object TigerNative {
    init {
        System.loadLibrary("tiger_ffi")
    }

    @JvmStatic
    external fun nativeInit(dataDir: String, userDir: String?): Long

    @JvmStatic
    external fun nativeFree(handle: Long)

    @JvmStatic
    external fun nativeSetRefinedListener(handle: Long, listener: RefinedListener?)

    @JvmStatic
    external fun nativeCreateSession(handle: Long, appId: String?): Long

    @JvmStatic
    external fun nativeDestroySession(handle: Long, sessionId: Long): Boolean

    @JvmStatic
    external fun nativeProcessKeyJson(
        handle: Long,
        sessionId: Long,
        actionJson: String,
        secureInput: Boolean,
    ): String?

    @JvmStatic
    external fun nativeProcessKeyFastJson(
        handle: Long,
        sessionId: Long,
        actionJson: String,
        secureInput: Boolean,
    ): String?

    @JvmStatic
    external fun nativePollRefinedJson(
        handle: Long,
        sessionId: Long,
        afterRevision: Long,
    ): String?

    @JvmStatic
    external fun nativeSyncContext(
        handle: Long,
        sessionId: Long,
        surroundingLeft: String,
    ): Boolean

    @JvmStatic
    external fun nativeIngestLiveContext(handle: Long, text: String): Int

    @JvmStatic
    external fun nativeClearLiveContext(handle: Long)

    @JvmStatic
    external fun nativeGetSessionConfigJson(handle: Long, sessionId: Long): String?

    @JvmStatic
    external fun nativeSetSessionConfigJson(
        handle: Long,
        sessionId: Long,
        configJson: String,
    ): String?

    @JvmStatic
    external fun nativeBridgeRequestJson(
        handle: Long,
        method: String,
        path: String,
        bodyJson: String,
    ): String
}
