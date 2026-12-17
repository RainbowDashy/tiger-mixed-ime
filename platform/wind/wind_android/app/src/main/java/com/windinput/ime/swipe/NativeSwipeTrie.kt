package com.windinput.ime.swipe

import android.util.Log

/**
 * Native handle for [tiger_swipe::CompactSwipeTrie] (`libtiger_swipe_trie.so`),
 * providing an ABI-exact `ITrie*` pointer to [org.futo.ml.inference.SwipeDecoder.setMode].
 */
class NativeSwipeTrie private constructor(
    private var handle: Long,
    val itriePointer: Long,
    val wordCount: Int,
) : AutoCloseable {

    val isOpen: Boolean get() = handle != 0L

    override fun close() {
        val ptr = handle
        if (ptr != 0L) {
            handle = 0L
            nativeDestroy(ptr)
        }
    }

    companion object {
        private const val TAG = "NativeSwipeTrie"

        @Volatile
        var loaded: Boolean = false
            private set

        private val initResult: Boolean by lazy {
            try {
                System.loadLibrary("tiger_swipe_trie")
                loaded = true
                true
            } catch (t: Throwable) {
                Log.w(TAG, "libtiger_swipe_trie.so unavailable: ${t.message}")
                loaded = false
                false
            }
        }

        fun loadFromFile(path: String, letters: String = "abcdefghijklmnopqrstuvwxyz"): NativeSwipeTrie? {
            if (!initResult) return null
            return wrapHandle(nativeLoadFromFile(path, letters))
        }

        fun loadFromBuffer(content: String, letters: String = "abcdefghijklmnopqrstuvwxyz"): NativeSwipeTrie? {
            if (!initResult || content.isEmpty()) return null
            return wrapHandle(nativeLoadFromBuffer(content, letters))
        }

        private fun wrapHandle(handle: Long): NativeSwipeTrie? {
            if (handle == 0L) return null
            val itrie = nativeItriePointer(handle)
            if (itrie == 0L) {
                nativeDestroy(handle)
                return null
            }
            val count = nativeWordCount(handle)
            return NativeSwipeTrie(handle, itrie, count)
        }

        @JvmStatic
        private external fun nativeLoadFromFile(path: String, letters: String): Long

        @JvmStatic
        private external fun nativeLoadFromBuffer(content: String, letters: String): Long

        @JvmStatic
        private external fun nativeItriePointer(handle: Long): Long

        @JvmStatic
        private external fun nativeWordCount(handle: Long): Int

        @JvmStatic
        private external fun nativeDestroy(handle: Long)
    }
}
