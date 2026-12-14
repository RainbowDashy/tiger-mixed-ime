// Modified 2026-12-14 for tiger-mixed-ime: local-only offline clipboard history store.

package com.windinput.ime.core

import android.content.ClipboardManager
import android.content.Context
import android.os.Handler
import android.os.Looper
import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.concurrent.Executors

/**
 * Local clipboard history store: listens to the system clipboard and persists pinned/recent text
 * locally to `clipboard.json` (skipping IS_SENSITIVE entries from password managers).
 */
class ClipboardStore(context: Context) : ClipboardManager.OnPrimaryClipChangedListener {

    private companion object {
        const val TAG = "ClipboardStore"
        const val MAX_TEXT_LEN = 100_000
    }

    private val appContext = context.applicationContext ?: context
    private val clipboardManager =
        appContext.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager

    private val entries = ClipEntries()
    private val io = Executors.newSingleThreadExecutor { Thread(it, "clipboard-io") }
    private val main = Handler(Looper.getMainLooper())

    private var loaded = false
    private var dirtyBeforeLoad = false

    var onChanged: (() -> Unit)? = null
    var onNewClip: ((String) -> Unit)? = null

    init {
        if (DataDirs.isUserUnlocked(appContext)) {
            scheduleLoadFromDisk()
        }
    }

    /** Called after Direct Boot unlock (`ACTION_USER_UNLOCKED`) to mount CE `clipboard.json`. */
    fun onUserUnlocked() {
        if (!loaded && DataDirs.isUserUnlocked(appContext)) {
            scheduleLoadFromDisk()
        }
    }

    private fun ceFileOrNull(): File? {
        if (!DataDirs.isUserUnlocked(appContext)) return null
        return runCatching { File(appContext.filesDir, "clipboard.json") }.getOrNull()
    }

    private fun scheduleLoadFromDisk() {
        if (io.isShutdown) return
        io.execute {
            val fromDisk = readFile()
            main.post { merge(fromDisk) }
        }
    }

    fun start() = clipboardManager.addPrimaryClipChangedListener(this)

    fun stop() {
        clipboardManager.removePrimaryClipChangedListener(this)
        io.shutdown()
    }

    fun list(): List<ClipEntries.Entry> = entries.list()

    override fun onPrimaryClipChanged() {
        val clip = clipboardManager.primaryClip ?: return
        if (clip.description?.extras?.let { ex -> ClipEntries.isSensitive { @Suppress("DEPRECATION") ex.get(it) } } == true) {
            return
        }
        val item = clip.getItemAt(0)
        val desc = clip.description
        val mimes = desc?.let { d -> (0 until d.mimeTypeCount).map { d.getMimeType(it) } }.orEmpty()
        if (item?.uri != null && mimes.any { it.startsWith("image/") }) {
            return
        }
        val text = item?.coerceToText(null)?.toString() ?: return
        if (text.isBlank() || text.length > MAX_TEXT_LEN) return
        add(text)
        onNewClip?.invoke(text)
    }

    fun add(text: String) {
        entries.add(text, System.currentTimeMillis())
        persistAndNotify()
    }

    fun removeSync(id: String) {
        if (entries.removeSync(id)) persistAndNotify()
    }

    fun setPinned(text: String, pinned: Boolean) {
        if (entries.setPinned(text, pinned)) persistAndNotify()
    }

    fun remove(text: String) {
        if (entries.remove(text)) persistAndNotify()
    }

    fun clearUnpinned() {
        if (entries.clearUnpinned()) persistAndNotify()
    }

    private fun persistAndNotify() {
        if (loaded) {
            val snapshot = entries.persistable()
            if (!io.isShutdown) io.execute { writeFile(snapshot) }
        } else {
            dirtyBeforeLoad = true
        }
        onChanged?.invoke()
    }

    private fun merge(fromDisk: List<ClipEntries.Entry>) {
        entries.merge(fromDisk)
        loaded = true
        if (dirtyBeforeLoad) persistAndNotify() else onChanged?.invoke()
    }

    private fun writeFile(snapshot: List<ClipEntries.Entry>) {
        val file = ceFileOrNull() ?: return
        try {
            val arr = JSONArray()
            for (e in snapshot) {
                arr.put(
                    JSONObject()
                        .put("text", e.text)
                        .put("time", e.time)
                        .put("pinned", e.pinned),
                )
            }
            val tmp = File(file.parentFile, "${file.name}.tmp")
            tmp.writeText(arr.toString())
            if (!tmp.renameTo(file)) Log.w(TAG, "replace clipboard.json failed")
        } catch (e: Exception) {
            Log.w(TAG, "persist clipboard failed", e)
        }
    }

    private fun readFile(): List<ClipEntries.Entry> {
        val file = ceFileOrNull() ?: return emptyList()
        if (!file.isFile) return emptyList()
        return try {
            val arr = JSONArray(file.readText())
            (0 until arr.length()).map { i ->
                val o = arr.getJSONObject(i)
                ClipEntries.Entry(o.getString("text"), o.getLong("time"), o.getBoolean("pinned"))
            }
        } catch (e: Exception) {
            Log.w(TAG, "load clipboard failed", e)
            emptyList()
        }
    }
}
