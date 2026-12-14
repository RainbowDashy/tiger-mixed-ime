package com.windinput.ime.core

import android.content.Context
import android.content.SharedPreferences

/**
 * 最近使用（LRU），解锁后经 Credential-Encrypted SharedPreferences 持久化，跨重启保留；
 * Direct Boot 锁屏未解锁期间自动退回内存暂存模式，避免触碰未解锁的 CE 存储。
 *
 * @param prefsName 各自的存储名；表情沿用 `recent_emoji`，升级后不丢已有记录
 */
class RecentStore(context: Context, private val prefsName: String, private val capacity: Int = 40) {

    private companion object {
        const val KEY = "items"
        const val SEPARATOR = "\u0001"
    }

    private val appContext = context.applicationContext ?: context
    private val transientItems = mutableListOf<String>()

    private fun cePrefsOrNull(): SharedPreferences? {
        if (!DataDirs.isUserUnlocked(appContext)) return null
        return runCatching { appContext.getSharedPreferences(prefsName, Context.MODE_PRIVATE) }.getOrNull()
    }

    fun list(): List<String> {
        val prefs = cePrefsOrNull() ?: return synchronized(transientItems) { transientItems.toList() }
        return prefs.getString(KEY, null)?.split(SEPARATOR)?.filter { it.isNotEmpty() } ?: emptyList()
    }

    /** 无痕时暂停记录：「最近使用」也是一种输入历史，界面上亮着「🕶 无痕」就不该留下 */
    @Volatile
    var paused = false

    fun record(item: String) {
        if (paused) return
        val prefs = cePrefsOrNull()
        if (prefs == null) {
            synchronized(transientItems) {
                transientItems.remove(item)
                transientItems.add(0, item)
                while (transientItems.size > capacity) transientItems.removeAt(transientItems.size - 1)
            }
            return
        }
        val items = list().toMutableList()
        items.remove(item)
        items.add(0, item)
        while (items.size > capacity) items.removeAt(items.size - 1)
        prefs.edit().putString(KEY, items.joinToString(SEPARATOR)).apply()
    }
}
