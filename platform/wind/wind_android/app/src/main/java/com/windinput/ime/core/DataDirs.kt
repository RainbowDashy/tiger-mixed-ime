// Modified 2026-12-14 for tiger-mixed-ime: added engineDir & userDir (user_habits.db / config.json),
// Direct-Boot safe fallback, and isolated localRoot (TigerMixedIME).

package com.windinput.ime.core

import android.content.Context
import android.content.SharedPreferences
import android.os.UserManager
import java.io.File
import java.util.concurrent.ConcurrentHashMap

/**
 * Data directory layout for Tiger Mixed IME (WindInputAndroid shell):
 * - Device-Protected (DE) storage (available during Direct Boot before first unlock):
 *   - [dataDir] (`deContext.filesDir/data`): factory UI assets (icons, layouts, skins, keymaps, emoji)
 *   - [engineDir] (`deContext.filesDir/data/engine`): factory Tiger engine assets (`core.tigerdict`, TSVs, `packs/`, `*.bin`, `*.tgrnn`)
 *   - [localRoot] (`deContext.filesDir/rust/data/TigerMixedIME`): regenerable local caches & logs
 *   - [dictCacheDir] (`deContext.cacheDir/dict`): regenerable dictionary cache
 * - Credential-Encrypted (CE) storage (gated on [isUnlocked] / `UserManager.isUserUnlocked`):
 *   - [userRoot]: persistent user directory (`Android/data/<pkg>/files`, falling back to CE `filesDir/user_root`;
 *     while locked during Direct Boot, falls back to DE-safe `deContext.filesDir/direct_boot_user` for read-only UI access)
 *   - [userDir] (`userRoot/user`): persistent Tiger user state (`user_habits.db`, `config.json`, `mobile_engine_prefs.json`, `stats.json`)
 *   - [mobileDir] (`userRoot/mobile`): keyboard UI preferences (`keyboard.toml`, custom layouts, skins)
 */
class DataDirs(context: Context) {

    companion object {
        private val migratedPrefs = ConcurrentHashMap.newKeySet<String>()

        fun deviceProtectedContext(context: Context): Context =
            if (context.isDeviceProtectedStorage) context else context.createDeviceProtectedStorageContext()

        fun isUserUnlocked(context: Context): Boolean =
            runCatching {
                context.getSystemService(UserManager::class.java)?.isUserUnlocked != false
            }.getOrDefault(true)

        /**
         * Open a Device-Protected [SharedPreferences] safe during Direct Boot. When the user is
         * unlocked, transparently migrates any pre-existing CE preferences once.
         */
        fun deviceProtectedPrefs(context: Context, name: String): SharedPreferences {
            val app = context.applicationContext ?: context
            val de = deviceProtectedContext(app)
            if (isUserUnlocked(app) && migratedPrefs.add(name)) {
                runCatching { de.moveSharedPreferencesFrom(app, name) }
            }
            return de.getSharedPreferences(name, Context.MODE_PRIVATE)
        }
    }

    private val appContext: Context = context.applicationContext ?: context
    val deviceContext: Context = deviceProtectedContext(appContext)

    val isUnlocked: Boolean
        get() = isUserUnlocked(appContext)

    val dataDir: File = File(deviceContext.filesDir, "data")

    val engineDir: File = File(dataDir, "engine")

    val swipeDir: File = File(engineDir, "futo-swipe")

    private val directBootFallbackUserRoot: File = File(deviceContext.filesDir, "direct_boot_user")

    val userRoot: File
        get() = if (isUnlocked) {
            runCatching { appContext.getExternalFilesDir(null) }.getOrNull()
                ?: File(appContext.filesDir, "user_root")
        } else {
            directBootFallbackUserRoot
        }

    val userDir: File
        get() = File(userRoot, "user")

    /** Non-null persistent CE [userDir] only after user unlock; null while locked in Direct Boot. */
    val unlockedUserDir: File?
        get() = if (isUnlocked) userDir else null

    val mobileDir: File
        get() = File(userRoot, "mobile")

    val keymapFile: File
        get() = File(mobileDir, "keymap.toml")

    val keymapEditorFile: File
        get() = File(mobileDir, "keymap_editor.toml")

    val userSkinsDir: File
        get() = File(mobileDir, "skins")

    val skinPrefsFile: File
        get() = File(mobileDir, "skin_prefs.toml")

    fun skinStore(): com.windinput.ime.skin.SkinStore =
        com.windinput.ime.skin.SkinStore(File(dataDir, "skins"), userSkinsDir, skinPrefsFile)

    val keyboardConfigFile: File
        get() = File(mobileDir, "keyboard.toml")

    val localRoot: File = File(deviceContext.filesDir, "rust/data/TigerMixedIME")

    val engineConfigFile: File
        get() = File(userDir, "config.json")

    val mobilePrefsFile: File
        get() = File(userDir, "mobile_engine_prefs.json")

    val dictCacheDir: File = File(deviceContext.cacheDir, "dict")

    fun ensureCreated() {
        dataDir.mkdirs()
        engineDir.mkdirs()
        localRoot.mkdirs()
        dictCacheDir.mkdirs()
        if (isUnlocked) {
            userDir.mkdirs()
            mobileDir.mkdirs()
        }
    }

    fun resolveDataFile(relPath: String): File? {
        if (isUnlocked) {
            val user = File(mobileDir, relPath)
            if (user.isFile) return user
        }
        val factory = File(dataDir, relPath)
        if (factory.isFile) return factory
        return null
    }
}

class StorageUnavailableException(message: String) : IllegalStateException(message)
