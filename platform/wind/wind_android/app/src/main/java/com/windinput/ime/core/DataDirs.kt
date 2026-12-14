// Modified 2026-12-14 for tiger-mixed-ime: added engineDir & userDir (user_habits.db / config.json),
// Direct-Boot safe fallback, and isolated localRoot (TigerMixedIME).

package com.windinput.ime.core

import android.content.Context
import java.io.File

/**
 * Data directory layout for Tiger Mixed IME (WindInputAndroid shell):
 * - [dataDir] (`filesDir/data`): factory UI assets (icons, layouts, skins, keymaps, emoji)
 * - [engineDir] (`filesDir/data/engine`): factory Tiger engine assets (`core.tigerdict`, TSVs, `packs/`, `*.bin`, `*.tgrnn`)
 * - [userRoot]: persistent user directory (`Android/data/<pkg>/files`, falling back to `filesDir/user_root` during Direct Boot)
 * - [userDir] (`userRoot/user`): persistent Tiger user state (`user_habits.db`, `config.json`, `stats.json`), preserved across upgrades
 * - [mobileDir] (`userRoot/mobile`): keyboard UI preferences (`keyboard.toml`, custom layouts, skins)
 * - [localRoot] (`filesDir/rust/data/TigerMixedIME`): regenerable local caches & logs
 */
class DataDirs(context: Context) {

    val dataDir: File = File(context.filesDir, "data")

    val engineDir: File = File(dataDir, "engine")

    val userRoot: File = runCatching { context.getExternalFilesDir(null) }.getOrNull()
        ?: File(context.filesDir, "user_root")

    val userDir: File = File(userRoot, "user")

    val mobileDir: File = File(userRoot, "mobile")

    val keymapFile: File = File(mobileDir, "keymap.toml")

    val keymapEditorFile: File = File(mobileDir, "keymap_editor.toml")

    val userSkinsDir: File = File(mobileDir, "skins")

    val skinPrefsFile: File = File(mobileDir, "skin_prefs.toml")

    fun skinStore(): com.windinput.ime.skin.SkinStore =
        com.windinput.ime.skin.SkinStore(File(dataDir, "skins"), userSkinsDir, skinPrefsFile)

    val keyboardConfigFile: File = File(mobileDir, "keyboard.toml")

    val localRoot: File = File(context.filesDir, "rust/data/TigerMixedIME")

    val engineConfigFile: File = File(userDir, "config.json")

    val dictCacheDir: File = File(context.cacheDir, "dict")

    fun ensureCreated() {
        dataDir.mkdirs()
        engineDir.mkdirs()
        userDir.mkdirs()
        mobileDir.mkdirs()
        localRoot.mkdirs()
        dictCacheDir.mkdirs()
    }

    fun resolveDataFile(relPath: String): File? {
        val user = File(mobileDir, relPath)
        if (user.isFile) return user
        val factory = File(dataDir, relPath)
        if (factory.isFile) return factory
        return null
    }
}

class StorageUnavailableException(message: String) : IllegalStateException(message)
