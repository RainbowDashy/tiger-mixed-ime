// Modified 2026-12-14 for tiger-mixed-ime: extracts both assets/data (UI assets) and
// assets/engine (core.tigerdict v5 with embedded companions, packs/**, futo-swipe/**, *.bin, *.tgrnn) with
// bundle-stamp upgrade cleanup (pruning stale models & legacy pre-v5 *.tsv files) while
// preserving user/user_habits.db and user/config.json.

package com.windinput.ime.core

import android.content.Context
import android.content.pm.PackageManager
import android.util.Log
import org.json.JSONObject
import java.io.File
import java.io.IOException

/**
 * Factory asset installer for Tiger Mixed IME:
 * - Extracts `assets/data` -> [DataDirs.dataDir] (UI icons, layouts, skins, keymaps, emoji)
 * - Extracts `assets/engine` -> [DataDirs.engineDir] (`core.tigerdict` v5 with embedded companions, `packs/`, `futo-swipe/`, `*.bin`, `*.tgrnn`)
 *
 * Uses a combined `versionCode:lastUpdateTime:bundleStamp` marker so APK upgrades cleanly replace
 * stale dictionary/model binaries (and prune obsolete `*.bin` / `*.tgrnn` models & legacy pre-v5
 * `*.tsv` files) while never touching `user/user_habits.db` or `user/config.json`.
 */
class AssetsInstaller(private val context: Context, private val dirs: DataDirs) {

    private companion object {
        const val TAG = "AssetsInstaller"
        const val ASSET_DATA_ROOT = "data"
        const val ASSET_ENGINE_ROOT = "engine"
        const val VERSION_MARKER = ".installed_version"
        val INSTALL_LOCK = Any()
    }

    fun installIfNeeded(): Boolean = synchronized(INSTALL_LOCK) {
        val current = currentVersion()
        val marker = File(dirs.dataDir, VERSION_MARKER)
        val engineMarker = File(dirs.engineDir, VERSION_MARKER)
        val hasEngineAssets = !context.assets.list(ASSET_ENGINE_ROOT).isNullOrEmpty()
        val engineReady = !hasEngineAssets || (engineMarker.isFile && engineMarker.readText().trim() == current)
        if (marker.isFile && marker.readText().trim() == current && engineReady) {
            return false
        }
        dirs.ensureCreated()
        copyAssetDir(ASSET_DATA_ROOT, dirs.dataDir)
        if (hasEngineAssets) {
            // Remove stale model binaries, legacy pre-v5 loose companion TSVs, and old scheme YAMLs before staging fresh ones.
            dirs.engineDir.listFiles()?.forEach { f ->
                if (f.isFile && (f.name.endsWith(".bin") || f.name.endsWith(".tgrnn") || f.name.endsWith(".tsv") || f.name.endsWith(".yaml"))) {
                    f.delete()
                }
            }
            File(dirs.engineDir, "packs").deleteRecursively()
            File(dirs.engineDir, "futo-swipe").deleteRecursively()
            copyAssetDir(ASSET_ENGINE_ROOT, dirs.engineDir)
            writeTextAtomically(engineMarker, current)
        }
        writeTextAtomically(marker, current)
        Log.i(TAG, "factory data & engine assets installed, version=$current")
        true
    }

    private fun currentVersion(): String {
        val pkgStamp = try {
            val info = context.packageManager.getPackageInfo(context.packageName, 0)
            val code = if (android.os.Build.VERSION.SDK_INT >= 28) {
                info.longVersionCode
            } else {
                @Suppress("DEPRECATION")
                info.versionCode.toLong()
            }
            "$code:${info.lastUpdateTime}"
        } catch (_: PackageManager.NameNotFoundException) {
            "unknown"
        }
        val engineStamp = runCatching {
            context.assets.open("$ASSET_ENGINE_ROOT/manifest.json").bufferedReader().use {
                JSONObject(it.readText()).optString("bundle_stamp", "")
            }
        }.getOrDefault("")
        return if (engineStamp.isNotEmpty()) "$pkgStamp:$engineStamp" else pkgStamp
    }

    private fun writeTextAtomically(target: File, text: String) {
        val parent = target.parentFile ?: throw IOException("missing parent for ${target.path}")
        parent.mkdirs()
        val tmp = File.createTempFile(".${target.name}.", ".tmp", parent)
        try {
            tmp.writeText(text)
            if (!tmp.renameTo(target)) {
                throw IOException("cannot replace ${target.path}")
            }
        } catch (t: Throwable) {
            tmp.delete()
            throw t
        }
    }

    private fun copyAssetDir(assetPath: String, target: File) {
        val assets = context.assets
        val children = assets.list(assetPath).orEmpty()
        if (children.isEmpty()) {
            val parent = target.parentFile ?: throw IOException("missing parent for ${target.path}")
            parent.mkdirs()
            val tmp = File.createTempFile(".${target.name}.", ".tmp", parent)
            try {
                assets.open(assetPath).use { input ->
                    tmp.outputStream().use { output -> input.copyTo(output) }
                }
                if (!tmp.renameTo(target)) {
                    throw IOException("cannot replace ${target.path}")
                }
            } catch (t: Throwable) {
                tmp.delete()
                throw t
            }
            return
        }
        target.mkdirs()
        for (child in children) {
            copyAssetDir("$assetPath/$child", File(target, child))
        }
    }
}
