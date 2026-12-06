package com.tigerime.android.bridge

import android.content.Context
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import java.io.File

@Serializable
private data class AssetFileEntry(
    val name: String,
    val size: Long,
    val stamp: String = "",
)

@Serializable
private data class AssetBundleManifest(
    @SerialName("bundle_stamp") val bundleStamp: String,
    val files: List<AssetFileEntry>,
)

/**
 * Atomically extracts bundled dictionaries & mmap models (`core.tigerdict`, `TGRLM04`,
 * `Tiger-Qwen-BPE-8L`, companion TSVs) into Device-Encrypted `noBackupFilesDir/engine_data` so:
 *   1. Direct Boot works immediately after reboot before lockscreen unlock.
 *   2. Android Auto-Backup never uploads static 85 MB model binaries.
 *   3. Subsequent cold starts validate `manifest.json` + file lengths in `< 1 ms`.
 */
object AssetInstaller {
    private const val ASSET_PREFIX = "engine"
    private const val MANIFEST_NAME = "manifest.json"
    private val installLock = Any()

    fun deviceEngineDir(context: Context): File {
        val deCtx = context.createDeviceProtectedStorageContext()
        return File(deCtx.noBackupFilesDir, "engine_data")
    }

    fun ensureInstalled(context: Context): File = synchronized(installLock) {
        val targetDir = deviceEngineDir(context)
        if (!targetDir.exists()) {
            targetDir.mkdirs()
        }

        val assetManager = context.assets
        val rawManifest = assetManager.open("$ASSET_PREFIX/$MANIFEST_NAME")
            .bufferedReader()
            .use { it.readText() }
        val expected = TigerJson.decodeFromString<AssetBundleManifest>(rawManifest)

        val installedManifestFile = File(targetDir, MANIFEST_NAME)
        if (installedManifestFile.isFile) {
            val installed = runCatching {
                TigerJson.decodeFromString<AssetBundleManifest>(installedManifestFile.readText())
            }.getOrNull()

            if (installed != null &&
                installed.bundleStamp == expected.bundleStamp &&
                expected.files.all { entry ->
                    val f = File(targetDir, entry.name)
                    f.isFile && f.length() == entry.size
                }
            ) {
                return targetDir
            }
        }

        // Remove stale files no longer listed in the bundle manifest
        val expectedNames = expected.files.map { it.name }.toSet() + MANIFEST_NAME
        targetDir.walkBottomUp().forEach { existing ->
            if (existing == targetDir) return@forEach
            val rel = existing.relativeTo(targetDir).invariantSeparatorsPath
            if (existing.isFile && rel !in expectedNames) {
                existing.delete()
            } else if (existing.isDirectory && existing.list().isNullOrEmpty()) {
                existing.delete()
            }
        }

        val buffer = ByteArray(128 * 1024)
        for (entry in expected.files) {
            val dest = File(targetDir, entry.name)
            if (dest.isFile && dest.length() == entry.size) {
                continue
            }
            dest.parentFile?.mkdirs()
            val tmp = File(dest.parentFile ?: targetDir, "${dest.name}.tmp")
            assetManager.open("$ASSET_PREFIX/${entry.name}").use { input ->
                tmp.outputStream().use { output ->
                    while (true) {
                        val read = input.read(buffer)
                        if (read <= 0) break
                        output.write(buffer, 0, read)
                    }
                    output.fd.sync()
                }
            }
            if (dest.exists()) {
                dest.delete()
            }
            if (!tmp.renameTo(dest)) {
                tmp.copyTo(dest, overwrite = true)
                tmp.delete()
            }
        }

        installedManifestFile.writeText(rawManifest)
        return targetDir
    }
}
