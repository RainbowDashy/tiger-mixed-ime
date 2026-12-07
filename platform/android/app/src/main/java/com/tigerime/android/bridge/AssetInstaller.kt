package com.tigerime.android.bridge

import android.content.Context
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import java.io.File

@Serializable
private data class AssetFileEntry(val name: String, val size: Long, val stamp: String = "")

@Serializable
private data class AssetBundleManifest(
    @SerialName("bundle_stamp") val bundleStamp: String,
    val files: List<AssetFileEntry>,
)

object AssetInstaller {
    private const val ASSET_PREFIX = "engine"
    private const val MANIFEST_NAME = "manifest.json"
    private val installLock = Any()

    fun deviceEngineDir(context: Context): File =
        File(context.createDeviceProtectedStorageContext().noBackupFilesDir, "engine_data")

    fun ensureInstalled(context: Context): File = synchronized(installLock) {
        val targetDir = deviceEngineDir(context).apply { mkdirs() }
        val assetManager = context.assets
        val rawManifest = assetManager.open("$ASSET_PREFIX/$MANIFEST_NAME").bufferedReader().use { it.readText() }
        val expected = TigerJson.decodeFromString<AssetBundleManifest>(rawManifest)

        val installedManifestFile = File(targetDir, MANIFEST_NAME)
        val installed = if (installedManifestFile.isFile) {
            runCatching {
                TigerJson.decodeFromString<AssetBundleManifest>(installedManifestFile.readText())
            }.getOrNull()
        } else {
            null
        }
        val installedStamps = installed?.files?.associate { it.name to it.stamp }.orEmpty()
        if (installed?.bundleStamp == expected.bundleStamp &&
            expected.files.all { entry ->
                val dst = File(targetDir, entry.name)
                dst.isFile && dst.length() == entry.size && installedStamps[entry.name] == entry.stamp
            }
        ) {
            return targetDir
        }

        val expectedNames = expected.files.map { it.name }.toSet() + MANIFEST_NAME
        targetDir.walkBottomUp().forEach { existing ->
            if (existing == targetDir) return@forEach
            val rel = existing.relativeTo(targetDir).invariantSeparatorsPath
            if ((existing.isFile && rel !in expectedNames) || (existing.isDirectory && existing.list().isNullOrEmpty())) {
                existing.delete()
            }
        }

        val buffer = ByteArray(128 * 1024)
        for (entry in expected.files) {
            val dest = File(targetDir, entry.name)
            if (dest.isFile && dest.length() == entry.size && installedStamps[entry.name] == entry.stamp) continue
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
            if (dest.exists()) dest.delete()
            if (!tmp.renameTo(dest)) {
                tmp.copyTo(dest, overwrite = true)
                tmp.delete()
            }
        }

        installedManifestFile.writeText(rawManifest)
        targetDir
    }
}
