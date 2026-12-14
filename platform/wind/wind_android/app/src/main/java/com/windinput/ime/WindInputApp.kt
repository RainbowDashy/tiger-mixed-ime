// Modified 2026-12-14 for tiger-mixed-ime: removed network sync & SyncHub initialization for 100% offline APK.

package com.windinput.ime

import android.app.Application
import android.content.pm.ApplicationInfo
import android.os.StrictMode
import com.windinput.ime.core.AssetsInstaller
import com.windinput.ime.core.CrashLog
import com.windinput.ime.core.DataDirs
import com.windinput.ime.core.LegacyUserDataMigration
import com.windinput.ime.core.MobileDirMigration
import com.windinput.ime.core.RustCoreLoader
import kotlin.concurrent.thread

class WindInputApp : Application() {

    lateinit var dataDirs: DataDirs
        private set

    override fun onCreate() {
        super.onCreate()
        CrashLog.install(this)
        if (applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE != 0) {
            StrictMode.setThreadPolicy(
                StrictMode.ThreadPolicy.Builder().detectDiskReads().detectDiskWrites().penaltyLog().build(),
            )
        }
        com.windinput.ime.settings.Diagnostics.registerExtraSection("触摸丢键统计") {
            val k = com.windinput.ime.core.KeyDropStats.global
            buildString {
                appendLine(k.summary())
                val fmt = java.text.SimpleDateFormat("HH:mm:ss.SSS", java.util.Locale.US)
                for (e in k.recent()) {
                    appendLine("${fmt.format(java.util.Date(e.timeMs))} ${e.reason}${e.detail?.let { " $it" } ?: ""}")
                }
            }.trimEnd()
        }
        com.windinput.ime.settings.Diagnostics.registerExtraSection("按键振动") {
            com.windinput.ime.keyboard.KeyHaptics.diagnostics()
        }
        dataDirs = DataDirs(this).also {
            LegacyUserDataMigration.run(filesDir, it.userRoot)
            MobileDirMigration.run(it.userRoot)
            it.ensureCreated()
        }
        thread(name = "assets-install") {
            AssetsInstaller(this, dataDirs).installIfNeeded()
        }
        thread(name = "core-preload") { RustCoreLoader.available }
    }
}
