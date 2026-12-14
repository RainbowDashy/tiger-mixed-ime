// Modified 2026-12-14 for tiger-mixed-ime: removed network sync & SyncHub initialization for 100% offline APK.

package com.windinput.ime

import android.app.Application
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.ApplicationInfo
import android.os.Build
import android.os.StrictMode
import android.util.Log
import com.windinput.ime.core.AssetsInstaller
import com.windinput.ime.core.CrashLog
import com.windinput.ime.core.DataDirs
import com.windinput.ime.core.LegacyUserDataMigration
import com.windinput.ime.core.MobileDirMigration
import com.windinput.ime.core.RustCoreLoader
import com.windinput.ime.core.RustSession
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.concurrent.thread

class WindInputApp : Application() {

    private companion object {
        const val TAG = "WindInputApp"
    }

    lateinit var dataDirs: DataDirs
        private set

    private val ceMigrated = AtomicBoolean(false)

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
        dataDirs = DataDirs(this)
        dataDirs.ensureCreated()
        if (dataDirs.isUnlocked) {
            runCeMigrationsOnce()
        } else {
            registerUnlockReceiver()
        }
        thread(name = "assets-install") {
            runCatching {
                AssetsInstaller(this, dataDirs).installIfNeeded()
            }.onFailure { e ->
                Log.w(TAG, "background assets install failed (will retry on session init)", e)
            }
        }
        thread(name = "core-preload") {
            runCatching { RustCoreLoader.available }
        }
    }

    internal fun onUserUnlockedAsync() {
        thread(name = "user-unlock-mount") {
            runCatching {
                runCeMigrationsOnce()
                dataDirs.unlockedUserDir?.let { userDir ->
                    RustSession.mountUserDirIfInitialized(userDir)
                }
            }.onFailure { e ->
                Log.e(TAG, "post-unlock user storage mount failed", e)
            }
        }
    }

    private fun runCeMigrationsOnce() {
        if (!dataDirs.isUnlocked || !ceMigrated.compareAndSet(false, true)) return
        runCatching {
            val userRoot = dataDirs.userRoot
            LegacyUserDataMigration.run(filesDir, userRoot)
            MobileDirMigration.run(userRoot)
            dataDirs.ensureCreated()
        }.onFailure { e ->
            ceMigrated.set(false)
            Log.w(TAG, "CE user data migration failed", e)
        }
    }

    private fun registerUnlockReceiver() {
        val receiver = object : BroadcastReceiver() {
            override fun onReceive(context: Context, intent: Intent) {
                if (intent.action != Intent.ACTION_USER_UNLOCKED) return
                runCatching { unregisterReceiver(this) }
                onUserUnlockedAsync()
            }
        }
        val filter = IntentFilter(Intent.ACTION_USER_UNLOCKED)
        if (Build.VERSION.SDK_INT >= 33) {
            registerReceiver(receiver, filter, Context.RECEIVER_NOT_EXPORTED)
        } else {
            @Suppress("UnspecifiedRegisterReceiverFlag")
            registerReceiver(receiver, filter)
        }
    }
}
