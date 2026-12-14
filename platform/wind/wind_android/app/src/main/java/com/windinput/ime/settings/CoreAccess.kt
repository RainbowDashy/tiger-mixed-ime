// Modified 2026-12-14 for tiger-mixed-ime: uses dirs.userDir for persistent Tiger user data.

package com.windinput.ime.settings

import android.content.Context
import android.util.Log
import com.windinput.ime.WindInputApp
import com.windinput.ime.core.AssetsInstaller
import com.windinput.ime.core.ImeSession
import com.windinput.ime.core.RustCoreLoader
import com.windinput.ime.core.RustSession

object CoreAccess {

    private const val TAG = "CoreAccess"

    fun obtain(context: Context): ImeSession? {
        if (!RustCoreLoader.available) {
            Log.w(TAG, "无可用核心库，方案设置不可用")
            return null
        }
        val dirs = (context.applicationContext as WindInputApp).dataDirs
        return try {
            AssetsInstaller(context.applicationContext, dirs).installIfNeeded()
            RustSession.getOrCreate(dirs.dataDir, dirs.unlockedUserDir, dirs.localRoot)
        } catch (e: Throwable) {
            Log.e(TAG, "核心取用失败", e)
            null
        }
    }

    fun obtainCore(context: Context): uniffi.wind_android.WindCore? =
        (obtain(context) as? RustSession)?.core
}
