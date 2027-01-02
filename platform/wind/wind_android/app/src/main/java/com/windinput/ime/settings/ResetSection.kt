package com.windinput.ime.settings

import android.util.Log
import android.widget.Toast
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import com.windinput.ime.WindInputApp
import com.windinput.ime.core.DataDirs
import com.windinput.ime.core.UserConfig
import com.windinput.ime.keyboard.TouchCentroidCalibrator
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import top.yukonga.miuix.kmp.basic.Card
import uniffi.wind_android.EngineCommand

private enum class ResetTier(val title: String, val summary: String) {
    KEYBOARD("恢复键盘设置", "键盘高度、深浅色、蜂巢布局、手势、振动与按键音、工具栏等键盘侧设置回到出厂值"),
    ENGINE("恢复引擎设置", "虎码解码、标点、简繁、补码、候选数与束宽回到出厂值；方案、词包与个人习惯不动"),
}

@Composable
internal fun ResetSection(onResetDone: () -> Unit) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var confirming by remember { mutableStateOf<ResetTier?>(null) }

    confirming?.let { tier ->
        ConfirmDialog(
            title = tier.title,
            text = "${tier.summary}。个人词库不受影响。",
            confirmText = "恢复",
            onConfirm = {
                confirming = null
                scope.launch {
                    val message = runReset(context, tier)
                    onResetDone()
                    Toast.makeText(context, message, Toast.LENGTH_SHORT).show()
                }
            },
            onDismiss = { confirming = null },
        )
    }

    SectionTitle("恢复默认")
    Card(modifier = Modifier.fillMaxWidth()) {
        for (tier in ResetTier.entries) {
            NavRow(tier.title, tier.summary, icon = SettingsIcons.reset) { confirming = tier }
        }
    }
}

private suspend fun runReset(context: android.content.Context, tier: ResetTier): String = try {
    val dirs = (context.applicationContext as WindInputApp).dataDirs
    when (tier) {
        ResetTier.KEYBOARD -> {
            val (n, hadCalib) = withContext(Dispatchers.IO) {
                val count = SettingsReset.resetKeyboard(UserConfig(dirs.keyboardConfigFile))
                val prefs = DataDirs.deviceProtectedPrefs(context, TouchCentroidCalibrator.PREFS_NAME)
                prefs.contains(TouchCentroidCalibrator.PREFS_RESET_EPOCH_KEY)
                // 放在同一个 IO 块末尾切到 Main.immediate + NonCancellable：
                // 即使离场取消恰好发生在 resetKeyboard 执行期间，也能保证清理 calibPrefs 并递增 epoch，不留半重置态。
                val had = withContext(Dispatchers.Main.immediate + NonCancellable) {
                    val h = !prefs.getString(TouchCentroidCalibrator.PREFS_DATA_KEY, null).isNullOrEmpty()
                    val nextEpoch = prefs.getLong(TouchCentroidCalibrator.PREFS_RESET_EPOCH_KEY, 0L) + 1L
                    prefs.edit()
                        .remove(TouchCentroidCalibrator.PREFS_DATA_KEY)
                        .putLong(TouchCentroidCalibrator.PREFS_RESET_EPOCH_KEY, nextEpoch)
                        .apply()
                    h
                }
                count to had
            }
            currentCoroutineContext().ensureActive()
            val total = n + if (hadCalib) 1 else 0
            if (total == 0) "键盘设置已是出厂值" else "已恢复 $total 项键盘设置，下次弹出键盘时生效"
        }
        ResetTier.ENGINE -> withContext(Dispatchers.IO) {
            val core = CoreAccess.obtainCore(context)
            val n = if (core != null) {
                val cur = runCatching { ConfigSnapshot.flatten(core.configSnapshot()) }.getOrDefault(emptyMap())
                val def = runCatching { ConfigSnapshot.flatten(core.configDefaults()) }.getOrDefault(emptyMap())
                val diffCount = def.count { (k, v) -> k != "tiger.input_scheme" && k in cur && cur[k] != v }
                core.resetSchemaSettings("tiger")
                val prefsReset = dirs.mobilePrefsFile.isFile && dirs.mobilePrefsFile.delete()
                core.runCommand(EngineCommand.ReloadConfig)
                if (diffCount > 0) diffCount else if (prefsReset) 1 else 0
            } else {
                var count = SettingsReset.resetEngine(dirs.engineConfigFile)
                if (dirs.mobilePrefsFile.isFile && dirs.mobilePrefsFile.delete()) count++
                count
            }
            if (n == 0) "引擎设置已是出厂值" else "已恢复 $n 项引擎设置"
        }
    }
} catch (e: kotlinx.coroutines.CancellationException) {
    throw e
} catch (e: Exception) {
    Log.w("ResetSection", "恢复默认设置失败：$tier", e)
    "恢复失败：${e.message ?: e}"
}
