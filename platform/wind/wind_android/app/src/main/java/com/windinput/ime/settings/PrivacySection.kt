// Modified 2026-12-14 for tiger-mixed-ime: 100% offline privacy policy (zero network permissions).

package com.windinput.ime.settings

import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import top.yukonga.miuix.kmp.basic.Card
import top.yukonga.miuix.kmp.basic.Text
import top.yukonga.miuix.kmp.theme.MiuixTheme

internal fun privacyPolicy(): List<Pair<String, String>> = listOf(
    "100% 离线运行" to
        "虎码整句输入法（Tiger Mixed IME Android）完全离线运行，不申请任何网络权限（无 INTERNET、无局域网扫描、无前台传输服务）。" +
        "所有虎码解码、5-gram 语言模型与 Stage-2 神经重排推理均在设备本地完成，不上传任何输入内容、不联网检查更新、不含统计或广告。",
    "权限用途" to
        "· 振动（VIBRATE）：按键触觉反馈（强度可在设置里调整或关闭）\n" +
        "· 输入法服务（BIND_INPUT_METHOD）：Android 系统输入法框架所需的绑定权限\n" +
        "本应用不申请网络、存储、通讯录、麦克风或位置权限。",
    "数据只存本地" to
        "个人习惯学习（user_habits.db）、解码配置（config.json）、本地剪贴板历史、键盘设置与崩溃栈均只保存在本机应用目录中。" +
        "在密码框或无痕模式下，引擎自动暂停个人习惯学习，不记录词频或输入历史。",
    "开源许可" to
        "本应用基于 WindInputAndroid（MPL-2.0）开源前端壳二次开发，后端由纯 Rust 的 tiger-mixed-ime（tiger-core）驱动。",
)

@Composable
internal fun PrivacySection() {
    for ((title, body) in privacyPolicy()) {
        SectionTitle(title)
        Card(modifier = Modifier.fillMaxWidth()) {
            Text(
                text = body,
                modifier = Modifier.padding(16.dp),
                fontSize = 14.sp,
                lineHeight = 22.sp,
                color = MiuixTheme.colorScheme.onSurfaceVariantSummary,
            )
        }
    }
}
