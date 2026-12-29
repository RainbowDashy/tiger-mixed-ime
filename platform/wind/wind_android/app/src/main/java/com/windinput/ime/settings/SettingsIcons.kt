package com.windinput.ime.settings

import androidx.compose.ui.graphics.vector.ImageVector
import top.yukonga.miuix.kmp.icon.MiuixIcons
import top.yukonga.miuix.kmp.icon.extended.Add
import top.yukonga.miuix.kmp.icon.extended.Backup
import top.yukonga.miuix.kmp.icon.extended.Delete
import top.yukonga.miuix.kmp.icon.extended.GridView
import top.yukonga.miuix.kmp.icon.extended.Import
import top.yukonga.miuix.kmp.icon.extended.Info
import top.yukonga.miuix.kmp.icon.extended.Layers
import top.yukonga.miuix.kmp.icon.extended.Lock
import top.yukonga.miuix.kmp.icon.extended.Messages
import top.yukonga.miuix.kmp.icon.extended.Notes
import top.yukonga.miuix.kmp.icon.extended.Ok
import top.yukonga.miuix.kmp.icon.extended.Refresh
import top.yukonga.miuix.kmp.icon.extended.Replace
import top.yukonga.miuix.kmp.icon.extended.Settings
import top.yukonga.miuix.kmp.icon.extended.Share
import top.yukonga.miuix.kmp.icon.extended.Tune
import top.yukonga.miuix.kmp.icon.extended.Unlock

/** 设置页图标：只用 miuix-icons 自带的一套线性矢量图标。 */
object SettingsIcons {
    val enable: ImageVector get() = MiuixIcons.Unlock
    val enabled: ImageVector get() = MiuixIcons.Ok
    val switchIme: ImageVector get() = MiuixIcons.Replace
    val schema: ImageVector get() = MiuixIcons.Layers
    val engine: ImageVector get() = MiuixIcons.Tune
    val keyboard: ImageVector get() = MiuixIcons.GridView
    val dict: ImageVector get() = MiuixIcons.Notes
    val about: ImageVector get() = MiuixIcons.Info
    val words: ImageVector get() = MiuixIcons.Notes
    val addWord: ImageVector get() = MiuixIcons.Add
    val phrases: ImageVector get() = MiuixIcons.Messages
    val clear: ImageVector get() = MiuixIcons.Delete
    val backup: ImageVector get() = MiuixIcons.Backup
    val import: ImageVector get() = MiuixIcons.Import
    val licenses: ImageVector get() = MiuixIcons.Share
    val privacy: ImageVector get() = MiuixIcons.Lock
    val reset: ImageVector get() = MiuixIcons.Refresh
    val settings: ImageVector get() = MiuixIcons.Settings
}
