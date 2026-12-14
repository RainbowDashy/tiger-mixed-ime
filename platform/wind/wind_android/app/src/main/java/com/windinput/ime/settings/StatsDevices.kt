// Modified 2026-12-14 for tiger-mixed-ime: local-only device statistics (offline, no sync roster).

package com.windinput.ime.settings

internal data class StatsDeviceOption(val value: String, val label: String)

internal const val STATS_DEVICE_ALL = "all"
internal const val STATS_DEVICE_SELF = "self"

internal fun statsDeviceOptions(ids: List<String>): List<StatsDeviceOption> {
    if (ids.isEmpty()) return emptyList()
    val peers = ids.map { id -> StatsDeviceOption(id, id) }
        .sortedWith(compareBy<StatsDeviceOption> { it.label }.thenBy { it.value })
    return listOf(
        StatsDeviceOption(STATS_DEVICE_ALL, "全部设备"),
        StatsDeviceOption(STATS_DEVICE_SELF, "本机"),
    ) + peers
}

internal fun statsDeviceOrAll(current: String, options: List<StatsDeviceOption>): String =
    if (options.any { it.value == current }) current else STATS_DEVICE_ALL
