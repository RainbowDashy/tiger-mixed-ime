package com.windinput.ime.keyboard

import android.content.Context
import android.media.AudioAttributes
import android.os.Build
import android.os.SystemClock
import android.os.VibrationAttributes
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.provider.Settings
import androidx.annotation.RequiresApi
import com.windinput.ime.core.UserConfig
import android.view.HapticFeedbackConstants
import android.view.View
import kotlin.math.round

/**
 * 按键振动，强度可调（设置项 ui.android.haptic / haptic_strength）。
 *
 * 系统的 `performHapticFeedback(KEYBOARD_TAP)` 强度由厂商定死，不少机型偏重，调不了；
 * 这里自己调振动器，按机器能力从细到粗三档：
 * 1. 支持振动原语（API 30+）：`PRIMITIVE_CLICK` 按强度缩放——与系统按键振动同一种手感，只是更轻。
 * 2. 能调幅：短脉冲，幅度按强度换算。
 * 3. 都不能：只能缩短时长来变轻。
 *
 * 振动标明「触摸反馈」用途（[VibrationAttributes.USAGE_TOUCH]，旧系统用对应的 AudioAttributes）：
 * 系统据此套用「触摸振动」开关与勿扰规则——自己调振动器若不标用途，用户在系统里关了
 * 触摸振动，键盘照振，和系统键盘的表现对不上。
 */
/** 点击时先振一下再执行 [onClick]：面板、工具栏等非按键区的可点图标统一走这里，与按键同一套强度开关 */
fun View.setHapticClick(onClick: () -> Unit) {
    setOnClickListener {
        KeyHaptics.tap(it, KeyHaptics.FeedbackKind.TICK)
        onClick()
    }
}

object KeyHaptics {

    var enabled = true

    /** 强度 5–100（百分比） */
    var strength = DEFAULT_STRENGTH
        set(value) {
            field = value.coerceIn(MIN_STRENGTH, 100)
        }

    const val DEFAULT_STRENGTH = 30

    /** 与设置项 ui.android.haptic_strength 的 min 一致 */
    private const val MIN_STRENGTH = 5

    /** 高级选项（设置项 ui.android.haptic_*）。缺省值 = 此前的固定行为 */
    enum class Mode { AUTO, PRIMITIVE, AMPLITUDE, DURATION, SYSTEM }

    /** 触觉分级语义：按操作重量区分震感强度与原语。 */
    enum class FeedbackKind {
        /** 常规字母 / 数字 / 标点（1.0x 基准，优先 `PRIMITIVE_CLICK`） */
        TEXT_KEY,

        /** 空格 / 退格 / 回车首按（约 1.15x，更沉稳，支持时优先 `PRIMITIVE_LOW_TICK`） */
        ACTION_KEY,

        /** 退格连删步进 / 滑移光标刻度 / 工具栏与候选点击（约 0.6x，轻脆，优先 `PRIMITIVE_TICK`） */
        TICK,

        /** 移光标触底或触顶 / 单手拖宽到极值（约 0.45x，极轻边界提示） */
        BOUNDARY,
    }

    /** 整体手感风格（设置项 ui.android.haptic_style）。 */
    enum class HapticStyle(val id: String) {
        CRISP("crisp"),
        SOFT("soft"),
        SYSTEM("system");

        companion object {
            fun fromId(id: String?): HapticStyle =
                entries.firstOrNull { it.id == id } ?: CRISP
        }
    }

    var mode = Mode.AUTO
    var style: HapticStyle = HapticStyle.CRISP
    var primitive = "click"
    var pulseMs = DEFAULT_PULSE_MS
    var wakeMs = 0
    var useAlarmUsage = false
    var warmUpOnShow = false

    const val DEFAULT_PULSE_MS = 12

    private var vibrator: Vibrator? = null

    /** 振动器能力：init 时查一次，不在每次按键时跨 binder 问 */
    private var hasPrimitives = false
    private var hasPrimitiveTick = false
    private var hasPrimitiveLowTick = false
    private var hasPrimitiveThud = false
    private var hasAmplitude = false
    private var capabilities = "未初始化"

    /** 从键盘配置读高级选项。每次弹出键盘调用，改设置后下次弹出生效 */
    fun configure(config: UserConfig) {
        enabled = config.getBoolean("ui.android.haptic", true)
        strength = config.getInt("ui.android.haptic_strength", DEFAULT_STRENGTH)
        mode = parseMode(config.getString("ui.android.haptic_mode", "auto"))
        style = HapticStyle.fromId(config.getString("ui.android.haptic_style", HapticStyle.CRISP.id))
        primitive = config.getString("ui.android.haptic_primitive", "click")
        pulseMs = config.getInt("ui.android.haptic_pulse_ms", DEFAULT_PULSE_MS).coerceIn(1, 100)
        wakeMs = config.getInt("ui.android.haptic_wake_ms", 0).coerceIn(0, 50)
        useAlarmUsage = config.getString("ui.android.haptic_usage", "touch") == "alarm"
        warmUpOnShow = config.getBoolean("ui.android.haptic_warmup", false)
    }

    private fun parseMode(value: String): Mode = when (value) {
        "primitive" -> Mode.PRIMITIVE
        "amplitude" -> Mode.AMPLITUDE
        "duration" -> Mode.DURATION
        "system" -> Mode.SYSTEM
        else -> Mode.AUTO
    }

    /** 选了 [modeValue]（设置里的值）时本机实际走哪一档；需先 [init] */
    fun routeFor(modeValue: String): Route =
        resolveRoute(parseMode(modeValue), vibrator != null, hasPrimitives, hasAmplitude, style)

    /** 设置项 [key] 在选了 [modeValue] 时有没有用：设置页据此隐藏无效参数 */
    fun paramApplies(key: String, modeValue: String): Boolean =
        paramApplies(key, routeFor(modeValue), hasAmplitude)

    /** 各参数只在实际档位用得上：强度/前导/类别对三种振动档都有效；原语类型只对原语，脉冲时长只对调幅 */
    internal fun paramApplies(key: String, route: Route, amplitude: Boolean): Boolean = when (key) {
        "ui.android.haptic_primitive" -> route == Route.PRIMITIVE
        "ui.android.haptic_pulse_ms" -> route == Route.AMPLITUDE
        "ui.android.haptic_warmup" -> route != Route.SYSTEM && amplitude
        "ui.android.haptic_strength", "ui.android.haptic_wake_ms", "ui.android.haptic_usage" -> route != Route.SYSTEM
        else -> true
    }

    fun routeLabel(route: Route): String = when (route) {
        Route.PRIMITIVE -> "振动原语"
        Route.AMPLITUDE -> "调幅脉冲"
        Route.DURATION -> "调时长"
        Route.SYSTEM -> "系统反馈"
    }

    fun init(context: Context) {
        if (vibrator != null) return
        appContext = context.applicationContext
        val v = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            context.getSystemService(VibratorManager::class.java)?.defaultVibrator
        } else {
            @Suppress("DEPRECATION")
            context.getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator
        }?.takeIf { it.hasVibrator() }
        if (v == null) {
            capabilities = "拿不到振动器（无马达或服务不可用），走系统按键反馈"
            return
        }
        vibrator = v
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            hasPrimitives = v.areAllPrimitivesSupported(VibrationEffect.Composition.PRIMITIVE_CLICK)
            hasPrimitiveTick = v.areAllPrimitivesSupported(VibrationEffect.Composition.PRIMITIVE_TICK)
        } else {
            hasPrimitives = false
            hasPrimitiveTick = false
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            hasPrimitiveLowTick = v.areAllPrimitivesSupported(VibrationEffect.Composition.PRIMITIVE_LOW_TICK)
            hasPrimitiveThud = v.areAllPrimitivesSupported(VibrationEffect.Composition.PRIMITIVE_THUD)
        } else {
            hasPrimitiveLowTick = false
            hasPrimitiveThud = false
        }
        hasAmplitude = v.hasAmplitudeControl()
        capabilities = "原语 CLICK ${if (hasPrimitives) "支持" else "不支持"}" +
            (if (hasPrimitives) "（时长 ${primitiveDuration(v)}ms）" else "") +
            "；调幅 ${if (hasAmplitude) "支持" else "不支持"}"
    }

    private var appContext: Context? = null

    /** 设置页改了振动项后：重读配置并按新设置振一下（设置与键盘同进程，直接复用） */
    fun preview(context: Context, view: View) {
        val app = context.applicationContext as? com.windinput.ime.WindInputApp ?: return
        init(context)
        configure(UserConfig(app.dataDirs.keyboardConfigFile))
        tap(view)
    }

    /** 键盘弹出时给马达一次极轻的预热，缓解闲置后首次振动被吞（默认关，见 [warmUpOnShow]） */
    fun warmUp() {
        val v = vibrator ?: return
        if (!enabled || !warmUpOnShow || !hasAmplitude || mode == Mode.SYSTEM || style == HapticStyle.SYSTEM) return
        vibrate(v, VibrationEffect.createOneShot(1, 1))
    }

    /** 按键按下的一下。[view] 在拿不到振动器、选了「系统反馈」或风格为 [HapticStyle.SYSTEM] 时走系统反馈 */
    fun tap(view: View, kind: FeedbackKind = FeedbackKind.TEXT_KEY) {
        if (!enabled) return
        val v = vibrator
        val route = resolveRoute(mode, v != null, hasPrimitives, hasAmplitude, style)
        val t0 = System.nanoTime()
        if (v == null || route == Route.SYSTEM) {
            view.performHapticFeedback(hapticConstantFor(kind))
        } else {
            vibrate(v, effect(route, kind))
        }
        record(route, t0)
    }

    private fun hapticConstantFor(kind: FeedbackKind): Int = when (kind) {
        FeedbackKind.TEXT_KEY, FeedbackKind.ACTION_KEY -> HapticFeedbackConstants.KEYBOARD_TAP
        FeedbackKind.TICK, FeedbackKind.BOUNDARY -> HapticFeedbackConstants.CLOCK_TICK
    }

    private fun vibrate(v: Vibrator, effect: VibrationEffect) {
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                val usage = if (useAlarmUsage) VibrationAttributes.USAGE_ALARM else VibrationAttributes.USAGE_TOUCH
                v.vibrate(effect, VibrationAttributes.createForUsage(usage))
            } else {
                @Suppress("DEPRECATION")
                v.vibrate(effect, if (useAlarmUsage) ALARM_AUDIO_ATTRS else TOUCH_AUDIO_ATTRS)
            }
        } catch (e: RuntimeException) {
            errors++
            lastError = "${e.javaClass.simpleName}: ${e.message}"
        }
    }

    /**
     * API 33 以前标用途的办法：AudioAttributes 的 SONIFICATION（系统按触摸反馈对待）。
     * 懒构造：对象初始化时就建的话，JVM 单测里 Android 桩类一碰就抛，整个对象都用不了
     */
    private val TOUCH_AUDIO_ATTRS: AudioAttributes by lazy {
        AudioAttributes.Builder()
            .setUsage(AudioAttributes.USAGE_ASSISTANCE_SONIFICATION)
            .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
            .build()
    }

    private val ALARM_AUDIO_ATTRS: AudioAttributes by lazy {
        AudioAttributes.Builder()
            .setUsage(AudioAttributes.USAGE_ALARM)
            .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
            .build()
    }

    enum class Route { PRIMITIVE, AMPLITUDE, DURATION, SYSTEM }

    /** 选了的模式 + 机器能力 + 风格 → 实际走哪一档；选的档机器不支持时降到下一档（自动 = 从细到粗） */
    internal fun resolveRoute(
        mode: Mode,
        hasVibrator: Boolean,
        primitives: Boolean,
        amplitude: Boolean,
        style: HapticStyle = HapticStyle.CRISP,
    ): Route {
        if (!hasVibrator || mode == Mode.SYSTEM || style == HapticStyle.SYSTEM) return Route.SYSTEM
        return when (mode) {
            Mode.DURATION -> Route.DURATION
            Mode.AMPLITUDE -> if (amplitude) Route.AMPLITUDE else Route.DURATION
            Mode.PRIMITIVE, Mode.AUTO -> when {
                primitives -> Route.PRIMITIVE
                amplitude -> Route.AMPLITUDE
                else -> Route.DURATION
            }
            Mode.SYSTEM -> Route.SYSTEM
        }
    }

    private fun effect(route: Route, kind: FeedbackKind): VibrationEffect {
        if (route == Route.PRIMITIVE && Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            return primitiveEffect(kind)
        }
        val wake = wakeMs.toLong()
        return if (route == Route.AMPLITUDE || (route == Route.PRIMITIVE && hasAmplitude)) {
            val amp = amplitudeFor(strength, kind, style)
            val dur = pulseDurationFor(pulseMs, kind, style)
            if (wake > 0) {
                VibrationEffect.createWaveform(longArrayOf(wake, dur), intArrayOf(0, amp), -1)
            } else {
                VibrationEffect.createOneShot(dur, amp)
            }
        } else {
            val ms = durationFor(strength, kind, style)
            if (wake > 0) {
                VibrationEffect.createWaveform(
                    longArrayOf(wake, ms), intArrayOf(0, VibrationEffect.DEFAULT_AMPLITUDE), -1,
                )
            } else {
                VibrationEffect.createOneShot(ms, VibrationEffect.DEFAULT_AMPLITUDE)
            }
        }
    }

    @RequiresApi(Build.VERSION_CODES.R)
    private fun primitiveEffect(kind: FeedbackKind): VibrationEffect {
        val id = primitiveId(preferredPrimitiveName(kind, primitive))
        // 选的原语机器不支持就退回 CLICK（基于 init 缓存，避免每键跨 Binder 查询）
        val usable = if (isPrimitiveSupported(id)) id else VibrationEffect.Composition.PRIMITIVE_CLICK
        val scale = effectiveStrength(strength, kind, style) / 100f
        return VibrationEffect.startComposition()
            .addPrimitive(usable, scale, wakeMs)
            .compose()
    }

    private fun isPrimitiveSupported(id: Int): Boolean = when {
        Build.VERSION.SDK_INT >= Build.VERSION_CODES.R && id == VibrationEffect.Composition.PRIMITIVE_CLICK ->
            hasPrimitives
        Build.VERSION.SDK_INT >= Build.VERSION_CODES.R && id == VibrationEffect.Composition.PRIMITIVE_TICK ->
            hasPrimitiveTick
        Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && id == VibrationEffect.Composition.PRIMITIVE_LOW_TICK ->
            hasPrimitiveLowTick
        Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && id == VibrationEffect.Composition.PRIMITIVE_THUD ->
            hasPrimitiveThud
        else -> false
    }

    @RequiresApi(Build.VERSION_CODES.R)
    private fun primitiveId(name: String): Int = when (name) {
        "tick" -> VibrationEffect.Composition.PRIMITIVE_TICK
        "low_tick" -> if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            VibrationEffect.Composition.PRIMITIVE_LOW_TICK
        } else {
            VibrationEffect.Composition.PRIMITIVE_CLICK
        }
        "thud" -> if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            VibrationEffect.Composition.PRIMITIVE_THUD
        } else {
            VibrationEffect.Composition.PRIMITIVE_CLICK
        }
        else -> VibrationEffect.Composition.PRIMITIVE_CLICK
    }

    private fun primitiveDuration(v: Vibrator): String =
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            runCatching { v.getPrimitiveDurations(VibrationEffect.Composition.PRIMITIVE_CLICK).firstOrNull() }
                .getOrNull()?.toString() ?: "?"
        } else {
            "?"
        }

    /** 各反馈类别的强度缩放系数（纯 JVM 可测） */
    internal fun kindScale(kind: FeedbackKind): Float = when (kind) {
        FeedbackKind.TEXT_KEY -> 1.0f
        FeedbackKind.ACTION_KEY -> 1.15f
        FeedbackKind.TICK -> 0.6f
        FeedbackKind.BOUNDARY -> 0.45f
    }

    /** 手感风格的强度缩放系数（纯 JVM 可测） */
    internal fun styleScale(style: HapticStyle): Float = when (style) {
        HapticStyle.CRISP -> 1.0f
        HapticStyle.SOFT -> 0.75f
        HapticStyle.SYSTEM -> 1.0f
    }

    /** 按反馈类别与风格计算最终有效强度（1..100，纯 JVM 可测） */
    internal fun effectiveStrength(
        baseStrength: Int,
        kind: FeedbackKind = FeedbackKind.TEXT_KEY,
        style: HapticStyle = HapticStyle.CRISP,
    ): Int = round(baseStrength.coerceIn(1, 100) * kindScale(kind) * styleScale(style))
        .toInt()
        .coerceIn(1, 100)

    /** 按反馈类别与风格计算调幅脉冲时长（ms，1..100，纯 JVM 可测）；SOFT 略拉长以降低尖锐度 */
    internal fun pulseDurationFor(
        basePulseMs: Int,
        kind: FeedbackKind = FeedbackKind.TEXT_KEY,
        style: HapticStyle = HapticStyle.CRISP,
    ): Long {
        val kindFactor = when (kind) {
            FeedbackKind.TEXT_KEY -> 1.0f
            FeedbackKind.ACTION_KEY -> 1.2f
            FeedbackKind.TICK -> 0.7f
            FeedbackKind.BOUNDARY -> 0.55f
        }
        val styleFactor = if (style == HapticStyle.SOFT) 1.15f else 1.0f
        return round(basePulseMs.coerceIn(1, 100) * kindFactor * styleFactor)
            .toLong()
            .coerceIn(1L, 100L)
    }

    /** 按反馈类别解析首选振动原语名（纯 JVM 可测） */
    internal fun preferredPrimitiveName(
        kind: FeedbackKind,
        configuredPrimitive: String = "click",
    ): String = when (kind) {
        FeedbackKind.TEXT_KEY -> configuredPrimitive
        FeedbackKind.ACTION_KEY -> "low_tick"
        FeedbackKind.TICK -> "tick"
        FeedbackKind.BOUNDARY -> "tick"
    }

    /** 强度 → 幅度 1..255 */
    fun amplitudeFor(strength: Int): Int = (strength.coerceIn(1, 100) * 255 / 100).coerceIn(1, 255)

    /** 按反馈类别与风格计算幅度 1..255（纯 JVM 可测） */
    internal fun amplitudeFor(
        strength: Int,
        kind: FeedbackKind,
        style: HapticStyle = HapticStyle.CRISP,
    ): Int = amplitudeFor(effectiveStrength(strength, kind, style))

    /** 不能调幅时强度 → 时长：4ms（几乎只是一下颤）到 20ms */
    fun durationFor(strength: Int): Long = 4L + strength.coerceIn(1, 100) * 16L / 100

    /** 按反馈类别与风格计算无调幅时长（ms，纯 JVM 可测） */
    internal fun durationFor(
        strength: Int,
        kind: FeedbackKind,
        style: HapticStyle = HapticStyle.CRISP,
    ): Long = durationFor(effectiveStrength(strength, kind, style))

    // ── 诊断：最近若干次按键的间隔与调用耗时，用来看「首键不振」是否跟闲置间隔有关 ──

    private class Tap(val atMs: Long, val gapMs: Long, val route: Route, val callUs: Long)

    private val recent = ArrayDeque<Tap>()
    private var taps = 0
    private var errors = 0
    private var lastError: String? = null
    private var lastTapAt = 0L

    private fun record(route: Route, startNanos: Long) {
        val now = SystemClock.elapsedRealtime()
        val gap = if (lastTapAt == 0L) -1L else now - lastTapAt
        lastTapAt = now
        taps++
        synchronized(recent) {
            recent.addLast(Tap(now, gap, route, (System.nanoTime() - startNanos) / 1000))
            while (recent.size > RECENT_MAX) recent.removeFirst()
        }
    }

    private const val RECENT_MAX = 30

    /** 诊断段文本：能力、当前配置、系统触摸振动设置、最近按键。不含任何输入内容 */
    fun diagnostics(): String = buildString {
        appendLine("振动器：$capabilities")
        appendLine(
            "配置：开关=$enabled 强度=$strength% 风格=${style.id} 模式=$mode 原语=$primitive 脉冲=${pulseMs}ms " +
                "唤醒前导=${wakeMs}ms 用途=${if (useAlarmUsage) "闹钟" else "触摸"} 弹出预热=$warmUpOnShow",
        )
        appendLine("实际档位：${resolveRoute(mode, vibrator != null, hasPrimitives, hasAmplitude, style)}")
        appendLine("系统设置：${systemSettings()}")
        appendLine("累计按键 $taps 次，振动调用异常 $errors 次${lastError?.let { "（最近：$it）" } ?: ""}")
        val snapshot = synchronized(recent) { recent.toList() }
        if (snapshot.isNotEmpty()) {
            appendLine("最近 ${snapshot.size} 次（距上一键 / 调用耗时 / 档位；距上一键 -1 = 本次运行首键）：")
            val base = snapshot.last().atMs
            for (t in snapshot) appendLine("  ${t.atMs - base}ms  间隔 ${t.gapMs}ms  耗时 ${t.callUs}µs  ${t.route}")
        }
    }

    /** 系统里和触摸振动有关的开关/强度（0 关 1 低 2 中 3 高；读不到 -1），各厂商键名可能不同，读不到不是错 */
    private fun systemSettings(): String {
        val cr = appContext?.contentResolver ?: return "（未初始化）"
        fun v(key: String) = runCatching { Settings.System.getInt(cr, key, -1) }.getOrDefault(-1)
        return "触摸反馈开关=${v(Settings.System.HAPTIC_FEEDBACK_ENABLED)} " +
            "触摸振动强度=${v("haptic_feedback_intensity")} 闹钟振动强度=${v("alarm_vibration_intensity")} " +
            "媒体振动强度=${v("media_vibration_intensity")} 省电模式=${powerSave()}"
    }

    private fun powerSave(): Boolean =
        (appContext?.getSystemService(Context.POWER_SERVICE) as? android.os.PowerManager)?.isPowerSaveMode ?: false
}
