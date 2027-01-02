package com.windinput.ime.keyboard

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.CornerPathEffect
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.view.MotionEvent
import android.view.VelocityTracker
import android.view.View
import android.widget.OverScroller
import com.windinput.ime.core.KeyDropStats
import com.windinput.ime.panels.PanelScaffold
import com.windinput.ime.swipe.GlideGeometry
import com.windinput.ime.swipe.GlideShiftMode
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.hypot

/**
 * 软键盘主视图：自定义 View + Canvas 绘制（渲染路线见 docs/architecture.md §3.6）。
 *
 * 手势体系（对齐 fcitx5 KeyDef.Behavior 声明式模型）：
 * 点按 / 长按气泡（横移选择）/ 长按重复（退格）/ 上滑副字符 / 按键预览。
 * 占位阶段：内置配色常量；正式版配色来自 wind-theme 求值后的调色板（键盘域节点）。
 */
class KeyboardView(context: Context) : View(context) {

    private companion object {
        const val TAG = "WindKeyboard"

        /** 按下高亮的最小可见时长；约 4 帧，短于此人眼捕捉不到 */
        const val MIN_HIGHLIGHT_MS = 70L

        /** 左列各格的无障碍节点 id 起点（键的 id 是键位下标，远小于它） */
        const val SIDE_A11Y_BASE = 10_000

        /** 英文滑行轨迹点上限、实时预览节流间隔与拖尾保留/淡出时长 */
        const val GLIDE_MAX_POINTS = 1024
        const val GLIDE_PREVIEW_INTERVAL_MS = 70L
        const val GLIDE_TRAIL_WINDOW_MS = 260L
        const val GLIDE_TRAIL_FADE_MS = 140L
    }

    interface Listener {
        fun onKeyAction(action: KeyAction, shifted: Boolean)

        /** 空格滑动移光标：delta 为有符号步数（右正左负） */
        fun onCursorMove(delta: Int)

        /** 退格左滑扩选：选中光标前 count 个字符（实时更新） */
        fun onBackspaceSelect(count: Int)

        /** 退格滑动抬手：删除当前选区 */
        fun onBackspaceSwipeDelete()

        /** 退格上滑过阈值、正上方抬手：删光标前的全部（有编码清编码；光标后的内容保留） */
        fun onBackspaceDeleteBeforeCursor()

        /** 退格上滑后左移过阈值抬手：清空（有编码清编码，否则清空整个输入框） */
        fun onBackspaceClearAll()

        /** 退格下滑过阈值抬手：恢复刚删的内容 */
        fun onBackspaceRestore() = Unit

        /** 有没有可恢复的删除；没有时退格下滑不进恢复（照旧是单击 / 连删） */
        fun canRestoreDeleted(): Boolean = false

        /** 功能键上滑动作（Hex 5·5：`symbol_page`、`symbol_layer`、`amend_jump`） */
        fun onKeyFunc(name: String) = Unit

        /** 功能键长按（空格 → 按设置切输入法 / 语音；中英键弹不出菜单时退到这里） */
        fun onKeyLongPress(action: KeyAction)

        /**
         * 功能键长按的竖排菜单：手指不抬、上移选、抬手定（中英键：各方案 + 切换输入法）。
         * null = 没有菜单，长按走 [onKeyLongPress]。
         */
        fun longPressOptions(action: KeyAction): KeyOptions? = null

        /** 菜单抬手：[index] 是手指停住的那项；停在初始项或没滑进菜单为 null（作罢） */
        fun onLongPressOption(action: KeyAction, index: Int?) = Unit

        /** 英文滑行布局几何已更新（26 键 / 蜂巢 5·5 / 单手 / 旋转） */
        fun onGlideLayoutChanged(spec: GlideGeometry.LayoutSpec) = Unit

        /** 英文滑行拖动中的实时预览请求 */
        fun onGlidePreview(
            spec: GlideGeometry.LayoutSpec,
            x: FloatArray,
            y: FloatArray,
            t: LongArray,
            count: Int,
            shiftMode: GlideShiftMode,
        ) = Unit

        /** 英文滑行抬手最终识别提交 */
        fun onGlideCommit(
            spec: GlideGeometry.LayoutSpec,
            x: FloatArray,
            y: FloatArray,
            t: LongArray,
            count: Int,
            shiftMode: GlideShiftMode,
        ) = Unit

        /** 英文滑行手势被系统取消 */
        fun onGlideCancel() = Unit

        /** 蜂巢左右直滑（delete_restore 模式）：抬手左滑删字 / 退格一码 */
        fun onHexDeleteLeft() = Unit

        /** 蜂巢左右直滑（delete_restore 模式）：抬手右滑恢复刚删内容 */
        fun onHexRestoreRight() = Unit

        /** 蜂巢小写字母点按落点采样（仅 TapCommit 触发；不含长按气泡、上滑、下滑） */
        fun onHexLetterTapSample(
            ch: Char,
            touchX: Float,
            touchY: Float,
            cellCx: Float,
            cellCy: Float,
            cellRx: Float,
            cellRy: Float,
            eventTimeMs: Long,
        ) = Unit

        /** 切层等事件通知校准器丢弃待确认样本 */
        fun onHexCalibrationDiscard() = Unit
    }

    /** 长按菜单的内容：[selected] 为初始选中（通常是当前状态，如当前方案） */
    data class KeyOptions(val labels: List<String>, val selected: Int)

    var listener: Listener? = null

    /** 布局来源，缺省内置；Service 注入 LayoutRepository 后走 TOML + 覆盖解析 */
    var layoutProvider: (KeyboardLayer) -> List<List<KeyDef>> = { l ->
        when {
            hexMode && l == KeyboardLayer.LETTERS -> KeyboardLayouts.hex
            hexMode && l == KeyboardLayer.NUMBER -> KeyboardLayouts.hexNumber
            hexMode && l == KeyboardLayer.SYMBOLS -> KeyboardLayouts.hexSymbols
            else -> KeyboardLayouts.rows(l)
        }
    }
        set(value) {
            field = value
            reloadLayout()
        }

    /** Hex 5·5 蜂巢布局开关（LETTERS / NUMBER / SYMBOLS 三层全部复用 7×5 等高六边形网格） */
    var hexMode: Boolean = false
        set(value) {
            if (field == value) return
            field = value
            if (!value) {
                PanelScaffold.activeKeyboardHeightPx = 0
                nextKeyLegalMask = 0
                hexOddTailBrake = false
            }
            reloadLayout()
        }

    private val isHexActive: Boolean
        get() = hexMode

    private val isHexLetters: Boolean
        get() = hexMode && layer == KeyboardLayer.LETTERS

    /** 单手模式下满宽容器宽度（px）；用于锁定蜂巢行高防止 60%–90% 拖宽时垂直塌陷 */
    var oneHandFullWidthPx: Int = 0
        set(value) {
            if (field == value) return
            field = value
            if (isHexActive) {
                if (isInLayout) post { requestLayout() } else requestLayout()
            }
        }

    /** 蜂巢左右直滑手势模式（设置项 ui.android.hex_lr_gesture） */
    var hexLrGesture: HexLrGesture = HexLrGesture.CURSOR

    /** 当前活跃（或英文态上次使用的）中文方案 id（用于 R5C3 虎/自 动态键帽） */
    var activeChineseSchemaId: String = "tiger"
        set(value) {
            if (field == value) return
            field = value
            invalidate()
        }

    /** 是否同时存在虎码与魔虎自然码词库（不可用时 R5C3 弱化显示单字） */
    var schemeSwitchAvailable: Boolean = true
        set(value) {
            if (field == value) return
            field = value
            invalidate()
        }

    /** 核心推送的 26-bit 小写字母合法后继键掩码（仅用于隐形加权 Voronoi，不影响视觉） */
    var nextKeyLegalMask: Int = 0

    /** 多字组码奇键残码防误触刹车开关（仅影响 Space / SwitchScheme 隐形边界，不影响视觉） */
    var hexOddTailBrake: Boolean = false

    /** 蜂巢落点亚感知自校准偏移数组（52 floats: [dx, dy] px，仅用于小写字母隐形 Voronoi 中心） */
    var hexCalibrationOffsetsPx: FloatArray? = null

    private val effectiveHexLegalMask: Int
        get() = if (isHexLetters && !englishMode && composing && !shifted && !shiftLocked) nextKeyLegalMask else 0

    private val effectiveHexOddTailBrake: Boolean
        get() = isHexLetters && !englishMode && composing && !inSlotFocus && hexOddTailBrake

    private val effectiveHexCalibrationOffsetsPx: FloatArray?
        get() = if (isHexLetters) hexCalibrationOffsetsPx else null

    private fun hexRefWidthPx(viewWidthPx: Float): Float =
        if (oneHandFullWidthPx > 0) maxOf(viewWidthPx, oneHandFullWidthPx.toFloat()) else viewWidthPx


    /** 按键音开关（设置项 ui.android.sound）；音量随系统 */
    var soundEnabled = false

    /** 按键预览气泡开关（设置项 ui.android.key_preview，默认开启） */
    var previewEnabled = true

    /** 根层自绘按键预览气泡回调（由 Service 接到 [InputRootView]） */
    var onShowKeyPreview: ((View, RectF, String) -> Unit)? = null
    var onReleaseKeyPreview: (() -> Unit)? = null
    var onCancelKeyPreview: (() -> Unit)? = null
    var onSpaceRulerEvent: ((SpaceCandidateRuler.Event, RectF?) -> Unit)? = null

    /** 光标移位手势起手回调（通知 Service 重置触边防抖状态） */
    var onCursorGestureStart: (() -> Unit)? = null

    /** 动作回车键长按强制换行开关（由 Service 随输入框场景更新） */
    var enterLongPressNewlineEnabled = false
    private var enterLongPressPreviewPending = false

    /**
     * 长按判定时长（设置项 ui.android.long_press_delay）。退格连删的起始延迟与它
     * **共用**：两者在用户感知里是同一件事——「按住多久算按住」，分开配只会互相打架。
     */
    var longPressDelayMs = 300

    /** 空格横滑移光标 / 退格左滑扩选 / 上滑副字符 三个手势的开关（设置项 ui.android.gesture_*） */
    var spaceSwipeEnabled = true

    /** 当前单手模式（决定空格刻度滑选方向：右手/Hex双指向左，左手/QWERTY双指向右） */
    var oneHandMode: String = OneHandStrip.OFF

    /** 空格真实键帽刻度滑选是否可用（由 Service 按 composing && count>=2 && !glideCandidatesInBar && LETTERS 更新） */
    var spaceRulerEligible = false
        set(value) {
            if (field == value) return
            field = value
            syncSpaceRulerOnDataChanged()
        }

    /** 空格刻度滑选当前可用候选数（上限取 min(5, count)） */
    var spaceRulerCandidateCount = 0
        set(value) {
            if (field == value) return
            field = value
            syncSpaceRulerOnDataChanged()
        }

    private fun syncSpaceRulerOnDataChanged() {
        when (spaceRuler.phase) {
            SpaceCandidateRuler.Phase.INACTIVE -> Unit
            SpaceCandidateRuler.Phase.ARMED -> {
                if (!spaceRulerEligible || layer != KeyboardLayer.LETTERS || spaceRulerCandidateCount < 2) {
                    spaceRuler.reset()
                } else {
                    spaceRuler.truncateSlots(spaceRulerCandidateCount)
                }
            }
            SpaceCandidateRuler.Phase.ACTIVE,
            SpaceCandidateRuler.Phase.CANCELLED -> {
                if (!spaceRulerEligible || layer != KeyboardLayer.LETTERS || spaceRulerCandidateCount < 2) {
                    cancelSpaceRuler()
                }
            }
        }
    }

    /** 外部取消空格刻度滑选并同步通知清理根层浮标与候选锁帧 */
    fun cancelSpaceRuler() {
        if (spaceRuler.isActiveOrCancelled) {
            cancelPress()
            activePointerId = MotionEvent.INVALID_POINTER_ID
        } else if (spaceRuler.phase == SpaceCandidateRuler.Phase.ARMED) {
            spaceRuler.reset()
        }
    }

    /** 长按空格有没有动作（设置项 ui.android.space_long_press ≠ none）；做什么由 Service 决定 */
    var spaceLongPressEnabled = false
    var backspaceSwipeEnabled = true
    var swipeSymbolsEnabled = true

    /** 英文滑行输入开关（默认滑行优先；支持 26 键、蜂巢 5·5 与单手模式） */
    var glideTypingEnabled = true

    /** 中文态免切换直接英文滑行开关（设置项 ui.android.chinese_glide_typing，默认开） */
    var chineseGlideEnabled = true

    /** 当前是否处于智能改字 SlotFocus 态（SlotFocus 下禁用中文态英文滑行以保护改字） */
    var inSlotFocus = false

    /** 英文滑行轨迹拖尾显示开关 */
    var glideTrailEnabled = true

    /** 英文滑行拖动时在候选栏显示实时预览 */
    var glidePreviewEnabled = true

    /** 当前已测量的英文滑行几何规格（26 键走 QWERTY 精修，蜂巢走布局无关编码器） */
    fun currentGlideLayout(): GlideGeometry.LayoutSpec? = glideLayoutSpec

    /**
     * 中文标点形态开关：键面、角标、长按气泡里的标点按它显示成「，。？」还是「,.?」。
     * 真值来自引擎推送（chineseMode && chinesePunct），本地不自记——见 [Punct] 说明。
     * 初值取中文：与 [englishMode] 的初值一致；核心起来后不主动推初始状态，
     * 初值为 false 时，刚装好的键盘上逗号键显示成半角「,」。
     */
    var chinesePunct = true
        set(value) {
            if (field == value) return
            field = value
            invalidate()
        }

    private val audioManager =
        context.getSystemService(Context.AUDIO_SERVICE) as android.media.AudioManager

    /**
     * 当前方案短称（「五」/「拼」/「英」），**只用于显示**。短称是用户可配的
     * （`ui.labels`），不能拿它判断是不是英文——英文与否看 [latinInput]。
     */
    var modeLabel: String = "中"

    /**
     * 引擎当前是否直接输入英文（核心给的语义字段，由引擎推送，本地不自记），
     * 决定 [englishMode]。用它而不是 `chineseMode`：英文在本端是一个方案，
     * 切过去后 `chineseMode` 仍为 true（见 Service 的说明）。
     */
    var latinInput: Boolean = false
        set(value) {
            if (field == value) return
            field = value
            englishMode = value
        }

    /** 回车键动作标签（imeOptions 驱动：发送/搜索/下一项…），null = 缺省 label */
    var enterLabel: String? = null
        set(value) {
            field = value
            invalidate()
        }

    /**
     * 英文模式（中英键显示「英」时）。决定字母键面大小写（中文大写、英文小写，大众布局）、
     * 中英键哪个字高亮，以及逗号句号合一键输出哪一个。随 [latinInput] 自动更新。
     */
    var englishMode = false
        set(value) {
            if (field == value) return
            field = value
            if (value) {
                nextKeyLegalMask = 0
                hexOddTailBrake = false
            }
            invalidate()
        }

    /**
     * 引擎里有未上屏的编码。有编码时回车写「确定」（上屏编码原文），
     * 可分词的方案（见 [splitChar]）⇧ 写「分词」。
     */
    var composing = false
        set(value) {
            if (field == value) return
            field = value
            if (!value) {
                nextKeyLegalMask = 0
                hexOddTailBrake = false
            }
            invalidate()
        }

    /**
     * 当前方案的手动音节分隔符（`'` 或 `` ` ``），由引擎按键位占用情况定：全拼是反引号，
     * 双拼、五笔整句是 `'`（主仓 `manual_separator_vk_of`）。null = 没有，⇧ 不变「分词」。
     * 「分词」键发的就是它——写死哪个都会和引擎对不上：发 `'` 给全拼，实测是「选第三候选上屏」。
     */
    var splitChar: Char? = null
        set(value) {
            if (field == value) return
            field = value
            invalidate()
        }

    /**
     * 字母键顶上是否画上滑字符角标（设置项 ui.android.show_swipe_hints，默认开：
     * 豆包、微信的默认布局都画，首行一排 1–0 让数字一眼可得）。关掉只是不画，上滑功能
     * 本身不受影响；非字母键的角标始终画。
     */
    var showSwipeHints = true
        set(value) {
            if (field == value) return
            field = value
            invalidate()
        }

    /**
     * 九宫格数字键盘左列的符号（数字框和电话框不同，由 Service 按输入框类型给）。
     * 画在布局左列的占位空白里，可上下滚动，点选原样上屏（见 [sideRect]）。
     */
    var sideSymbols: List<String> = emptyList()
        set(value) {
            if (field == value) return
            field = value
            resetSideScroll()
        }

    private val sideItems get() = if (layer == KeyboardLayer.NUMBER) sideSymbols else emptyList()

    /** 左列回到顶上、停住滑行（换列表时自动调；Service 在换输入框时也调，不留上一个框的滚动位置） */
    fun resetSideScroll() {
        sideScroller.forceFinished(true)
        sideScroll = 0f
        sideHighlight = -1
        if (a11yAttached) a11y.invalidateRoot()
        invalidate()
    }

    /** 空格上的灰色小字：当前方案名。空串 = 不画 */
    var spaceLabel = ""
        set(value) {
            if (field == value) return
            field = value
            invalidate()
        }

    private var layer = KeyboardLayer.LETTERS

    /** 数字键盘「←」回到哪一层：从 123 层进来回 123 层，数字框直接调起的回字母层 */
    private var numberReturnLayer = KeyboardLayer.LETTERS
    private var rows = layoutProvider(layer)
    private var shifted = false

    /** 大写锁定（Shift 双击） */
    private var shiftLocked = false

    /** 当前的单次 Shift 是自动大写给的（不是用户按的）：条件消失时要自己撤回 */
    private var autoShifted = false
    private var lastShiftTapTime = 0L

    // ── 配色取自键盘域调色板（Service 按系统深浅色注入，见 Palette） ──
    private val palette = Palette.current
    private val bgColor = palette.background
    private val keyColor = palette.key
    private val keySpecialColor = palette.keySpecial
    private val keyPressedColor = palette.keyPressed
    private val textColor = palette.text
    private val hintColor = palette.keyHint
    private val edgePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }

    private val density = resources.displayMetrics.density

    /** 行高动态取自 KeyboardDimens（横竖屏配置由 Service 注入） */
    private val rowHeightPx get() = KeyboardDimens.rowHeightPx(density)

    /** 键与键的间隙是两侧各留一半：横向 14px、纵向 24px（@420dpi），与主流输入法同量级 */
    private val keyGapPx = KeyboardDimens.KEY_GAP_DP * density
    private val keyGapVPx get() = KeyboardDimens.keyGapVPx(density)

    /** 键区离视图左右边缘的留白：加上半个键间隙，首末键离屏幕边约 16px，不贴边、少误点 */
    private val edgePadPx = KeyboardDimens.EDGE_PAD_DP * density
    private val padTopPx = KeyboardDimens.PAD_TOP_DP * density
    private val keyRadiusPx = KeyboardDimens.keyRadiusPx(density)
    private val hexGapPx get() = (KeyboardDimens.KEY_GAP_DP * density * 1.2f).coerceIn(2f * density, 5f * density)
    private val hexCornerRadiusPx get() = (KeyboardDimens.keyRadiusPx(density) * 0.65f).coerceIn(0f, 6f * density)
    private val hexPadTopPx = padTopPx + 3f * density
    private val hexPadBottomPx = 4f * density
    private fun hexHeightScale(): Float = (KeyboardDimens.rowHeightDp / 60f).coerceIn(0.75f, 1.25f)

    private fun buildHexPathEffect(): CornerPathEffect? =
        hexCornerRadiusPx.takeIf { it > 0f }?.let { CornerPathEffect(it) }

    private var hexPathEffect: CornerPathEffect? = buildHexPathEffect()
    private val hexFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        pathEffect = hexPathEffect
    }
    private val hexShadowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        pathEffect = hexPathEffect
    }
    private val hexBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = density
        pathEffect = hexPathEffect
    }

    private fun updateHexPathEffect() {
        val effect = buildHexPathEffect()
        hexPathEffect = effect
        hexFillPaint.pathEffect = effect
        hexShadowPaint.pathEffect = effect
        hexBorderPaint.pathEffect = effect
    }
    private val swipeThresholdPx = KeyboardDimens.SWIPE_THRESHOLD_DP * density
    private val swipeActivatePx = KeyboardDimens.SWIPE_ACTIVATE_DP * density
    private var spaceCursorStepDp = KeyboardDimens.CURSOR_STEP_DP
    private val cursorStepPx: Float get() = spaceCursorStepDp * density

    /** 动态更新空格移光标与蜂巢网格移光标的步长（精细 16dp / 标准 12dp / 快速 8dp）。 */
    fun setCursorStepDp(stepDp: Float) {
        val safe = if (stepDp.isFinite()) stepDp.coerceIn(4f, 32f) else KeyboardDimens.CURSOR_STEP_DP
        spaceCursorStepDp = safe
        val ratio = safe / KeyboardDimens.CURSOR_STEP_DP
        hexClassifier.updateCursorStepPx(
            spaceStepPx = safe * density,
            gridStepPx = hexClassifier.config.cursorStepPx * ratio,
        )
    }

    private val keyPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = textColor
        textAlign = Paint.Align.LEFT
        textSize = 20 * density
    }

    /** 复用的字形包围盒（onDraw 每键一次，避免分配） */
    private val glyphBounds = android.graphics.Rect()
    private val hintPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = hintColor
        textAlign = Paint.Align.RIGHT
        textSize = 11 * density
    }

    /** 每次 layout 重算的键位命中区域（可见矩形）；缝里的点由 [TapHit.nearest] 归并 */
    private data class KeyBounds(val key: KeyDef, val rect: RectF)

    private val keyBounds = mutableListOf<KeyBounds>()

    /** [keyBounds] 的矩形，供 [TapHit.nearest] 用；与它同步重建 */
    private var tapRects: List<TapHit.Rect> = emptyList()

    /** 蜂巢布局的六边形网格与预建绘制路径（仅 [isHexActive] 时非空，onDraw 零分配） */
    private var hexCells: List<HexCell> = emptyList()
    private var hexPaths: List<Path> = emptyList()

    /**
     * 左列符号的区域：布局从第 1 行起、每行打头的等宽占位空白连成的一列（数字键盘的左列）。
     * 没有这样的列或没给 [sideSymbols] 时为 null，视图就是普通键盘。
     */
    private var sideRect: RectF? = null
    private var sideScroll = 0f
    private val sideItemHeightPx get() = rowHeightPx * 0.75f
    private var sideTouch = false
    private var sideDragging = false
    private var sideLastY = 0f
    private var sidePressed = -1

    /** 左列的格数 */
    private val sideCount get() = sideItems.size

    /** 左列的惯性滑行：抬手按速度 fling，[computeScroll] 逐帧推进；不越界、不回弹 */
    private val sideScroller = OverScroller(context)
    private var sideVelocity: VelocityTracker? = null
    private val viewConfig = android.view.ViewConfiguration.get(context)
    private val minFlingPx = viewConfig.scaledMinimumFlingVelocity
    private val maxFlingPx = viewConfig.scaledMaximumFlingVelocity

    /** 左列**绘制用**的按下格，同按键的 [highlightKey]：抬手后至少亮 [MIN_HIGHLIGHT_MS] */
    private var sideHighlight = -1
    private var sideHighlightAt = 0L
    private val clearSideHighlight = Runnable {
        sideHighlight = -1
        invalidate()
    }
    private val touchSlopPx = android.view.ViewConfiguration.get(context).scaledTouchSlop
    private var pressedKey: KeyDef? = null
    private var pressedRect: RectF? = null
    private var pressedHexCell: HexCell? = null

    /** 蜂巢模式下手指已漂出点按容差区（抬手不再补单击，但继续等待水平划动激活全局光标滑动） */
    private var hexTapCancelled = false

    /**
     * **绘制用**的按下高亮，与手势状态 [pressedKey] 分开。
     *
     * 快速点击时 DOWN 与 UP 常落在同一帧内（间隔 < 16ms）：`invalidate()` 只是标脏，
     * 真正重绘要等下一次 VSYNC，届时 [pressedKey] 已被抬手清空，于是**按下态一帧都没画过**
     * ——表现就是「点得快就没有按下效果」。故抬手时不立刻清高亮，而是保证它至少可见
     * [MIN_HIGHLIGHT_MS]（约 4 帧）。
     */
    private var highlightKey: KeyDef? = null
    private var highlightAt = 0L

    /** 高亮实际经历的帧数：自检用，验证按下态确实被绘制过（见 [onDraw]） */
    private var highlightFrames = 0

    private val clearHighlight = Runnable {
        finishHighlight()
        invalidate()
    }

    /**
     * 结束高亮并自检。
     *
     * 记录**实际绘制帧数**而不是时长：这个 bug 的本质是「标脏了但没轮到重绘」，
     * 时长达标而帧数为 0 依然是没有按下效果。帧数 ≥1 才算真的画过。
     */
    private fun finishHighlight() {
        if (highlightKey != null && highlightFrames == 0) {
            Log.w(TAG, "按下高亮一帧未绘制（${android.os.SystemClock.uptimeMillis() - highlightAt}ms）")
        }
        highlightKey = null
        highlightFrames = 0
    }

    private val popupManager by lazy { KeyPopupManager(this) }

    // 手势状态
    private var downX = 0f
    private var downY = 0f
    private var downTimeMs = 0L

    /** 上滑的一体式气泡已长出（本次按压改由气泡决定上屏什么） */
    private var swipeShown = false

    /** 上滑已过阈值：抬手上屏副字符 */
    private var swipeArmed = false

    /** 正弹着长按菜单的功能键（中英键）；抬手时按菜单上的选中项回调 */
    private var optionsAction: KeyAction? = null
    private var optionsInitial = 0

    /**
     * 菜单弹出时手指所在的 y；手指真正上移过触摸阈值之前不改选中项。按住不动时系统照样会发
     * MOVE（坐标有抖动），不拦的话选中项会跟着跳，抬手就误切了方案
     */
    private var optionsAnchorY = 0f
    private var optionsMoved = false

    /** 本次按压最近一次的手指位置（长按弹菜单时记作锚点） */
    private var lastY = 0f

    /** 空格滑动移光标进行中 */
    private var spaceSwipeActive = false
    private val spaceRuler = SpaceCandidateRuler()
    private val rulerFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val rulerBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.25f * density
    }
    private val rulerBadgePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        isFakeBoldText = true
    }
    private val rulerRect = RectF()
    private var hexCursorGestureNotified = false
    private var lastStepX = 0f

    /** 英文滑行手势状态（FUTO 优先：英文态或非 SlotFocus 中文态字母层生效，复用缓冲零分配） */
    private var glideLayoutSpec: GlideGeometry.LayoutSpec? = null
    private var glideEligible = false
    private var glideActive = false
    private var glideCancelledOutOfBounds = false
    private var glideShiftMode = GlideShiftMode.NONE
    private var glideCount = 0
    private var glideX = FloatArray(256)
    private var glideY = FloatArray(256)
    private var glideT = LongArray(256)
    private var lastGlidePreviewAt = 0L

    private var trailCount = 0
    private var trailX = FloatArray(256)
    private var trailY = FloatArray(256)
    private var trailT = LongArray(256)
    private var trailFadeEndMs = 0L
    private var trailFadeStartMs = 0L

    private val glideTrailPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }

    private val glideActivatePx: Float
        get() = maxOf(touchSlopPx * 1.6f, 18f * density)

    private val isGlideModeActive: Boolean
        get() = glideTypingEnabled &&
            layer == KeyboardLayer.LETTERS &&
            glideLayoutSpec != null &&
            (englishMode || (chineseGlideEnabled && !inSlotFocus))

    private fun isLowerAsciiLetterKey(key: KeyDef?): Boolean {
        val ch = (key?.action as? KeyAction.Text)?.char ?: return false
        return ch in 'a'..'z'
    }

    private fun isGlideLetterKey(key: KeyDef?): Boolean = isLowerAsciiLetterKey(key)

    /** QWERTY 滑行态与正北短直划数字/符号分流门控（纯 JVM） */
    private val qwertyGlideGate = QwertyGlideGate(
        QwertyGlideGate.Config(
            density = density,
            touchSlopPx = touchSlopPx.toFloat(),
            swipeUpActivatePx = swipeActivatePx,
            glideActivatePx = maxOf(touchSlopPx * 1.6f, 18f * density),
        ),
    )

    private fun isQwertyTopRowKey(key: KeyDef): Boolean =
        rows.firstOrNull()?.contains(key) == true

    private fun isGlideOutOfBounds(y: Float): Boolean =
        height > 0 && (y < -height * 0.25f || y > height + touchSlopPx)

    private fun copyGlidePointsFromBuffer(
        needed: Int,
        copyFn: (FloatArray, FloatArray, LongArray) -> Int,
    ) {
        val safeNeeded = needed.coerceAtLeast(1)
        if (glideX.size < safeNeeded) {
            val cap = minOf(maxOf(safeNeeded, glideX.size * 2), GLIDE_MAX_POINTS)
            glideX = FloatArray(cap)
            glideY = FloatArray(cap)
            glideT = LongArray(cap)
        }
        glideCount = copyFn(glideX, glideY, glideT)
    }

    private fun cancelGlideOutOfBounds() {
        glideCancelledOutOfBounds = true
        val hadActive = glideActive
        resetGlideState(clearTrail = true)
        cancelPress()
        KeyHaptics.tap(this, KeyHaptics.FeedbackKind.BOUNDARY)
        if (hadActive) listener?.onGlideCancel()
        invalidate()
    }

    /** 蜂巢布局全局统一手势分类器（纯 JVM，排除退格键，统一调度上滑/滑行/棘轮旋钮/左右直滑） */
    private val hexClassifier = HexGestureClassifier(
        HexGestureClassifier.Config(
            density = density,
            touchSlopPx = touchSlopPx.toFloat(),
            swipeUpActivatePx = swipeActivatePx,
            swipeUpThresholdPx = swipeThresholdPx,
            swipeDownActivatePx = swipeActivatePx,
            cursorActivatePx = 30f * density,
            cursorStepPx = 24f * density,
            spaceCursorActivatePx = swipeActivatePx,
            spaceCursorStepPx = cursorStepPx,
            glideActivatePx = maxOf(touchSlopPx * 1.6f, 18f * density),
        ),
    )

    /** 退格键的全部手势（点按 / 连删 / 左滑扩选 / 上滑双选项 / 下滑恢复）见 [BackspaceGesture] */
    private val backspaceGesture = BackspaceGesture(
        object : BackspaceGesture.Listener {
            override fun onDelete() {
                listener?.onKeyAction(KeyAction.Backspace, shifted || shiftLocked)
            }

            override fun onSelect(count: Int) {
                listener?.onBackspaceSelect(count)
            }

            override fun onSelectionDelete() {
                listener?.onBackspaceSwipeDelete()
            }

            override fun onDeleteBeforeCursor() {
                listener?.onBackspaceDeleteBeforeCursor()
            }

            override fun onClearAll() {
                listener?.onBackspaceClearAll()
            }

            override fun onRestoreDeleted() {
                listener?.onBackspaceRestore()
            }

            override fun canRestoreDeleted() = listener?.canRestoreDeleted() == true

            override fun swipeEnabled() = backspaceSwipeEnabled
        },
        longPressDelayMs = { longPressDelayMs.toLong() },
        feedback = { repeatHaptic() },
    )

    private val handler = Handler(Looper.getMainLooper())

    /** 长按已触发（抬手时不再补发单击） */
    private var longPressFired = false

    private val longPressRunnable = Runnable {
        val key = pressedKey ?: return@Runnable
        val rect = pressedRect ?: return@Runnable
        val items = popupItems(key)
        if (items.isNotEmpty()) {
            onCancelKeyPreview?.invoke()
            // 多字符长按项（longPressItems）原样展示；单字符长按项按中英标点形态展示
            popupManager.showPopup(
                rect,
                items,
                key.popupInitialIndex(englishMode),
            )
            repeatHaptic()
        } else if (key.action == KeyAction.Enter && enterLongPressNewlineEnabled) {
            longPressFired = true
            enterLongPressPreviewPending = true
            KeyHaptics.tap(this, KeyHaptics.FeedbackKind.ACTION_KEY)
            onShowKeyPreview?.invoke(this, rect, "↵ 换行")
            listener?.onKeyLongPress(key.action)
        } else if (hasLongPressAction(key.action)) {
            // 功能键长按走独立回调（没有字符气泡可弹）。置位后抬手不补单击，
            // 否则「长按开面板」会连带触发一次「点击切模式」。
            longPressFired = true
            repeatHaptic()
            val options = listener?.longPressOptions(key.action)
            if (options != null) {
                optionsAction = key.action
                optionsInitial = options.selected
                optionsAnchorY = lastY
                optionsMoved = false
                onCancelKeyPreview?.invoke()
                popupManager.showMenu(rect, options.labels, options.selected)
            } else {
                onCancelKeyPreview?.invoke()
                listener?.onKeyLongPress(key.action)
            }
        }
    }

    private fun hasLongPressAction(action: KeyAction): Boolean =
        action == KeyAction.SwitchLang ||
            (action == KeyAction.Space && spaceLongPressEnabled) ||
            (action == KeyAction.Enter && enterLongPressNewlineEnabled)

    /** 长按气泡的字符集，字母键是「大写 | 符号 | 小写」，见 [KeyDef.popupChars] */
    private fun popupChars(key: KeyDef): String = key.popupChars(englishMode)

    /** 长按气泡展示项列表：优先使用多字符 [KeyDef.longPressItems]，否则逐字符转中英标点形态。 */
    private fun popupItems(key: KeyDef): List<String> =
        if (key.longPressItems.isNotEmpty()) {
            key.longPressItems
        } else {
            popupChars(key).map { Punct.display(it, chinesePunct) }
        }

    /** 派发长按气泡选中结果：多字符项直接走 [KeyAction.Commit]，避免误进组码器。 */
    private fun dispatchPopupSelection(key: KeyDef, selectedIndex: Int) {
        if (key.longPressItems.isNotEmpty()) {
            val item = key.longPressItems.getOrNull(selectedIndex) ?: return
            listener?.onKeyAction(KeyAction.Commit(item), shifted = false)
            resetSingleShift(key)
            return
        }
        val ch = popupChars(key).getOrNull(selectedIndex) ?: return
        if (ch.isUpperCase()) {
            listener?.onKeyAction(KeyAction.Text(ch.lowercaseChar()), shifted = true)
        } else {
            listener?.onKeyAction(symbolAction(ch), shifted = false)
        }
        resetSingleShift(key)
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val width = MeasureSpec.getSize(widthMeasureSpec)
        val height = if (isHexActive) {
            HexGeometry.measureHeightPx(
                widthPx = width.toFloat(),
                rowCount = rows.size,
                density = density,
                edgePadPx = edgePadPx,
                padTopPx = hexPadTopPx,
                padBottomPx = hexPadBottomPx,
                gapPx = hexGapPx,
                heightScale = hexHeightScale(),
                refWidthPx = hexRefWidthPx(width.toFloat()),
            )
        } else {
            KeyboardDimens.keyboardHeightPx(density, rows.size)
        }
        if (isHexActive) {
            PanelScaffold.activeKeyboardHeightPx = height
        } else if (layer == KeyboardLayer.LETTERS) {
            PanelScaffold.activeKeyboardHeightPx = 0
        }
        setMeasuredDimension(width, height)
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        rebuildBounds(w, h)
    }

    override fun onDetachedFromWindow() {
        cancelSpaceRuler()
        if (glideActive) listener?.onGlideCancel()
        resetGlideState(clearTrail = true)
        glideCancelledOutOfBounds = false
        backspaceGesture.cancel()
        hexClassifier.reset()
        qwertyGlideGate.reset()
        hexTapCancelled = false
        enterLongPressPreviewPending = false
        hexCursorGestureNotified = false
        popupManager.dismissAll()
        onCancelKeyPreview?.invoke()
        handler.removeCallbacks(clearHighlight)
        handler.removeCallbacks(clearSideHighlight)
        sideScroller.forceFinished(true)
        sideVelocity?.recycle()
        sideVelocity = null
        sideTouch = false
        sideHighlight = -1
        highlightKey = null
        highlightFrames = 0
        super.onDetachedFromWindow()
    }

    private fun rebuildBounds(width: Int, viewHeight: Int = height) {
        keyBounds.clear()
        if (isHexActive) {
            val grid = HexGeometry.layout(
                rows = rows,
                widthPx = width.toFloat(),
                density = density,
                edgePadPx = edgePadPx,
                padTopPx = hexPadTopPx,
                gapPx = hexGapPx,
                heightScale = hexHeightScale(),
                refWidthPx = hexRefWidthPx(width.toFloat()),
            )
            hexCells = grid.cells
            hexPaths = grid.cells.map { c ->
                val v = HexGeometry.hexVertices(c.cx, c.cy, c.rx, c.ry)
                Path().apply {
                    moveTo(v[0], v[1])
                    lineTo(v[2], v[3])
                    lineTo(v[4], v[5])
                    lineTo(v[6], v[7])
                    lineTo(v[8], v[9])
                    lineTo(v[10], v[11])
                    close()
                }
            }
            for (c in grid.cells) {
                keyBounds += KeyBounds(
                    c.key,
                    RectF(c.bounds.left, c.bounds.top, c.bounds.right, c.bounds.bottom),
                )
            }
            tapRects = grid.cells.map { it.bounds }
            sideRect = null
            val exclusionH = if (viewHeight > 0) viewHeight else ceil(grid.totalHeight + hexPadBottomPx).toInt()
            updateSystemGestureExclusion(width, exclusionH)
        } else {
            hexCells = emptyList()
            hexPaths = emptyList()
            rows.forEachIndexed { rowIndex, row ->
                val totalWeight = row.sumOf { it.widthWeight.toDouble() }.toFloat()
                val unit = (width - 2 * edgePadPx) / totalWeight
                var x = edgePadPx
                val top = padTopPx + rowIndex * rowHeightPx
                for (key in row) {
                    val keyWidth = unit * key.widthWeight
                    // 占位空白只占宽度，不进命中表也不绘制
                    if (key.action != KeyAction.Spacer) {
                        keyBounds += KeyBounds(
                            key,
                            RectF(
                                x + keyGapPx, top + keyGapVPx,
                                x + keyWidth - keyGapPx, top + rowHeightPx * key.rowSpan - keyGapVPx,
                            ),
                        )
                    }
                    x += keyWidth
                }
            }
            tapRects = keyBounds.map { TapHit.Rect(it.rect.left, it.rect.top, it.rect.right, it.rect.bottom) }
            sideRect = computeSideRect(width)
            updateSystemGestureExclusion(width, viewHeight)
        }
        rebuildGlideLayoutSpec()
        // 键位变了（换层、改尺寸）：旧的虚拟节点作废，让无障碍服务重取
        if (a11yAttached) a11y.invalidateRoot()
    }

    private fun rebuildGlideLayoutSpec() {
        if (layer != KeyboardLayer.LETTERS) {
            glideLayoutSpec = null
            return
        }
        val boxes = if (isHexLetters) {
            hexCells.mapNotNull { c ->
                val ch = (c.key.action as? KeyAction.Text)?.char ?: return@mapNotNull null
                if (ch !in 'a'..'z') return@mapNotNull null
                GlideGeometry.KeyBox(
                    ch = ch,
                    cx = c.cx,
                    cy = c.cy,
                    left = c.bounds.left,
                    top = c.bounds.top,
                    right = c.bounds.right,
                    bottom = c.bounds.bottom,
                )
            }
        } else {
            keyBounds.mapNotNull { kb ->
                val ch = (kb.key.action as? KeyAction.Text)?.char ?: return@mapNotNull null
                if (ch !in 'a'..'z') return@mapNotNull null
                GlideGeometry.KeyBox(
                    ch = ch,
                    cx = kb.rect.centerX(),
                    cy = kb.rect.centerY(),
                    left = kb.rect.left,
                    top = kb.rect.top,
                    right = kb.rect.right,
                    bottom = kb.rect.bottom,
                )
            }
        }
        val spec = GlideGeometry.buildLayoutSpec(boxes, isHex = isHexLetters)
        glideLayoutSpec = spec
        if (spec != null) {
            listener?.onGlideLayoutChanged(spec)
        }
    }

    /**
     * 蜂巢模式在 API 29+ 屏蔽左右 24dp 边缘的系统返回手势（贴底至多 200dp，贴合系统上限），
     * 避免右手从右缘左滑删字被系统侧滑返回截走；切回矩形布局时清空。
     */
    private fun updateSystemGestureExclusion(viewWidth: Int, viewHeight: Int) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return
        if (!isHexActive || viewWidth <= 0 || viewHeight <= 0) {
            systemGestureExclusionRects = emptyList()
            return
        }
        val edgeW = (24f * density).toInt().coerceAtMost(viewWidth / 2)
        val stripH = minOf(viewHeight, (200f * density).toInt())
        val top = viewHeight - stripH
        systemGestureExclusionRects = listOf(
            android.graphics.Rect(0, top, edgeW, viewHeight),
            android.graphics.Rect(viewWidth - edgeW, top, viewWidth, viewHeight),
        )
    }

    /**
     * 无障碍代理已挂上。属性按声明顺序初始化，[rebuildBounds] 可能在 [a11y] 建好之前被调用
     * （构造期换层），那时它还是 null——用这个标记挡住（JVM 默认 false）。
     */
    private var a11yAttached = false

    private fun computeSideRect(width: Int): RectF? {
        val first = rows.firstOrNull()?.firstOrNull() ?: return null
        if (first.action != KeyAction.Spacer) return null
        val count = rows.takeWhile { row ->
            row.firstOrNull()?.let { it.action == KeyAction.Spacer && it.widthWeight == first.widthWeight } == true
        }.size
        val unit = (width - 2 * edgePadPx) / rows[0].sumOf { it.widthWeight.toDouble() }.toFloat()
        return RectF(
            edgePadPx + keyGapPx, padTopPx + keyGapVPx,
            edgePadPx + unit * first.widthWeight - keyGapPx, padTopPx + rowHeightPx * count - keyGapVPx,
        )
    }

    private val maxSideScroll: Float
        get() {
            val rect = sideRect ?: return 0f
            return (sideCount * sideItemHeightPx - rect.height()).coerceAtLeast(0f)
        }

    private fun sideIndexAt(y: Float): Int {
        val rect = sideRect ?: return -1
        val i = ((y - rect.top + sideScroll) / sideItemHeightPx).toInt()
        return if (i in 0 until sideCount) i else -1
    }

    /** 第 [i] 格（滚动后）的位置 */
    private fun sideCell(rect: RectF, i: Int): RectF {
        val top = rect.top + i * sideItemHeightPx - sideScroll
        return RectF(rect.left, top, rect.right, top + sideItemHeightPx)
    }

    /**
     * 左列符号：一整条功能键底色，里面一格一个符号、格间细分隔线，超出部分上下滚动；
     * 最底下可带一格「自定义」（齿轮）。按下的格画成与按键同圆角的浮起块（按键按下色）。
     */
    private fun drawSide(canvas: Canvas) {
        val rect = sideRect ?: return
        if (sideCount == 0) return
        keyPaint.color = keySpecialColor
        canvas.drawRoundRect(rect, keyRadiusPx, keyRadiusPx, keyPaint)
        canvas.save()
        canvas.clipRect(rect)
        textPaint.textSize = 18 * density
        textPaint.color = textColor
        val lineInset = rect.width() * 0.2f
        val inset = 3 * density
        for (i in 0 until sideCount) {
            val cell = sideCell(rect, i)
            if (cell.bottom < rect.top || cell.top > rect.bottom) continue
            if (i > 0 && i != sideHighlight && i - 1 != sideHighlight) {
                keyPaint.color = palette.separator
                canvas.drawRect(cell.left + lineInset, cell.top - density / 2, cell.right - lineInset, cell.top + density / 2, keyPaint)
            }
            if (i == sideHighlight) {
                keyPaint.color = keyPressedColor
                canvas.drawRoundRect(
                    cell.left + inset, cell.top + inset, cell.right - inset, cell.bottom - inset,
                    keyRadiusPx, keyRadiusPx, keyPaint,
                )
            }
            val sym = sideItems.getOrNull(i) ?: continue
            textPaint.textSize = 18 * density
            val room = cell.width() - 4 * inset
            val w = textPaint.measureText(sym)
            if (w > room && w > 0f) textPaint.textSize *= room / w
            drawCentered(canvas, sym, cell, textPaint)
        }
        canvas.restore()
    }

    /** 左列按下：先停住滑行（这一下只是「停」，不算点选），否则记下按的是哪格 */
    private fun startSideTouch(event: MotionEvent) {
        val stoppedFling = !sideScroller.isFinished
        sideScroller.forceFinished(true)
        sideTouch = true
        sideDragging = false
        downY = event.y
        sideLastY = event.y
        sideVelocity?.recycle()
        sideVelocity = VelocityTracker.obtain().also { it.addMovement(event) }
        sidePressed = if (stoppedFling) -1 else sideIndexAt(event.y)
        handler.removeCallbacks(clearSideHighlight)
        sideHighlight = sidePressed
        sideHighlightAt = android.os.SystemClock.uptimeMillis()
        KeyHaptics.tap(this, KeyHaptics.FeedbackKind.TEXT_KEY)
        invalidate()
    }

    /** 左列的触摸：竖向拖动是滚动（抬手按速度惯性滑行），没拖动就抬手是点选 */
    private fun handleSideTouch(event: MotionEvent) {
        sideVelocity?.addMovement(event)
        when (event.actionMasked) {
            MotionEvent.ACTION_MOVE -> {
                if (!sideDragging && kotlin.math.abs(event.y - downY) > touchSlopPx) {
                    sideDragging = true
                    sidePressed = -1
                    sideHighlight = -1
                    sideLastY = event.y
                }
                if (sideDragging) {
                    sideScroll = (sideScroll - (event.y - sideLastY)).coerceIn(0f, maxSideScroll)
                    sideLastY = event.y
                    invalidate()
                }
            }
            MotionEvent.ACTION_UP -> {
                val index = sidePressed
                if (sideDragging) fling()
                endSideTouch()
                if (index >= 0) clickSide(index)
            }
            MotionEvent.ACTION_CANCEL -> endSideTouch()
        }
    }

    private fun fling() {
        val tracker = sideVelocity ?: return
        tracker.computeCurrentVelocity(1000, maxFlingPx.toFloat())
        val vy = tracker.yVelocity
        if (kotlin.math.abs(vy) < minFlingPx) return
        sideScroller.fling(0, sideScroll.toInt(), 0, -vy.toInt(), 0, 0, 0, maxSideScroll.toInt())
        postInvalidateOnAnimation()
    }

    /** 收尾按压；按下格的高亮补足最短可见时长再清 */
    private fun endSideTouch() {
        sideTouch = false
        sidePressed = -1
        sideVelocity?.recycle()
        sideVelocity = null
        if (sideHighlight >= 0) {
            val left = MIN_HIGHLIGHT_MS - (android.os.SystemClock.uptimeMillis() - sideHighlightAt)
            if (left > 0) handler.postDelayed(clearSideHighlight, left) else sideHighlight = -1
        }
        if (sideScroller.isFinished && a11yAttached) a11y.invalidateRoot()
        invalidate()
    }

    /** 左列第 [index] 格被点（手指或读屏）：符号原样上屏 */
    private fun clickSide(index: Int) {
        val sym = sideItems.getOrNull(index) ?: return
        listener?.onKeyAction(KeyAction.Commit(sym), shifted = false)
    }

    override fun computeScroll() {
        if (sideScroller.computeScrollOffset()) {
            sideScroll = sideScroller.currY.toFloat().coerceIn(0f, maxSideScroll)
            postInvalidateOnAnimation()
            if (sideScroller.isFinished && a11yAttached) a11y.invalidateRoot()
        }
    }

    override fun onDraw(canvas: Canvas) {
        canvas.drawColor(bgColor)
        if (isHexActive) {
            if (highlightKey != null) highlightFrames++
            drawHexKeys(canvas)
            drawSpaceRulerOverlay(canvas)
            drawGlideTrail(canvas)
            return
        }
        drawSide(canvas)
        if (highlightKey != null) highlightFrames++
        for ((key, rect) in keyBounds) {
            keyPaint.color = when {
                key === highlightKey -> keyPressedColor
                key.isAccent -> palette.keyAccent
                key.action == KeyAction.Shift && (shifted || shiftLocked) -> keyPressedColor
                key.isSpecial -> keySpecialColor
                else -> keyColor
            }
            // 立体键：投影先画（键面压在它上面），描边最后画；两个槽位缺省 0 = 都不画，默认皮肤与此前一致
            if (palette.keyShadow != 0) {
                edgePaint.style = Paint.Style.FILL
                edgePaint.color = palette.keyShadow
                canvas.drawRoundRect(rect.left, rect.top + density, rect.right, rect.bottom + density, keyRadiusPx, keyRadiusPx, edgePaint)
            }
            canvas.drawRoundRect(rect, keyRadiusPx, keyRadiusPx, keyPaint)
            if (palette.keyBorder != 0) {
                edgePaint.style = Paint.Style.STROKE
                edgePaint.strokeWidth = density
                edgePaint.color = palette.keyBorder
                canvas.drawRoundRect(rect, keyRadiusPx, keyRadiusPx, edgePaint)
            }
            textPaint.color = when {
                key.isAccent -> palette.onAccent
                key.isSpecial -> palette.keySpecialText
                else -> palette.keyText
            }
            if (key.action == KeyAction.SwitchLang) {
                drawLangKey(canvas, rect)
                continue
            }
            // 数字键盘的空格只是一个小功能键，写「空格」；方案名留给字母层和 123 层的长空格
            if (key.action == KeyAction.Space && spaceLabel.isNotEmpty() && layer != KeyboardLayer.NUMBER) {
                val hint = if (layer == KeyboardLayer.LETTERS) upLabelOf(key) else null
                if (hint != null) {
                    val savedSize = hintPaint.textSize
                    val savedAlign = hintPaint.textAlign
                    hintPaint.textAlign = Paint.Align.CENTER
                    hintPaint.textSize = 9.5f * density
                    canvas.drawText(hint, rect.centerX(), rect.top + 11.5f * density, hintPaint)
                    hintPaint.textSize = savedSize
                    hintPaint.textAlign = savedAlign
                    canvas.save()
                    canvas.translate(0f, 3.5f * density)
                    drawCentered(canvas, spaceLabel, rect, smallPaint)
                    canvas.restore()
                } else {
                    drawCentered(canvas, spaceLabel, rect, smallPaint)
                }
                continue
            }
            // ⇧ / ⌫ 画矢量：字体里这两个符号笔画细、各家字体字形不一，和字母键面放一起很突兀
            if (key.action == KeyAction.Shift && !splitMode) {
                drawShiftIcon(canvas, rect, textPaint.color)
                continue
            }
            if (key.action == KeyAction.Backspace) {
                drawBackspaceIcon(canvas, rect, textPaint.color)
                continue
            }
            val label = displayLabel(key)
            textPaint.textSize = labelSizePx(label)
            val maxW = rect.width() * 0.84f
            val measured = textPaint.measureText(label)
            if (measured > maxW && maxW > 0f) {
                textPaint.textSize = (textPaint.textSize * (maxW / measured)).coerceAtLeast(10f * density)
            }
            val isLetter = (key.action as? KeyAction.Text)?.char?.isLetter() == true
            val hint = if (isLetter && !showSwipeHints) null else upLabelOf(key)
            // 有角标的字母键：主字下移一点，给顶上居中的角标让出位置（豆包的排法）
            val shiftDown = if (hint != null && isLetter) 4 * density else 0f
            val textY = rect.centerY() - (textPaint.ascent() + textPaint.descent()) / 2 + shiftDown
            textPaint.getTextBounds(label, 0, label.length, glyphBounds)
            canvas.drawText(label, rect.centerX() - glyphBounds.exactCenterX(), textY, textPaint)
            if (hint != null) {
                if (isLetter) {
                    hintPaint.textAlign = Paint.Align.CENTER
                    canvas.drawText(hint, rect.centerX(), rect.top + 12 * density, hintPaint)
                    hintPaint.textAlign = Paint.Align.RIGHT
                } else {
                    canvas.drawText(hint, rect.right - 5 * density, rect.top + 13 * density, hintPaint)
                }
            }
        }
        drawSpaceRulerOverlay(canvas)
        drawGlideTrail(canvas)
    }

    private fun blendColor(base: Int, overlay: Int, ratio: Float): Int {
        val inv = 1f - ratio
        val r = (Color.red(base) * inv + Color.red(overlay) * ratio).toInt().coerceIn(0, 255)
        val g = (Color.green(base) * inv + Color.green(overlay) * ratio).toInt().coerceIn(0, 255)
        val b = (Color.blue(base) * inv + Color.blue(overlay) * ratio).toInt().coerceIn(0, 255)
        return Color.rgb(r, g, b)
    }

    private fun drawSpaceRulerOverlay(canvas: Canvas) {
        if (!spaceRuler.isActiveOrCancelled) return
        val cancelled = spaceRuler.phase == SpaceCandidateRuler.Phase.CANCELLED
        val activeSlot = spaceRuler.activeSlotIndex
        val slots = spaceRuler.slots
        if (slots.isEmpty()) return

        val inactiveFill = if (cancelled) {
            blendColor(palette.keySpecial, palette.background, 0.45f)
        } else {
            blendColor(palette.key, palette.accent, 0.20f)
        }
        val inactiveBorder = if (cancelled) palette.border else palette.accent
        val inactiveText = if (cancelled) palette.hint else palette.accentText
        val eff = if (isHexActive) hexPathEffect else null
        rulerFillPaint.pathEffect = eff
        rulerBorderPaint.pathEffect = eff
        rulerBadgePaint.textSize = 16f * density

        for (i in slots.indices) {
            val slot = slots[i]
            val isHit = !cancelled && slot.candidateIndex == activeSlot
            rulerFillPaint.color = if (isHit) palette.accent else inactiveFill
            rulerBorderPaint.color = if (isHit) palette.accent else inactiveBorder
            rulerBadgePaint.color = if (isHit) palette.onAccent else inactiveText

            val badge = if (cancelled && slot.isSpace) {
                "×"
            } else {
                SpaceCandidateRuler.circledBadge(slot.candidateIndex)
            }

            if (isHexActive) {
                val path = hexPaths.getOrNull(slot.keyIndex) ?: continue
                val cell = hexCells.getOrNull(slot.keyIndex) ?: continue
                canvas.drawPath(path, rulerFillPaint)
                canvas.drawPath(path, rulerBorderPaint)
                val by = cell.cy - (rulerBadgePaint.ascent() + rulerBadgePaint.descent()) * 0.5f
                canvas.drawText(badge, cell.cx, by, rulerBadgePaint)
            } else {
                val kb = keyBounds.getOrNull(slot.keyIndex) ?: continue
                rulerRect.set(kb.rect)
                canvas.drawRoundRect(rulerRect, keyRadiusPx, keyRadiusPx, rulerFillPaint)
                canvas.drawRoundRect(rulerRect, keyRadiusPx, keyRadiusPx, rulerBorderPaint)
                val by = rulerRect.centerY() - (rulerBadgePaint.ascent() + rulerBadgePaint.descent()) * 0.5f
                canvas.drawText(badge, rulerRect.centerX(), by, rulerBadgePaint)
            }
        }
    }

    private fun drawGlideTrail(canvas: Canvas) {
        if (!glideTrailEnabled) return
        val now = android.os.SystemClock.uptimeMillis()
        val active = glideActive && glideCount >= 2
        val fading = !active && trailCount >= 2 && now < trailFadeEndMs
        if (!active && !fading) {
            if (trailCount > 0 && now >= trailFadeEndMs) {
                trailCount = 0
                trailFadeEndMs = 0L
            }
            return
        }

        val xs = if (active) glideX else trailX
        val ys = if (active) glideY else trailY
        val ts = if (active) glideT else trailT
        val count = if (active) glideCount else trailCount
        val fadeFactor = if (fading) {
            val dur = (trailFadeEndMs - trailFadeStartMs).coerceAtLeast(1L).toFloat()
            ((trailFadeEndMs - now).toFloat() / dur).coerceIn(0f, 1f)
        } else {
            1f
        }

        val latestT = ts[count - 1]
        val cutoffT = latestT - GLIDE_TRAIL_WINDOW_MS
        var startIdx = count - 2
        while (startIdx > 0 && ts[startIdx] > cutoffT) {
            startIdx--
        }

        val accent = palette.accent
        val r = Color.red(accent)
        val g = Color.green(accent)
        val b = Color.blue(accent)
        val maxStroke = 6.5f * density
        val minStroke = 1.6f * density
        val segCount = (count - 1 - startIdx).coerceAtLeast(1)

        for (i in startIdx until count - 1) {
            val progress = ((i - startIdx + 1).toFloat() / segCount.toFloat()).coerceIn(0f, 1f)
            val ageAlpha = if (active) {
                val age = (latestT - ts[i + 1]).coerceAtLeast(0L).toFloat()
                (1f - age / GLIDE_TRAIL_WINDOW_MS).coerceIn(0.08f, 1f)
            } else {
                progress
            }
            val alpha = (210f * progress * ageAlpha * fadeFactor).toInt().coerceIn(0, 255)
            if (alpha <= 2) continue
            glideTrailPaint.color = Color.argb(alpha, r, g, b)
            glideTrailPaint.strokeWidth = minStroke + (maxStroke - minStroke) * progress
            canvas.drawLine(xs[i], ys[i], xs[i + 1], ys[i + 1], glideTrailPaint)
        }

        if (fading) {
            postInvalidateOnAnimation()
        }
    }

    private fun drawHexKeys(canvas: Canvas) {
        for (i in hexCells.indices) {
            val cell = hexCells[i]
            val path = hexPaths.getOrNull(i) ?: continue
            val kb = keyBounds.getOrNull(i) ?: continue
            val key = cell.key
            val rect = kb.rect

            hexFillPaint.color = when {
                key === highlightKey -> keyPressedColor
                key.isAccent -> palette.keyAccent
                key.action == KeyAction.Shift && (shifted || shiftLocked) -> keyPressedColor
                key.isSpecial -> keySpecialColor
                else -> keyColor
            }
            if (palette.keyShadow != 0) {
                hexShadowPaint.color = palette.keyShadow
                canvas.save()
                canvas.translate(0f, density)
                canvas.drawPath(path, hexShadowPaint)
                canvas.restore()
            }
            canvas.drawPath(path, hexFillPaint)
            if (palette.keyBorder != 0) {
                hexBorderPaint.color = palette.keyBorder
                canvas.drawPath(path, hexBorderPaint)
            }

            textPaint.color = when {
                key.isAccent -> palette.onAccent
                key.isSpecial -> palette.keySpecialText
                else -> palette.keyText
            }

            val isLetter = (key.action as? KeyAction.Text)?.char?.isLetter() == true
            val rawHint = if (isLetter && !showSwipeHints) null else upLabelOf(key)
            val hideCapsHint = shiftLocked && key.action == KeyAction.Shift && key.upFunc == "caps_lock"
            val hint = if (hideCapsHint) null else rawHint
            val hexWidthScale = (rect.width() / (58f * density)).coerceIn(0.58f, 1.0f)

            // 尖顶六边形上角标居中置于上尖帽内，避免被斜边裁切；2 字顶标下移到较宽处防切角
            if (hint != null) {
                val hintY = cell.cy - cell.ry * if (hint.length >= 2) 0.44f else 0.56f
                drawHexHint(canvas, hint, cell.cx, hintY, rect.width(), hexWidthScale)
            }

            when {
                key.action == KeyAction.SwitchLang ->
                    drawHexLangKey(
                        canvas,
                        cell,
                        rect,
                        hexWidthScale,
                        hasUpHint = hint != null,
                        hasLongUpHint = (hint?.length ?: 0) >= 2,
                    )
                key.action == KeyAction.SwitchScheme ->
                    drawHexSchemeKey(canvas, cell, rect, hexWidthScale)
                key.action == KeyAction.Space && spaceLabel.isNotEmpty() && isHexLetters -> {
                    smallPaint.textSize = 12 * density * hexWidthScale
                    val maxW = rect.width() * 0.78f
                    val measured = smallPaint.measureText(spaceLabel)
                    if (measured > maxW && measured > 0f) smallPaint.textSize *= maxW / measured
                    val shiftDown = if (hint != null) cell.ry * 0.16f else 0f
                    smallPaint.getTextBounds(spaceLabel, 0, spaceLabel.length, glyphBounds)
                    val textY = cell.cy - (smallPaint.ascent() + smallPaint.descent()) / 2f + shiftDown
                    canvas.drawText(spaceLabel, cell.cx - glyphBounds.exactCenterX(), textY, smallPaint)
                    smallPaint.textSize = 12 * density
                }
                key.action == KeyAction.Shift && !splitMode -> {
                    val shiftScale = hexWidthScale * if (hint != null) 0.88f else 1f
                    val shiftCy = if (hint != null) cell.cy + cell.ry * 0.08f else cell.cy
                    canvas.save()
                    canvas.translate(0f, shiftCy - cell.cy)
                    canvas.scale(shiftScale, shiftScale, cell.cx, cell.cy)
                    drawShiftIcon(canvas, rect, textPaint.color)
                    canvas.restore()
                }
                key.action == KeyAction.Backspace ->
                    drawBackspaceIcon(canvas, rect, textPaint.color)
                else -> {
                    val label = displayLabel(key)
                    textPaint.textSize = labelSizePx(label) * hexWidthScale
                    val maxW = rect.width() * 0.78f
                    val measured = textPaint.measureText(label)
                    if (measured > maxW && measured > 0f) textPaint.textSize *= maxW / measured
                    val shiftDown = if (hint != null) cell.ry * if (hint.length >= 2) 0.16f else 0.10f else 0f
                    val textY = cell.cy - (textPaint.ascent() + textPaint.descent()) / 2 + shiftDown
                    textPaint.getTextBounds(label, 0, label.length, glyphBounds)
                    canvas.drawText(label, cell.cx - glyphBounds.exactCenterX(), textY, textPaint)
                }
            }
        }
    }

    private fun drawHexHint(canvas: Canvas, text: String, cx: Float, baselineY: Float, rectWidth: Float, widthScale: Float) {
        val savedSize = hintPaint.textSize
        val savedAlign = hintPaint.textAlign
        hintPaint.textAlign = Paint.Align.CENTER
        hintPaint.textSize = (if (text.length >= 2) 8.5f else 10.5f) * density * widthScale
        val maxW = rectWidth * 0.72f
        val measured = hintPaint.measureText(text)
        if (measured > maxW && measured > 0f) {
            hintPaint.textSize *= maxW / measured
        }
        canvas.drawText(text, cx, baselineY, hintPaint)
        hintPaint.textSize = savedSize
        hintPaint.textAlign = savedAlign
    }

    private fun drawHexSchemeKey(
        canvas: Canvas,
        cell: HexCell,
        rect: RectF,
        widthScale: Float,
    ) {
        val (major, minor) = if (activeChineseSchemaId == "mohu_zrm") "自" to "虎" else "虎" to "自"
        if (!schemeSwitchAvailable) {
            val savedAlpha = textPaint.alpha
            textPaint.alpha = 120
            textPaint.textSize = 16 * density * widthScale
            drawCentered(canvas, major, rect, textPaint)
            textPaint.alpha = savedAlpha
            return
        }
        textPaint.textSize = 16 * density * widthScale
        canvas.drawText(
            major,
            rect.left + rect.width() * 0.22f,
            cell.cy - (textPaint.ascent() + textPaint.descent()) / 2f,
            textPaint,
        )
        smallPaint.textSize = 10.5f * density * widthScale
        canvas.drawText(
            minor,
            rect.left + rect.width() * 0.56f,
            cell.cy + cell.ry * 0.28f,
            smallPaint,
        )
        smallPaint.textSize = 12 * density
    }

    private fun drawHexLangKey(
        canvas: Canvas,
        cell: HexCell,
        rect: RectF,
        widthScale: Float,
        hasUpHint: Boolean,
        hasLongUpHint: Boolean = false,
    ) {
        val (major, minor) = if (englishMode) "英" to "中" else "中" to "英"
        val yOffset = when {
            hasLongUpHint -> cell.ry * 0.17f
            hasUpHint -> cell.ry * 0.12f
            else -> 0f
        }
        textPaint.textSize = 16 * density * widthScale
        canvas.drawText(
            major,
            rect.left + rect.width() * 0.22f,
            cell.cy + yOffset - (textPaint.ascent() + textPaint.descent()) / 2f,
            textPaint,
        )
        smallPaint.textSize = 10.5f * density * widthScale
        canvas.drawText(
            minor,
            rect.left + rect.width() * 0.56f,
            cell.cy + yOffset + cell.ry * 0.28f,
            smallPaint,
        )
        smallPaint.textSize = 12 * density
    }

    private val iconPaint = KeyIcons.strokePaint(density)
    private val iconPath = android.graphics.Path()

    private fun drawShiftIcon(canvas: Canvas, rect: RectF, color: Int) {
        iconPaint.color = color
        KeyIcons.drawShift(canvas, rect.centerX(), rect.centerY(), density, shifted, shiftLocked, iconPaint, iconPath)
    }

    private fun drawBackspaceIcon(canvas: Canvas, rect: RectF, color: Int) {
        iconPaint.color = color
        KeyIcons.drawBackspace(canvas, rect.centerX(), rect.centerY(), density, iconPaint, iconPath)
    }

    /** 有编码且方案支持分词：⇧ 这一格临时当「分词」用（发 [splitChar]） */
    private val splitMode get() = composing && splitChar != null

    private fun displayLabel(key: KeyDef): String {
        if (key.action == KeyAction.Enter) {
            // 有编码时回车上屏编码原文，键面写「确定」（两家相同）
            if (composing) return "确定"
            enterLabel?.let { return it }
        }
        if (key.action == KeyAction.Shift) {
            if (splitMode) return "分词"
            if (shiftLocked) return "⇪"
        }
        val action = key.action
        val ch = key.textFor(englishMode)
        // 标点键：键面随模式显示中英形态（布局里写的是 ASCII）
        if (ch != null && !ch.isLetterOrDigit()) {
            return Punct.display(ch, chinesePunct)
        }
        // 字母键面：中文模式大写、英文模式小写（键面本身就是模式提示）；英文下按 ⇧ 变大写
        val upper = !englishMode || shifted || shiftLocked
        return if (upper && action is KeyAction.Text && action.char.isLetter()) {
            key.label.uppercase()
        } else {
            key.label
        }
    }

    /** 两个字以上的功能键（换行 / 发送 / 分词 / 123）字号收小，免得挤出键帽 */
    private fun labelSizePx(label: String): Float =
        (if (label.length >= 2) 16 else 20) * density

    private val smallPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = hintColor
        textSize = 12 * density
    }

    private fun drawCentered(canvas: Canvas, text: String, rect: RectF, paint: Paint) {
        paint.getTextBounds(text, 0, text.length, glyphBounds)
        val y = rect.centerY() - (paint.ascent() + paint.descent()) / 2
        canvas.drawText(text, rect.centerX() - glyphBounds.exactCenterX(), y, paint)
    }

    /**
     * 中英键：键面同时写「中」「英」，左上大字、右下小字，**当前模式那个字**在前面用正文色，
     * 另一个用提示色（两家的做法）。用户一眼看出现在在哪，也知道点了会去哪。
     */
    private fun drawLangKey(canvas: Canvas, rect: RectF) {
        val (major, minor) = if (englishMode) "英" to "中" else "中" to "英"
        textPaint.textSize = 17 * density
        canvas.drawText(
            major,
            rect.left + rect.width() * 0.18f,
            rect.top + rect.height() * 0.50f,
            textPaint,
        )
        smallPaint.textSize = 11 * density
        canvas.drawText(
            minor,
            rect.left + rect.width() * 0.52f,
            rect.top + rect.height() * 0.80f,
            smallPaint,
        )
        smallPaint.textSize = 12 * density
    }

    /**
     * 当前跟踪的手指。快打时常是「上一指未抬、下一指已落」（rollover）：只认第一指的话，
     * 第二指整次按键都丢了。做法同 AOSP LatinIME——新手指落下时把上一指的按压按单击收尾，
     * 改跟新手指；之后只看这根手指的事件，已收尾的那根抬起时不再处理。
     */
    private var activePointerId = MotionEvent.INVALID_POINTER_ID

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (sideTouch) {
            // 侧栏滚动只跟第一指，其余手指的落下/抬起忽略
            if (event.actionMasked != MotionEvent.ACTION_POINTER_DOWN &&
                event.actionMasked != MotionEvent.ACTION_POINTER_UP
            ) {
                handleSideTouch(event)
            }
            return true
        }
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                val side = sideRect
                if (side != null && sideCount > 0 && side.contains(event.x, event.y)) {
                    startSideTouch(event)
                    return true
                }
                startPress(event.getPointerId(0), event.x, event.y, event.eventTime)
            }
            MotionEvent.ACTION_POINTER_DOWN -> {
                // 上一指正处在手势里（气泡选字、空格移光标、退格扩选/连删、长按、英文滑行）时不打断它
                if (pressedKey != null && gestureInProgress()) {
                    KeyDropStats.global.record(KeyDropStats.Reason.SECOND_FINGER_IGNORED)
                    return true
                }
                val i = event.actionIndex
                if (pressedKey != null) {
                    val prevIdx = event.findPointerIndex(activePointerId)
                    if (prevIdx >= 0) {
                        finishPress(event.getX(prevIdx), event.getY(prevIdx), event.eventTime)
                    } else {
                        finishPress()
                    }
                }
                // 落在左侧符号列：那里不是键（占位空白），按键位找会命中同行最近的数字键、打错字。
                // 侧列滚动只认单指，这根手指忽略
                val side = sideRect
                if (side != null && sideCount > 0 && side.contains(event.getX(i), event.getY(i))) {
                    activePointerId = MotionEvent.INVALID_POINTER_ID
                    return true
                }
                startPress(event.getPointerId(i), event.getX(i), event.getY(i), event.eventTime)
            }
            MotionEvent.ACTION_MOVE -> {
                val i = event.findPointerIndex(activePointerId)
                if (i >= 0) {
                    if ((glideEligible || isHexActive) && !popupManager.isPopupShown) {
                        val hCount = event.historySize
                        for (h in 0 until hCount) {
                            movePress(
                                event.getHistoricalX(i, h),
                                event.getHistoricalY(i, h),
                                event.getHistoricalEventTime(h),
                                allowPreview = false,
                            )
                        }
                    }
                    movePress(event.getX(i), event.getY(i), event.eventTime, allowPreview = true)
                }
            }
            MotionEvent.ACTION_POINTER_UP -> {
                val idx = event.actionIndex
                if (event.getPointerId(idx) == activePointerId) {
                    finishPress(event.getX(idx), event.getY(idx), event.eventTime)
                    activePointerId = MotionEvent.INVALID_POINTER_ID
                }
            }
            MotionEvent.ACTION_UP -> {
                if (event.getPointerId(0) == activePointerId) {
                    finishPress(event.x, event.y, event.eventTime)
                }
                activePointerId = MotionEvent.INVALID_POINTER_ID
            }
            MotionEvent.ACTION_CANCEL -> {
                if (glideActive) listener?.onGlideCancel()
                resetGlideState(clearTrail = true)
                glideCancelledOutOfBounds = false
                if (pressedKey != null) KeyDropStats.global.record(KeyDropStats.Reason.CANCEL_ACTION)
                cancelPress()
                activePointerId = MotionEvent.INVALID_POINTER_ID
            }
        }
        return true
    }

    private fun gestureInProgress(): Boolean =
        glideActive || popupManager.isPopupShown || swipeShown || spaceSwipeActive ||
            spaceRuler.isActiveOrCancelled ||
            backspaceGesture.isEngaged || hexClassifier.isGestureActive ||
            qwertyGlideGate.isGlideActive || qwertyGlideGate.isSwipePreviewShown || longPressFired

    private fun resetGlideState(clearTrail: Boolean) {
        glideEligible = false
        glideActive = false
        glideCount = 0
        lastGlidePreviewAt = 0L
        qwertyGlideGate.reset()
        if (clearTrail) {
            trailCount = 0
            trailFadeEndMs = 0L
            trailFadeStartMs = 0L
        }
    }

    private fun appendGlidePoint(x: Float, y: Float, tMs: Long, force: Boolean = false) {
        if (glideCount >= GLIDE_MAX_POINTS) return
        if (!force && glideCount > 0) {
            val prevX = glideX[glideCount - 1]
            val prevY = glideY[glideCount - 1]
            val prevT = glideT[glideCount - 1]
            val d2 = (x - prevX) * (x - prevX) + (y - prevY) * (y - prevY)
            if (d2 < 4f && (tMs - prevT) < 16L) return
        }
        if (glideCount >= glideX.size) {
            val nextCap = minOf(glideX.size * 2, GLIDE_MAX_POINTS)
            glideX = glideX.copyOf(nextCap)
            glideY = glideY.copyOf(nextCap)
            glideT = glideT.copyOf(nextCap)
        }
        glideX[glideCount] = x
        glideY[glideCount] = y
        glideT[glideCount] = tMs
        glideCount++
    }

    private fun startPress(pointerId: Int, x: Float, y: Float, eventTimeMs: Long = android.os.SystemClock.uptimeMillis()) {
        activePointerId = pointerId
        lastY = y
        downX = x
        downY = y
        downTimeMs = eventTimeMs
        swipeShown = false
        swipeArmed = false
        optionsAction = null
        longPressFired = false
        spaceSwipeActive = false
        hexCursorGestureNotified = false
        enterLongPressPreviewPending = false
        lastStepX = x
        hexTapCancelled = false
        glideCancelledOutOfBounds = false
        hexClassifier.reset()
        spaceRuler.reset()
        resetGlideState(clearTrail = false)
        val hexIndex = if (isHexActive) {
            HexGeometry.nearestHex(
                hexCells,
                x,
                y,
                legalMask = effectiveHexLegalMask,
                oddTailBrake = effectiveHexOddTailBrake,
                letterOffsetsPx = effectiveHexCalibrationOffsetsPx,
            )
        } else -1
        val bounds = if (isHexActive) keyBounds.getOrNull(hexIndex) else findBounds(x, y)
        pressedHexCell = if (isHexActive) hexCells.getOrNull(hexIndex) else null
        pressedKey = bounds?.key
        pressedRect = bounds?.rect
        val key = bounds?.key
        if (isGlideModeActive && isGlideLetterKey(key)) {
            glideEligible = true
            glideShiftMode = when {
                shiftLocked -> GlideShiftMode.LOCKED
                shifted -> GlideShiftMode.ONCE
                else -> GlideShiftMode.NONE
            }
            lastGlidePreviewAt = eventTimeMs
            if (!isHexActive && key != null) {
                qwertyGlideGate.onDown(
                    x = x,
                    y = y,
                    tMs = eventTimeMs,
                    isTopRow = isQwertyTopRowKey(key),
                    hasSwipeUp = upLabelOf(key) != null,
                    swipeSymbolsEnabled = swipeSymbolsEnabled,
                )
            }
        }
        val rulerEligible = spaceRulerEligible &&
            layer == KeyboardLayer.LETTERS &&
            key?.action == KeyAction.Space &&
            spaceRulerCandidateCount >= 2
        var rulerArmed = false
        if (rulerEligible) {
            val rowKeys = ArrayList<SpaceCandidateRuler.KeySpan>(8)
            var rowBottom = bounds.rect.bottom
            if (isHexActive && pressedHexCell != null) {
                val targetRow = pressedHexCell!!.row
                for (i in hexCells.indices) {
                    val c = hexCells[i]
                    if (c.row != targetRow) continue
                    rowKeys += SpaceCandidateRuler.KeySpan(
                        keyIndex = i,
                        left = c.bounds.left,
                        right = c.bounds.right,
                        isSpace = c.key.action == KeyAction.Space,
                    )
                    if (c.bounds.bottom > rowBottom) rowBottom = c.bounds.bottom
                }
            } else {
                val spaceCy = bounds.rect.centerY()
                val rowTol = rowHeightPx * 0.5f
                for (i in keyBounds.indices) {
                    val kb = keyBounds[i]
                    if (abs(kb.rect.centerY() - spaceCy) > rowTol) continue
                    rowKeys += SpaceCandidateRuler.KeySpan(
                        keyIndex = i,
                        left = kb.rect.left,
                        right = kb.rect.right,
                        isSpace = kb.key.action == KeyAction.Space,
                    )
                    if (kb.rect.bottom > rowBottom) rowBottom = kb.rect.bottom
                }
            }
            rulerArmed = spaceRuler.onDown(
                x = x,
                y = y,
                rowKeys = rowKeys,
                direction = SpaceCandidateRuler.resolveDirection(isHexActive, oneHandMode),
                candidateCount = spaceRulerCandidateCount,
                rowBottom = rowBottom,
                viewHeight = height.toFloat(),
                density = density,
            )
        }
        if (isHexActive && key != null && key.action != KeyAction.Backspace) {
            hexClassifier.onDown(
                x = x,
                y = y,
                tMs = eventTimeMs,
                isTopRow = pressedHexCell?.row == 0,
                hasSwipeUp = upLabelOf(key) != null,
                glideEligible = glideEligible,
                isSpaceKey = key.action == KeyAction.Space,
                lrGesture = hexLrGesture,
                spaceCursorEnabled = if (rulerArmed) false else spaceSwipeEnabled,
                swipeSymbolsEnabled = swipeSymbolsEnabled,
                tapMarginPx = TapHit.margin(hexGapPx, touchSlopPx.toFloat()),
                hasSwipeDownCap = isHexLetters && !inSlotFocus && isLowerAsciiLetterKey(key),
                ratchetEnabled = isHexLetters,
                suppressRatchet = rulerArmed,
            )
        }
        // 高亮立刻改指新键（连击时上一键的延迟清除不会误伤：clearHighlight 已撤销）
        handler.removeCallbacks(clearHighlight)
        highlightKey = key
        highlightFrames = 0
        highlightAt = android.os.SystemClock.uptimeMillis()
        if (key != null) {
            feedback(key)
            if (previewEnabled && isTextLikeTap(key)) {
                onShowKeyPreview?.invoke(this, bounds.rect, displayLabel(key))
            }
            if (key.action == KeyAction.Backspace) {
                backspaceGesture.down(this, bounds.rect, x, y)
            }
            if (popupItems(key).isNotEmpty() || hasLongPressAction(key.action)) {
                handler.postDelayed(longPressRunnable, longPressDelayMs.toLong())
            }
        }
        invalidate()
    }

    private fun movePress(
        x: Float,
        y: Float,
        eventTimeMs: Long = android.os.SystemClock.uptimeMillis(),
        allowPreview: Boolean = true,
    ) {
        if (glideCancelledOutOfBounds) return
        val key = pressedKey ?: return
        lastY = y
        if (popupManager.isPopupShown) {
            if (optionsAction != null && !optionsMoved) {
                if (kotlin.math.abs(y - optionsAnchorY) < touchSlopPx) return
                optionsMoved = true
            }
            val prevIdx = popupManager.popupSelectedIndex()
            popupManager.updatePopupSelection(x, y)
            if (popupManager.popupSelectedIndex() != prevIdx) {
                KeyHaptics.tap(this, KeyHaptics.FeedbackKind.TICK)
            }
            return
        }
        if (longPressFired) return
        if (glideActive && isGlideOutOfBounds(y)) {
            cancelGlideOutOfBounds()
            return
        }
        val dy = downY - y
        val dx = x - downX

        // 全局统一空格按真实键帽刻度滑选（出现上滑预览气泡后让位给 amend_jump）
        if (spaceRuler.phase != SpaceCandidateRuler.Phase.INACTIVE && !swipeShown) {
            val rEvents = spaceRuler.onMove(x, y)
            if (rEvents.isNotEmpty()) {
                for (ev in rEvents) {
                    when (ev) {
                        is SpaceCandidateRuler.Event.Activated -> {
                            cancelTimers()
                            popupManager.dismissAll()
                            onCancelKeyPreview?.invoke()
                            hexClassifier.reset()
                            swipeShown = false
                            swipeArmed = false
                            clearHexHighlight()
                            if (ev.slotIndex > 0) {
                                KeyHaptics.tap(this, KeyHaptics.FeedbackKind.TICK)
                            }
                        }
                        is SpaceCandidateRuler.Event.SlotChanged -> {
                            KeyHaptics.tap(this, KeyHaptics.FeedbackKind.TICK)
                        }
                        SpaceCandidateRuler.Event.HitBoundary -> {
                            KeyHaptics.tap(this, KeyHaptics.FeedbackKind.BOUNDARY)
                        }
                        is SpaceCandidateRuler.Event.CancelStateChanged,
                        is SpaceCandidateRuler.Event.Committed,
                        SpaceCandidateRuler.Event.Cancelled -> Unit
                    }
                    onSpaceRulerEvent?.invoke(ev, pressedRect)
                }
                invalidate()
            }
            if (spaceRuler.isActiveOrCancelled) return
        }

        // 蜂巢统一手势分类器（排除退格键）：统一处理上滑数字/符号、英文滑行无缝交接、
        // 任意位置画圈棘轮旋钮与左右直滑（cursor / delete_restore / off）。
        if (isHexActive && key.action != KeyAction.Backspace) {
            if (hypot(dx, dy) > touchSlopPx) {
                cancelTimers()
            }
            val cell = pressedHexCell
            val margin = TapHit.margin(hexGapPx, touchSlopPx.toFloat())
            val leftStartKey = cell != null && !HexGeometry.withinTapZone(cell, x, y, margin)
            val events = hexClassifier.onMove(x, y, eventTimeMs, leftStartKey)
            dispatchHexEvents(events, key, x, y, eventTimeMs, allowPreview)
            if (allowPreview && swipeShown && !popupManager.isPopupShown) {
                popupManager.moveSwipeBubble(y)
            }
            return
        }

        // QWERTY 滑行态与正北短直划数字/符号共存门控
        if (glideEligible && qwertyGlideGate.mode != QwertyGlideGate.Mode.IDLE) {
            if (hypot(dx, dy) > touchSlopPx) {
                cancelTimers()
            }
            val r = pressedRect
            val margin = TapHit.margin(keyGapPx, touchSlopPx.toFloat())
            val leftStartKey = r != null && !TapHit.withinTapZone(
                TapHit.Rect(r.left, r.top, r.right, r.bottom), x, y, margin,
            )
            val events = qwertyGlideGate.onMove(x, y, eventTimeMs, leftStartKey)
            dispatchQwertyGlideEvents(events, key, x, y, eventTimeMs, allowPreview)
            if (allowPreview && swipeShown && !popupManager.isPopupShown) {
                popupManager.moveSwipeBubble(y)
            }
            return
        }

        // 空格横向滑动：移动光标 / 句中改字游标（步进制，进入后不再出空格；刻度滑选激活资格存在时让位）。
        if (key.action == KeyAction.Space && spaceSwipeEnabled && spaceRuler.phase == SpaceCandidateRuler.Phase.INACTIVE) {
            if (!spaceSwipeActive && !swipeShown && abs(dx) > swipeActivatePx && abs(dx) > abs(dy)) {
                spaceSwipeActive = true
                cancelTimers()
                popupManager.dismissAll()
                onCancelKeyPreview?.invoke()
                onCursorGestureStart?.invoke()
                lastStepX = x
            }
            if (spaceSwipeActive) {
                val steps = ((x - lastStepX) / cursorStepPx).toInt()
                if (steps != 0) {
                    listener?.onCursorMove(steps)
                    lastStepX += steps * cursorStepPx
                }
                return
            }
        }

        // 退格：点按 / 连删 / 左滑扩选 / 上滑双选项都在 BackspaceGesture 里
        if (key.action == KeyAction.Backspace) {
            backspaceGesture.move(x, y)
            if (backspaceGesture.isEngaged) return
        }

        // 上滑副字符：往上一动就从键位长出一体式气泡（上半副字符、下半主字符），过阈值副字符
        // 变强调色，抬手才上屏——上滑途中看得见要出什么，滑过头了退回来还能反悔
        val upLabel = upLabelOf(key)
        if (swipeSymbolsEnabled && upLabel != null) {
            if (!swipeShown && dy > swipeActivatePx && dy > abs(dx)) {
                val rect = pressedRect ?: return
                swipeShown = true
                cancelTimers()
                onCancelKeyPreview?.invoke()
                popupManager.showSwipeBubble(rect, displayLabel(key), upLabel, y)
            }
            if (swipeShown) {
                val armed = dy > swipeThresholdPx
                val margin = TapHit.margin(keyGapPx, touchSlopPx.toFloat())
                if (!armed && abs(dx) > margin && abs(dx) > abs(dy)) {
                    swipeShown = false
                    swipeArmed = false
                    popupManager.dismissAll()
                    onCancelKeyPreview?.invoke()
                    KeyDropStats.global.record(KeyDropStats.Reason.DRIFT_CANCEL)
                    cancelPress()
                    return
                }
                popupManager.moveSwipeBubble(y)
                if (armed != swipeArmed) {
                    swipeArmed = armed
                    popupManager.setSwipeArmed(armed)
                    if (armed) KeyHaptics.tap(this, KeyHaptics.FeedbackKind.TICK)
                }
                return
            }
        }
        // 滑出键位即取消（判据以按下的键为准、带键缝一半 + touchSlop 的容差）
        val r = pressedRect ?: return
        if (TapHit.shouldCancelOnMove(
                TapHit.Rect(r.left, r.top, r.right, r.bottom),
                x,
                y,
                TapHit.margin(keyGapPx, touchSlopPx.toFloat()),
                dyUp = dy,
                swipeThresholdPx = swipeThresholdPx,
            )
        ) {
            KeyDropStats.global.record(KeyDropStats.Reason.DRIFT_CANCEL)
            cancelPress()
        }
    }

    private fun clearHexHighlight() {
        if (highlightKey != null) {
            handler.removeCallbacks(clearHighlight)
            finishHighlight()
            invalidate()
        }
    }

    private fun dispatchHexEvents(
        events: List<HexGestureClassifier.Event>,
        key: KeyDef,
        x: Float,
        y: Float,
        eventTimeMs: Long,
        allowPreview: Boolean,
    ) {
        if (events.isEmpty()) return
        var pendingStepDelta = 0
        for (event in events) {
            when (event) {
                is HexGestureClassifier.Event.SwipeUpPreview -> {
                    val rect = pressedRect ?: continue
                    val upLabel = upLabelOf(key) ?: continue
                    cancelTimers()
                    if (!swipeShown) {
                        swipeShown = true
                        onCancelKeyPreview?.invoke()
                        popupManager.showSwipeBubble(rect, displayLabel(key), upLabel, y)
                    }
                    popupManager.moveSwipeBubble(y)
                    if (event.armed != swipeArmed) {
                        swipeArmed = event.armed
                        popupManager.setSwipeArmed(event.armed)
                        if (event.armed) KeyHaptics.tap(this, KeyHaptics.FeedbackKind.TICK)
                    }
                }
                HexGestureClassifier.Event.SwipeUpCancel -> {
                    swipeShown = false
                    swipeArmed = false
                    popupManager.dismissAll()
                }
                HexGestureClassifier.Event.SwipeUpCommit -> {
                    val swipeFunc = key.upFunc
                    val swipeChar = if (swipeFunc == null) key.swipeFor(englishMode) else null
                    cancelPress()
                    if (swipeFunc != null) {
                        performUpFunc(swipeFunc)
                        resetSingleShift(key)
                    } else if (swipeChar != null) {
                        listener?.onKeyAction(swipeUpAction(key, swipeChar), shifted = false)
                        resetSingleShift(key)
                    }
                }
                is HexGestureClassifier.Event.SwipeDownCapPreview -> {
                    val rect = pressedRect ?: continue
                    val ch = (key.action as? KeyAction.Text)?.char ?: continue
                    cancelTimers()
                    if (!swipeShown) {
                        swipeShown = true
                        onCancelKeyPreview?.invoke()
                        popupManager.showSwipeBubble(rect, displayLabel(key), ch.uppercaseChar().toString(), y)
                    }
                    popupManager.moveSwipeBubble(y)
                    if (event.armed != swipeArmed) {
                        swipeArmed = event.armed
                        popupManager.setSwipeArmed(event.armed)
                        if (event.armed) KeyHaptics.tap(this, KeyHaptics.FeedbackKind.TICK)
                    }
                }
                HexGestureClassifier.Event.SwipeDownCapCancel -> {
                    swipeShown = false
                    swipeArmed = false
                    popupManager.dismissAll()
                }
                HexGestureClassifier.Event.SwipeDownCapCommit -> {
                    val ch = (key.action as? KeyAction.Text)?.char
                    cancelPress()
                    if (ch != null) {
                        listener?.onKeyAction(KeyAction.Text(ch), shifted = true)
                        resetSingleShift(key)
                    }
                }
                is HexGestureClassifier.Event.RatchetStart -> {
                    cancelTimers()
                    popupManager.dismissAll()
                    onCancelKeyPreview?.invoke()
                    clearHexHighlight()
                    if (!isHexLetters) continue
                    if (!hexCursorGestureNotified) {
                        hexCursorGestureNotified = true
                        onCursorGestureStart?.invoke()
                    }
                    pendingStepDelta += event.delta
                }
                is HexGestureClassifier.Event.RatchetStep -> {
                    if (!isHexLetters) continue
                    pendingStepDelta += event.delta
                }
                is HexGestureClassifier.Event.CursorStep -> {
                    cancelTimers()
                    popupManager.dismissAll()
                    onCancelKeyPreview?.invoke()
                    if (!hexCursorGestureNotified) {
                        hexCursorGestureNotified = true
                        onCursorGestureStart?.invoke()
                    }
                    clearHexHighlight()
                    pendingStepDelta += event.delta
                }
                HexGestureClassifier.Event.DeleteLeft -> {
                    cancelPress()
                    KeyHaptics.tap(this, KeyHaptics.FeedbackKind.ACTION_KEY)
                    listener?.onHexDeleteLeft()
                }
                HexGestureClassifier.Event.RestoreRight -> {
                    cancelPress()
                    KeyHaptics.tap(this, KeyHaptics.FeedbackKind.ACTION_KEY)
                    listener?.onHexRestoreRight()
                }
                HexGestureClassifier.Event.GlideStart -> {
                    cancelTimers()
                    popupManager.dismissAll()
                    onCancelKeyPreview?.invoke()
                    clearHexHighlight()
                    copyGlidePointsFromBuffer(hexClassifier.bufferedCount) { dx, dy, dt ->
                        hexClassifier.copyBufferedPoints(dx, dy, dt)
                    }
                    glideActive = true
                    if (isGlideOutOfBounds(y)) {
                        cancelGlideOutOfBounds()
                        return
                    }
                    invalidate()
                }
                HexGestureClassifier.Event.GlideMove -> {
                    appendGlidePoint(x, y, eventTimeMs, force = false)
                    if (allowPreview && glidePreviewEnabled && glideCount >= 4 &&
                        eventTimeMs - lastGlidePreviewAt >= GLIDE_PREVIEW_INTERVAL_MS
                    ) {
                        lastGlidePreviewAt = eventTimeMs
                        glideLayoutSpec?.let { spec ->
                            listener?.onGlidePreview(spec, glideX, glideY, glideT, glideCount, glideShiftMode)
                        }
                    }
                    invalidate()
                }
                HexGestureClassifier.Event.GlideCommit -> commitActiveGlide(x, y, eventTimeMs)
                HexGestureClassifier.Event.TapCommit -> {
                    val skipTap = longPressFired || popupManager.isPopupShown
                    val sampleCell = if (!skipTap && isHexLetters && !inSlotFocus && isLowerAsciiLetterKey(key)) pressedHexCell else null
                    val sampleX = downX
                    val sampleY = downY
                    val sampleT = downTimeMs
                    if (skipTap) cancelPress() else finishTapPress()
                    if (!skipTap) {
                        if (sampleCell != null) {
                            val ch = (key.action as KeyAction.Text).char
                            listener?.onHexLetterTapSample(
                                ch = ch,
                                touchX = sampleX,
                                touchY = sampleY,
                                cellCx = sampleCell.cx,
                                cellCy = sampleCell.cy,
                                cellRx = sampleCell.rx,
                                cellRy = sampleCell.ry,
                                eventTimeMs = sampleT,
                            )
                        }
                        handleKey(key)
                    }
                }
                HexGestureClassifier.Event.CancelTap -> {
                    hexTapCancelled = true
                    cancelTimers()
                    popupManager.dismissAll()
                    onCancelKeyPreview?.invoke()
                    clearHexHighlight()
                }
            }
        }
        if (pendingStepDelta != 0) {
            listener?.onCursorMove(pendingStepDelta)
        }
    }

    private fun dispatchQwertyGlideEvents(
        events: List<QwertyGlideGate.Event>,
        key: KeyDef,
        x: Float,
        y: Float,
        eventTimeMs: Long,
        allowPreview: Boolean,
    ) {
        if (events.isEmpty()) return
        for (event in events) {
            when (event) {
                is QwertyGlideGate.Event.SwipeUpPreview -> {
                    val rect = pressedRect ?: continue
                    val upLabel = upLabelOf(key) ?: continue
                    cancelTimers()
                    if (!swipeShown) {
                        swipeShown = true
                        onCancelKeyPreview?.invoke()
                        popupManager.showSwipeBubble(rect, displayLabel(key), upLabel, y)
                    }
                    popupManager.moveSwipeBubble(y)
                    if (event.armed != swipeArmed) {
                        swipeArmed = event.armed
                        popupManager.setSwipeArmed(event.armed)
                        if (event.armed) KeyHaptics.tap(this, KeyHaptics.FeedbackKind.TICK)
                    }
                }
                QwertyGlideGate.Event.SwipeUpCancel -> {
                    swipeShown = false
                    swipeArmed = false
                    popupManager.dismissAll()
                }
                QwertyGlideGate.Event.SwipeUpCommit -> {
                    val swipeChar = key.swipeFor(englishMode)
                    cancelPress()
                    if (swipeChar != null) {
                        listener?.onKeyAction(swipeUpAction(key, swipeChar), shifted = false)
                        resetSingleShift(key)
                    }
                }
                QwertyGlideGate.Event.GlideStart -> {
                    cancelTimers()
                    popupManager.dismissAll()
                    onCancelKeyPreview?.invoke()
                    clearHexHighlight()
                    copyGlidePointsFromBuffer(qwertyGlideGate.bufferedCount) { dx, dy, dt ->
                        qwertyGlideGate.copyBufferedPoints(dx, dy, dt)
                    }
                    glideActive = true
                    if (isGlideOutOfBounds(y)) {
                        cancelGlideOutOfBounds()
                        return
                    }
                    invalidate()
                }
                QwertyGlideGate.Event.GlideMove -> {
                    appendGlidePoint(x, y, eventTimeMs, force = false)
                    if (allowPreview && glidePreviewEnabled && glideCount >= 4 &&
                        eventTimeMs - lastGlidePreviewAt >= GLIDE_PREVIEW_INTERVAL_MS
                    ) {
                        lastGlidePreviewAt = eventTimeMs
                        glideLayoutSpec?.let { spec ->
                            listener?.onGlidePreview(spec, glideX, glideY, glideT, glideCount, glideShiftMode)
                        }
                    }
                    invalidate()
                }
                QwertyGlideGate.Event.GlideCommit -> commitActiveGlide(x, y, eventTimeMs)
                QwertyGlideGate.Event.TapCommit -> {
                    val skipTap = longPressFired || popupManager.isPopupShown
                    if (skipTap) cancelPress() else finishTapPress()
                    if (!skipTap) handleKey(key)
                }
                QwertyGlideGate.Event.CancelTap -> {
                    cancelTimers()
                    popupManager.dismissAll()
                    onCancelKeyPreview?.invoke()
                    clearHexHighlight()
                }
            }
        }
    }

    private fun commitActiveGlide(finalX: Float, finalY: Float, eventTimeMs: Long) {
        if (!finalX.isNaN() && !finalY.isNaN()) {
            appendGlidePoint(finalX, finalY, eventTimeMs, force = true)
        }
        val spec = glideLayoutSpec
        val count = glideCount
        val shiftMode = glideShiftMode
        // Snapshot trajectory into fade-out trail buffer so trail smoothly dissolves after lift.
        if (glideTrailEnabled && count >= 2) {
            if (trailX.size < count) {
                trailX = FloatArray(count)
                trailY = FloatArray(count)
                trailT = LongArray(count)
            }
            System.arraycopy(glideX, 0, trailX, 0, count)
            System.arraycopy(glideY, 0, trailY, 0, count)
            System.arraycopy(glideT, 0, trailT, 0, count)
            trailCount = count
            val now = android.os.SystemClock.uptimeMillis()
            trailFadeStartMs = now
            trailFadeEndMs = now + GLIDE_TRAIL_FADE_MS
        }
        val commitX = glideX.copyOf(count)
        val commitY = glideY.copyOf(count)
        val commitT = glideT.copyOf(count)
        resetGlideState(clearTrail = false)
        if (shifted && !shiftLocked) {
            shifted = false
            autoShifted = false
        }
        cancelPress()
        if (spec != null && count >= 2) {
            listener?.onGlideCommit(spec, commitX, commitY, commitT, count, shiftMode)
        }
        postInvalidateOnAnimation()
    }

    /** 当前手指抬起（或被下一指顶替）：按本次按压的状态决定发什么 */
    private fun finishPress(
        finalX: Float = Float.NaN,
        finalY: Float = Float.NaN,
        eventTimeMs: Long = android.os.SystemClock.uptimeMillis(),
    ) {
        if (glideCancelledOutOfBounds) {
            glideCancelledOutOfBounds = false
            resetGlideState(clearTrail = true)
            cancelPress()
            return
        }
        if (enterLongPressPreviewPending) {
            enterLongPressPreviewPending = false
            resetGlideState(clearTrail = false)
            finishTapPress()
            return
        }
        optionsAction?.let { action ->
            val index = popupManager.popupSelectedIndex()?.takeIf { it != optionsInitial }
            optionsAction = null
            resetGlideState(clearTrail = false)
            cancelPress()
            listener?.onLongPressOption(action, index)
            return
        }
        val key = pressedKey
        if (spaceRuler.isActiveOrCancelled) {
            val rEvents = spaceRuler.onUp()
            val spaceRect = pressedRect
            cancelPress()
            for (ev in rEvents) {
                onSpaceRulerEvent?.invoke(ev, spaceRect)
            }
            invalidate()
            return
        }
        if (key?.action == KeyAction.Backspace) {
            resetGlideState(clearTrail = false)
            backspaceGesture.up()
            cancelPress()
            return
        }
        if (isHexActive && key != null && popupManager.isPopupShown && !swipeShown) {
            val selectedIdx = popupManager.popupSelectedIndex()
            if (selectedIdx == null && !longPressFired) {
                KeyDropStats.global.record(KeyDropStats.Reason.POPUP_CANCEL)
            }
            resetGlideState(clearTrail = false)
            cancelPress()
            if (selectedIdx != null) {
                dispatchPopupSelection(key, selectedIdx)
            }
            return
        }
        if (isHexActive && key != null && hexClassifier.mode != HexGestureClassifier.Mode.IDLE) {
            val ux = if (finalX.isNaN()) downX else finalX
            val uy = if (finalY.isNaN()) downY else finalY
            val cell = pressedHexCell
            val margin = TapHit.margin(hexGapPx, touchSlopPx.toFloat())
            val leftStartKey = cell != null && !HexGeometry.withinTapZone(cell, ux, uy, margin)
            val events = hexClassifier.onUp(ux, uy, eventTimeMs, leftStartKey)
            val wasTapCancelled = hexTapCancelled
            if (events.isEmpty()) {
                resetGlideState(clearTrail = false)
                cancelPress()
                return
            }
            if (events.all {
                    it == HexGestureClassifier.Event.CancelTap ||
                        it == HexGestureClassifier.Event.SwipeUpCancel ||
                        it == HexGestureClassifier.Event.SwipeDownCapCancel
                }
            ) {
                if (wasTapCancelled || events.contains(HexGestureClassifier.Event.CancelTap)) {
                    KeyDropStats.global.record(KeyDropStats.Reason.DRIFT_CANCEL)
                }
                resetGlideState(clearTrail = false)
                cancelPress()
                return
            }
            if (!events.contains(HexGestureClassifier.Event.GlideCommit)) {
                resetGlideState(clearTrail = false)
            }
            dispatchHexEvents(events, key, ux, uy, eventTimeMs, allowPreview = false)
            if (pressedKey != null) cancelPress()
            return
        }
        if (!isHexActive && key != null && popupManager.isPopupShown && !swipeShown &&
            qwertyGlideGate.mode != QwertyGlideGate.Mode.IDLE
        ) {
            qwertyGlideGate.reset()
        }
        if (!isHexActive && key != null && qwertyGlideGate.mode != QwertyGlideGate.Mode.IDLE) {
            val ux = if (finalX.isNaN()) downX else finalX
            val uy = if (finalY.isNaN()) downY else finalY
            val r = pressedRect
            val margin = TapHit.margin(keyGapPx, touchSlopPx.toFloat())
            val leftStartKey = r != null && !TapHit.withinTapZone(
                TapHit.Rect(r.left, r.top, r.right, r.bottom), ux, uy, margin,
            )
            val events = qwertyGlideGate.onUp(ux, uy, eventTimeMs, leftStartKey)
            if (events.all { it == QwertyGlideGate.Event.CancelTap || it == QwertyGlideGate.Event.SwipeUpCancel }) {
                if (events.contains(QwertyGlideGate.Event.CancelTap)) {
                    KeyDropStats.global.record(KeyDropStats.Reason.DRIFT_CANCEL)
                }
                resetGlideState(clearTrail = false)
                cancelPress()
                return
            }
            if (!events.contains(QwertyGlideGate.Event.GlideCommit)) {
                resetGlideState(clearTrail = false)
            }
            dispatchQwertyGlideEvents(events, key, ux, uy, eventTimeMs, allowPreview = false)
            if (pressedKey != null) cancelPress()
            return
        }
        if (glideActive) {
            commitActiveGlide(finalX, finalY, eventTimeMs)
            return
        }
        resetGlideState(clearTrail = false)
        val swipeFunc = if (swipeArmed) key?.upFunc else null
        val swipeChar = if (swipeArmed && swipeFunc == null) key?.swipeFor(englishMode) else null
        val selectedIdx = if (popupManager.isPopupShown) popupManager.popupSelectedIndex() else null
        val popupShown = popupManager.isPopupShown
        val skipTap = longPressFired || popupShown
        if (key != null && popupShown && selectedIdx == null && !longPressFired) {
            KeyDropStats.global.record(KeyDropStats.Reason.POPUP_CANCEL)
        }
        val wasSpaceSwipe = spaceSwipeActive
        val isNormalTap = swipeFunc == null && swipeChar == null && !wasSpaceSwipe && !skipTap && key != null
        if (isNormalTap) finishTapPress() else cancelPress()
        when {
            swipeFunc != null -> {
                performUpFunc(swipeFunc)
                resetSingleShift(key)
            }
            key != null && swipeChar != null -> {
                listener?.onKeyAction(swipeUpAction(key, swipeChar), shifted = false)
                resetSingleShift(key)
            }
            wasSpaceSwipe -> Unit
            key != null && selectedIdx != null -> {
                dispatchPopupSelection(key, selectedIdx)
            }
            key != null && !skipTap -> handleKey(key)
        }
    }

    /**
     * 上滑 / 长按气泡选中的符号转动作：ASCII 走引擎（标点转换、配对）；非 ASCII 字面字符
     * 引擎翻不出 VK，用 [KeyAction.Commit] 直接上屏（有编码时先顶首选）。
     */
    private fun symbolAction(c: Char): KeyAction = symbolActionFor(c, chinesePunct)

    private fun swipeUpAction(key: KeyDef, c: Char): KeyAction =
        if (key.action is KeyAction.Commit) KeyAction.Commit(c.toString()) else symbolAction(c)

    private fun upFuncLabel(name: String): String? = when (name) {
        "caps_lock" -> "⇪"
        "symbol_page" -> "符号"
        "symbol_layer" -> if (hexMode) "符号" else "全数"
        "amend_jump" -> if (composing) "改字" else null
        else -> name
    }

    /** 上滑角标 / 气泡上显示的文字：功能键上滑名或出厂的副字符（按当前中英标点形态；直出键保留 ASCII 原字符） */
    private fun upLabelOf(key: KeyDef): String? {
        if (key.upFunc == "symbol_page" && key.label == "符号") return "更多"
        key.upFunc?.let { return upFuncLabel(it) }
        val swipe = key.swipeFor(englishMode) ?: return null
        return if (key.action is KeyAction.Commit) swipe.toString() else Punct.display(swipe, chinesePunct)
    }

    /** 执行 Hex 功能键上滑动作 */
    private fun performUpFunc(name: String) {
        if (name == "caps_lock") {
            shiftLocked = !shiftLocked
            shifted = shiftLocked
            autoShifted = false
            invalidate()
        } else {
            listener?.onKeyFunc(name)
        }
    }

    private fun feedbackKindFor(key: KeyDef): KeyHaptics.FeedbackKind =
        if (key.isSpecial ||
            key.action == KeyAction.Space ||
            key.action == KeyAction.Backspace ||
            key.action == KeyAction.Enter ||
            key.action == KeyAction.Shift ||
            key.action == KeyAction.SwitchLang ||
            key.action == KeyAction.SwitchScheme ||
            key.action == KeyAction.SwitchSymbols ||
            key.action == KeyAction.SymbolPage ||
            key.action == KeyAction.NumberPad
        ) {
            KeyHaptics.FeedbackKind.ACTION_KEY
        } else {
            KeyHaptics.FeedbackKind.TEXT_KEY
        }

    /** 按下反馈：震动（按操作重量分级）+ 按键音，各自受开关控制 */
    private fun feedback(
        key: KeyDef,
        kind: KeyHaptics.FeedbackKind = feedbackKindFor(key),
    ) {
        KeyHaptics.tap(this, kind)
        if (soundEnabled) {
            // 系统自带四种键音按键型分发（空格/退格/回车有各自的音色），与系统键盘一致
            val fx = when (key.action) {
                KeyAction.Space -> android.media.AudioManager.FX_KEYPRESS_SPACEBAR
                KeyAction.Backspace -> android.media.AudioManager.FX_KEYPRESS_DELETE
                KeyAction.Enter -> android.media.AudioManager.FX_KEYPRESS_RETURN
                else -> android.media.AudioManager.FX_KEYPRESS_STANDARD
            }
            // -1 = 跟随系统触摸音量
            audioManager.playSoundEffect(fx, -1f)
        }
    }

    private fun repeatHaptic() {
        pressedKey?.let { feedback(it, KeyHaptics.FeedbackKind.TICK) }
    }

    private fun cancelTimers() {
        handler.removeCallbacks(longPressRunnable)
    }

    /**
     * 清手势状态；高亮另按最小可见时长延迟清除（见 [highlightKey]）。
     * 已满时长的直接清，未满的补足剩余毫秒——快点慢点都恰好亮一下。
     */
    private fun clearPressed() {
        pressedKey = null
        pressedRect = null
        pressedHexCell = null
        if (highlightKey != null) {
            val shown = android.os.SystemClock.uptimeMillis() - highlightAt
            if (shown >= MIN_HIGHLIGHT_MS) {
                finishHighlight()
            } else {
                handler.postDelayed(clearHighlight, MIN_HIGHLIGHT_MS - shown)
            }
        }
        invalidate()
    }

    /** 正常点击抬手：保留根层预览气泡进入驻留 + 柔和淡出。 */
    private fun finishTapPress() {
        spaceRuler.reset()
        swipeShown = false
        swipeArmed = false
        backspaceGesture.cancel()
        hexClassifier.reset()
        qwertyGlideGate.reset()
        hexTapCancelled = false
        hexCursorGestureNotified = false
        enterLongPressPreviewPending = false
        cancelTimers()
        popupManager.dismissAll()
        onReleaseKeyPreview?.invoke()
        clearPressed()
    }

    /** 手势接管或取消：0ms 秒撤根层预览气泡、刻度浮标并清空瞬态按压。 */
    private fun cancelPress() {
        val hadRuler = spaceRuler.isActiveOrCancelled
        spaceRuler.reset()
        swipeShown = false
        swipeArmed = false
        backspaceGesture.cancel()
        hexClassifier.reset()
        qwertyGlideGate.reset()
        hexTapCancelled = false
        hexCursorGestureNotified = false
        enterLongPressPreviewPending = false
        cancelTimers()
        popupManager.dismissAll()
        onCancelKeyPreview?.invoke()
        if (hadRuler) {
            onSpaceRulerEvent?.invoke(SpaceCandidateRuler.Event.Cancelled, null)
            invalidate()
        }
        clearPressed()
    }

    /** 对外入口：隐藏键盘、切换面板、拖动单手条宽度时统一清理瞬态按压与气泡。 */
    fun cancelTransientUi() {
        if (glideActive) listener?.onGlideCancel()
        resetGlideState(clearTrail = true)
        glideCancelledOutOfBounds = false
        cancelPress()
        activePointerId = MotionEvent.INVALID_POINTER_ID
    }

    /**
     * 命中的键。蜂巢模式按归一化椭圆 Voronoi 归最近六边形中心；矩形模式落在键缝、占位空白或边缘
     * 留白里时，归到矩形边距离最近的键（见 [TapHit.nearest]）。
     */
    private fun findBounds(x: Float, y: Float): KeyBounds? {
        if (isHexActive) {
            return keyBounds.getOrNull(
                HexGeometry.nearestHex(
                    hexCells,
                    x,
                    y,
                    legalMask = effectiveHexLegalMask,
                    oddTailBrake = effectiveHexOddTailBrake,
                    letterOffsetsPx = effectiveHexCalibrationOffsetsPx,
                ),
            )
        }
        keyBounds.firstOrNull { it.rect.contains(x, y) }?.let { return it }
        val i = TapHit.nearest(tapRects, x, y)
        if (i < 0) return null
        KeyDropStats.global.tally(KeyDropStats.Reason.GAP_SNAP)
        return keyBounds[i]
    }

    private fun findKey(x: Float, y: Float): KeyDef? = findBounds(x, y)?.key

    /**
     * 自动首字母大写（英文模式句首 / 输入框开头，由 Service 按 `getCursorCapsMode` 判定）。
     * 给的是**单次** Shift：键面变大写，打一个字母后复位，和用户按一次 ⇧ 一样。
     * 条件消失（删回了句中、挪了光标）时只撤回自己给的那次，用户手按的 ⇧ 不动。
     */
    fun setAutoCaps(on: Boolean) {
        if (shiftLocked || layer != KeyboardLayer.LETTERS) return
        when {
            on && !shifted -> {
                shifted = true
                autoShifted = true
            }
            !on && autoShifted -> {
                shifted = false
                autoShifted = false
            }
            else -> return
        }
        invalidate()
    }

    /**
     * If a single-shot auto-shift is active, consume it for a queued post-glide letter replay
     * whose captured `shifted` flag was `false` before the preceding replayed punctuation ran.
     */
    fun consumeAutoShiftForReplay(): Boolean {
        if (layer != KeyboardLayer.LETTERS || shiftLocked || !shifted || !autoShifted) return false
        shifted = false
        autoShifted = false
        invalidate()
        return true
    }

    /**
     * 切换布局层（EditorInfo 场景感知 / 符号键共用入口）。
     * [returnTo]：进数字键盘时记下「←」回哪一层。
     */
    fun setLayer(newLayer: KeyboardLayer, returnTo: KeyboardLayer = KeyboardLayer.LETTERS) {
        if (newLayer == KeyboardLayer.NUMBER) {
            numberReturnLayer = if (hexMode) KeyboardLayer.LETTERS else returnTo
        }
        if (layer == newLayer) return
        if (glideActive) listener?.onGlideCancel()
        resetGlideState(clearTrail = true)
        cancelPress()
        activePointerId = MotionEvent.INVALID_POINTER_ID
        layer = newLayer
        if (newLayer != KeyboardLayer.LETTERS) {
            nextKeyLegalMask = 0
            hexOddTailBrake = false
        }
        listener?.onHexCalibrationDiscard()
        resetSideScroll()
        shifted = false
        shiftLocked = false
        autoShifted = false
        reloadLayout()
    }

    /** 字母层的 123 键是否先进九宫数字页（由字母层 switch_symbols 点按覆盖与当前布局决定） */
    var numberPad9 = true

    /** 切到九宫数字页并记住当前所在层，便于点「返回」回到原层 */
    fun openNumberPad() {
        val returnLayer = if (layer == KeyboardLayer.NUMBER) numberReturnLayer else layer
        setLayer(KeyboardLayer.NUMBER, returnTo = returnLayer)
    }

    /** 设置里改了布局相关项（底行排法、数字页默认）：按当前设置重取键位 */
    fun refreshLayout() = reloadLayout()

    private fun reloadLayout() {
        cancelSpaceRuler()
        updateHexPathEffect()
        rows = layoutProvider(layer)
        requestLayout()
        if (width > 0) {
            rebuildBounds(width)
        }
        invalidate()
    }

    // ── 无障碍 ──────────────────────────────────────────────────────
    // 键是 Canvas 画的，系统看不见：每个键报成一个虚拟节点（读屏念键名、双击即按），
    // uiautomator 也因此能按文字找到键。按下走 [handleKey]，与手指点按同一条路。

    // 左列各格也报成节点（id 从 [SIDE_A11Y_BASE] 起，只报露在列里的格）：符号念「左列·符号」，
    // 齿轮格念「自定义」
    private val a11y = object : androidx.customview.widget.ExploreByTouchHelper(this) {
        override fun getVirtualViewAt(x: Float, y: Float): Int {
            val side = sideRect
            if (side != null && side.contains(x, y)) {
                return sideIndexAt(y).takeIf { it >= 0 }?.let { SIDE_A11Y_BASE + it } ?: INVALID_ID
            }
            if (isHexActive) {
                val i = HexGeometry.nearestHex(hexCells, x, y)
                return if (i in keyBounds.indices) i else INVALID_ID
            }
            return keyBounds.indexOfFirst { it.rect.contains(x, y) }.takeIf { it >= 0 } ?: INVALID_ID
        }

        override fun getVisibleVirtualViews(ids: MutableList<Int>) {
            keyBounds.indices.forEach(ids::add)
            val side = sideRect ?: return
            for (i in 0 until sideCount) {
                val cell = sideCell(side, i)
                if (cell.bottom > side.top && cell.top < side.bottom) ids += SIDE_A11Y_BASE + i
            }
        }

        override fun onPopulateNodeForVirtualView(id: Int, node: androidx.core.view.accessibility.AccessibilityNodeInfoCompat) {
            if (id >= SIDE_A11Y_BASE) {
                populateSideNode(id - SIDE_A11Y_BASE, node)
                return
            }
            val kb = keyBounds.getOrNull(id)
            if (kb == null) {
                // 键位刚重排、旧 id 失效：给个空壳，ExploreByTouchHelper 要求边界非空
                node.contentDescription = ""
                node.setBoundsInParent(android.graphics.Rect(0, 0, 1, 1))
                return
            }
            node.className = android.widget.Button::class.java.name
            node.contentDescription = a11yLabel(kb.key)
            node.text = a11yLabel(kb.key)
            val r = android.graphics.Rect()
            kb.rect.roundOut(r)
            node.setBoundsInParent(r)
            node.addAction(androidx.core.view.accessibility.AccessibilityNodeInfoCompat.ACTION_CLICK)
        }

        override fun onPerformActionForVirtualView(id: Int, action: Int, arguments: android.os.Bundle?): Boolean {
            if (action != androidx.core.view.accessibility.AccessibilityNodeInfoCompat.ACTION_CLICK) return false
            if (id >= SIDE_A11Y_BASE) {
                if (id - SIDE_A11Y_BASE !in 0 until sideCount) return false
                clickSide(id - SIDE_A11Y_BASE)
                return true
            }
            val key = keyBounds.getOrNull(id)?.key ?: return false
            handleKey(key)
            invalidate()
            invalidateVirtualView(id)
            return true
        }
    }

    init {
        androidx.core.view.ViewCompat.setAccessibilityDelegate(this, a11y)
        a11yAttached = true
    }

    private fun populateSideNode(i: Int, node: androidx.core.view.accessibility.AccessibilityNodeInfoCompat) {
        val side = sideRect
        val label = sideItems.getOrNull(i)?.let { "左列·$it" }
        if (side == null || label == null) {
            node.contentDescription = ""
            node.setBoundsInParent(android.graphics.Rect(0, 0, 1, 1))
            return
        }
        // 滚到一半露出的格按露出的部分报，不越出左列
        val cell = sideCell(side, i)
        cell.intersect(side)
        node.className = android.widget.Button::class.java.name
        node.contentDescription = label
        val r = android.graphics.Rect()
        cell.roundOut(r)
        node.setBoundsInParent(r)
        node.addAction(androidx.core.view.accessibility.AccessibilityNodeInfoCompat.ACTION_CLICK)
    }

    override fun dispatchHoverEvent(event: MotionEvent): Boolean =
        a11y.dispatchHoverEvent(event) || super.dispatchHoverEvent(event)

    /** 读屏念的键名：功能键说它做什么，字符键念键面上的那个字 */
    private fun a11yLabel(key: KeyDef): String = when (key.action) {
        KeyAction.Shift -> when {
            splitMode -> "分词"
            shiftLocked -> "大写锁定"
            shifted -> "上档，已开"
            else -> "上档"
        }
        KeyAction.Backspace -> "删除"
        KeyAction.Space -> "空格"
        KeyAction.SwitchLang -> "中英切换"
        KeyAction.SwitchScheme -> when {
            !schemeSwitchAvailable -> "未安装魔虎自然码词库"
            activeChineseSchemaId == "mohu_zrm" -> "切换为虎码"
            else -> "切换为魔虎自然码"
        }
        KeyAction.SymbolPage -> "符号"
        KeyAction.NumberPad -> "数字键盘"
        else -> displayLabel(key)
    }

    private fun handleKey(key: KeyDef) {
        when (key.action) {
            KeyAction.Shift -> {
                if (splitMode) {
                    splitChar?.let { listener?.onKeyAction(KeyAction.Text(it), shifted = false) }
                    return
                }
                // 允许中文编码期间点按 / 锁定 ⇧ 输入大写字母，进入虎码内联 CapSpan（如 MyRpc / wfjgGitHub）。
                val now = android.os.SystemClock.uptimeMillis()
                autoShifted = false
                when {
                    shiftLocked -> {
                        shiftLocked = false
                        shifted = false
                    }
                    // 双击（300ms 内二连击）→ 大写锁定
                    shifted && now - lastShiftTapTime < 300 -> shiftLocked = true
                    else -> shifted = !shifted
                }
                lastShiftTapTime = now
                invalidate()
            }
            KeyAction.SwitchSymbols -> {
                if (layer == KeyboardLayer.LETTERS && numberPad9 && !isHexActive) {
                    setLayer(KeyboardLayer.NUMBER, returnTo = KeyboardLayer.LETTERS)
                    return
                }
                setLayer(
                    when (layer) {
                        KeyboardLayer.LETTERS -> KeyboardLayer.SYMBOLS
                        KeyboardLayer.SYMBOLS -> KeyboardLayer.LETTERS
                        KeyboardLayer.NUMBER -> if (hexMode) KeyboardLayer.LETTERS else numberReturnLayer
                    },
                )
            }
            // 九宫页上的「123」：去 123 全键盘数字页（九宫作默认时的互切键，见 LayoutTweaks）
            KeyAction.NumberPad ->
                if (layer == KeyboardLayer.NUMBER) {
                    setLayer(KeyboardLayer.SYMBOLS)
                } else {
                    val ret = if (hexMode && layer == KeyboardLayer.SYMBOLS) KeyboardLayer.LETTERS else layer
                    setLayer(KeyboardLayer.NUMBER, returnTo = ret)
                }
            else -> {
                // 逗号句号合一键：英文模式点按改出句点
                val action = key.textFor(englishMode)
                    ?.takeIf { it != (key.action as? KeyAction.Text)?.char }
                    ?.let { KeyAction.Text(it) }
                    ?: key.action
                listener?.onKeyAction(action, shifted || shiftLocked)
                resetSingleShift(key)
            }
        }
    }

    /** 单次 Shift：出字后自动复位（锁定态保持）；长按气泡选字与点按同一规则 */
    private fun resetSingleShift(key: KeyDef?) {
        if (shifted && !shiftLocked && key != null && isTextLikeTap(key)) {
            shifted = false
            autoShifted = false
            invalidate()
        }
    }

    private fun isTextLikeTap(key: KeyDef): Boolean =
        !key.isSpecial && (
            key.action is KeyAction.Text ||
                (key.action is KeyAction.Commit && key.action.text.length <= 2)
            )
}

/**
 * 上滑 / 长按气泡符号 → 动作。ASCII 走引擎；非 ASCII 字面字符引擎翻不出 VK，直接上屏。
 * 中文标点关闭时，字面的全角引号退回半角 `"`（与同一排 h 键经引擎出半角保持对称）。
 */
internal fun symbolActionFor(c: Char, chinesePunct: Boolean): KeyAction = when {
    c.code < 0x80 -> KeyAction.Text(c)
    c == '”' || c == '“' -> if (chinesePunct) KeyAction.Commit(c.toString()) else KeyAction.Text('"')
    else -> KeyAction.Commit(c.toString())
}
