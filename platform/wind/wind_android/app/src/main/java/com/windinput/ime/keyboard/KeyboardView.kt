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
import com.windinput.ime.keyboard.keymap.KeyOutput
import com.windinput.ime.keyboard.keymap.KeyTemplate
import com.windinput.ime.keyboard.keymap.KeymapMerge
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

        /** Hex 全局左滑退格的一步：[firstStep] = 本次左滑的首次触发（用于锁定编码态，避免跨过预编辑误删宿主文本） */
        fun onHexSwipeDelete(firstStep: Boolean) = onKeyAction(KeyAction.Backspace, false)

        /** 有没有可恢复的删除；没有时退格下滑不进恢复（照旧是单击 / 连删） */
        fun canRestoreDeleted(): Boolean = false

        /** 用户键位覆盖里的功能动作（下滑 / 上滑绑定 select_all、paste 等，名字见 KeymapMerge） */
        fun onKeyFunc(name: String) = Unit

        /** 九宫格左列第 [index] 条读法被点（锁定这一段的拼音） */
        fun onSideReading(index: Int) = Unit

        /** 用户键位覆盖里的短语（keymap.toml 的 phrase = 命令短语的编码）；宿主查短语库后上屏 */
        fun onKeyPhrase(code: String) = Unit

        /** 功能键长按（空格 → 按设置切输入法 / 语音；中英键弹不出菜单时退到这里） */
        fun onKeyLongPress(action: KeyAction)

        /**
         * 功能键长按的竖排菜单：手指不抬、上移选、抬手定（中英键：各方案 + 切换输入法）。
         * null = 没有菜单，长按走 [onKeyLongPress]。
         */
        fun longPressOptions(action: KeyAction): KeyOptions? = null

        /** 菜单抬手：[index] 是手指停住的那项；停在初始项或没滑进菜单为 null（作罢） */
        fun onLongPressOption(action: KeyAction, index: Int?) = Unit

        /**
         * 点了左列最底下的「自定义」格（见 [sideCustomize] / [letterSideCustomize]）。
         * [t9] = 九宫格拼音的标点列（否则是数字键盘那一列）。
         */
        fun onSideCustomize(t9: Boolean) = Unit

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
    }

    /** 长按菜单的内容：[selected] 为初始选中（通常是当前状态，如当前方案） */
    data class KeyOptions(val labels: List<String>, val selected: Int)

    var listener: Listener? = null

    /** 布局来源，缺省内置；Service 注入 LayoutRepository 后走 TOML + 覆盖解析 */
    var layoutProvider: (KeyboardLayer) -> List<List<KeyDef>> = { l ->
        if (hexMode && l == KeyboardLayer.LETTERS) KeyboardLayouts.hex else KeyboardLayouts.rows(l)
    }
        set(value) {
            field = value
            reloadLayout()
        }

    /** Hex 5·5 蜂巢布局开关（仅 LETTERS 层生效，SYMBOLS / NUMBER 保持矩形布局） */
    var hexMode: Boolean = false
        set(value) {
            if (field == value) return
            field = value
            if (!value) PanelScaffold.activeKeyboardHeightPx = 0
            reloadLayout()
        }

    private val isHexActive: Boolean get() = hexMode && layer == KeyboardLayer.LETTERS


    /** 按键音开关（设置项 ui.android.sound）；音量随系统 */
    var soundEnabled = false

    /** 按键预览气泡开关（设置项 ui.android.key_preview） */
    var previewEnabled = false

    /**
     * 长按判定时长（设置项 ui.android.long_press_delay）。退格连删的起始延迟与它
     * **共用**：两者在用户感知里是同一件事——「按住多久算按住」，分开配只会互相打架。
     */
    var longPressDelayMs = 300

    /** 空格横滑移光标 / 退格左滑扩选 / 上滑副字符 三个手势的开关（设置项 ui.android.gesture_*） */
    var spaceSwipeEnabled = true

    /** 长按空格有没有动作（设置项 ui.android.space_long_press ≠ none）；做什么由 Service 决定 */
    var spaceLongPressEnabled = false
    var backspaceSwipeEnabled = true
    var swipeSymbolsEnabled = true

    /** 英文滑行输入开关（仅英文模式字母层生效；支持 26 键、蜂巢 5·5 与单手模式；默认滑行优先） */
    var glideTypingEnabled = true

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

    /**
     * 九宫格拼音（字母层换成九宫格时）左列的标点。与 [sideSymbols] 分开：数字键盘那一列是
     * 数字框的符号（可配），这一列是中文常用标点，两层来回切时各显示各的。
     */
    var letterSideSymbols: List<String> = emptyList()
        set(value) {
            if (field == value) return
            field = value
            resetSideScroll()
        }

    /**
     * 九宫格打字时左列改列拼音读法（逐段选拼音，核心 `leading_readings` 给的 label）。非空时
     * 盖过 [letterSideSymbols]，点一格回调 [Listener.onSideReading]；不打字时宿主置空，列回标点。
     */
    var sideReadings: List<String> = emptyList()
        set(value) {
            if (field == value) return
            field = value
            resetSideScroll()
            invalidate()
        }

    /** 左列此刻列的是读法（不是符号） */
    private val showingReadings get() = layer == KeyboardLayer.LETTERS && sideReadings.isNotEmpty()

    /**
     * 此刻左列画哪一份：九宫格打字时是读法，字母层（九宫格拼音）其余时候用 [letterSideSymbols]，
     * 其余层用 [sideSymbols]
     */
    private val sideItems get() = when {
        showingReadings -> sideReadings
        layer == KeyboardLayer.LETTERS -> letterSideSymbols
        else -> sideSymbols
    }

    /** 「自定义」格：数字键盘那一列看 [sideCustomize]，九宫格拼音的标点列看 [letterSideCustomize]（列读法时不带） */
    private val sideCustomizeOn get() =
        if (layer == KeyboardLayer.LETTERS) letterSideCustomize && !showingReadings else sideCustomize

    /** 九宫格拼音的标点列最底下是否带「自定义」格 */
    var letterSideCustomize = false
        set(value) {
            if (field == value) return
            field = value
            resetSideScroll()
        }

    /** 左列最底下是否带一格「自定义」（齿轮，点开设置页；数字框带，电话框不带） */
    var sideCustomize = false
        set(value) {
            if (field == value) return
            field = value
            resetSideScroll()
        }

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
    private val cursorStepPx = KeyboardDimens.CURSOR_STEP_DP * density

    /** 键面字号倍率（外观里调）；几何变了整个输入视图重建，构造时取一次 */
    private val labelScale = KeyboardDimens.geometry.labelScale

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
        textSize = 11 * density * labelScale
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

    /** 左列的格数：符号 + 末尾的「自定义」格 */
    private val sideCount get() = sideItems.size + if (sideCustomizeOn) 1 else 0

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
    private val glyphPainter = GlyphPainter()
    private val touchSlopPx = android.view.ViewConfiguration.get(context).scaledTouchSlop
    private var pressedKey: KeyDef? = null
    private var pressedRect: RectF? = null
    private var pressedHexCell: HexCell? = null

    /** 蜂巢模式下手指已漂出点按容差区（抬手不再补单击，但继续等待水平划动激活全局退格/恢复） */
    private var hexTapCancelled = false

    /** 本次 Hex 左滑退格尚未触发过第一步（用于通知 Service 锁定编码态） */
    private var hexDeleteFirstStep = true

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

    /** 上滑的一体式气泡已长出（本次按压改由气泡决定上屏什么） */
    private var swipeShown = false

    /** 上滑已过阈值：抬手上屏副字符 */
    private var swipeArmed = false

    /** 下滑手势（仅用户键位覆盖里绑了下滑的键）：已开始 / 已过阈值（抬手才执行，滑回去可反悔） */
    private var swipeDownShown = false
    private var swipeDownArmed = false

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
    private var lastStepX = 0f

    // ── 英文滑行手势状态（FUTO 优先：仅英文模式字母层生效，复用缓冲零分配） ──
    private var glideLayoutSpec: GlideGeometry.LayoutSpec? = null
    private var glideEligible = false
    private var glideActive = false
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
        get() = glideTypingEnabled && englishMode && layer == KeyboardLayer.LETTERS && glideLayoutSpec != null

    private fun isGlideLetterKey(key: KeyDef?): Boolean {
        val ch = (key?.action as? KeyAction.Text)?.char ?: return false
        return ch in 'a'..'z'
    }

    /** 蜂巢布局全局左滑删除 / 右滑恢复手势机（与空格移光标共存：空格开着移光标时留给光标，其余键走全局划动） */
    private val hexSwipe = HexSwipeMachine(
        activatePx = 34f * density,
        stepPx = 30f * density,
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
        feedback = { pressedKey?.let { feedback(it) } },
    )

    private val handler = Handler(Looper.getMainLooper())

    /** 长按已触发（抬手时不再补发单击） */
    private var longPressFired = false

    private val longPressRunnable = Runnable {
        val key = pressedKey ?: return@Runnable
        val rect = pressedRect ?: return@Runnable
        val popup = popupChars(key)
        if (popup.isNotEmpty()) {
            popupManager.dismissPreview()
            // 气泡里显示中英形态，抬手时按**下标**映回布局里的 ASCII 字符再喂引擎
            popupManager.showPopup(
                rect,
                popup.map { Punct.display(it, chinesePunct) },
                key.popupInitialIndex(englishMode),
            )
            repeatHaptic()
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
                popupManager.dismissPreview()
                popupManager.showMenu(rect, options.labels, options.selected)
            } else {
                listener?.onKeyLongPress(key.action)
            }
        }
    }

    private fun hasLongPressAction(action: KeyAction): Boolean =
        action == KeyAction.SwitchLang || (action == KeyAction.Space && spaceLongPressEnabled)

    /** 长按气泡的字符集，字母键是「大写 | 符号 | 小写」，见 [KeyDef.popupChars] */
    private fun popupChars(key: KeyDef): String = key.popupChars(englishMode)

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
            )
        } else {
            KeyboardDimens.keyboardHeightPx(density, rows.size)
        }
        if (layer == KeyboardLayer.LETTERS) {
            PanelScaffold.activeKeyboardHeightPx = if (isHexActive) height else 0
        }
        setMeasuredDimension(width, height)
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        rebuildBounds(w, h)
    }

    override fun onDetachedFromWindow() {
        if (glideActive) listener?.onGlideCancel()
        resetGlideState(clearTrail = true)
        backspaceGesture.cancel()
        hexSwipe.reset()
        hexTapCancelled = false
        hexDeleteFirstStep = true
        popupManager.dismissAll()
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
        val boxes = if (isHexActive) {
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
        val spec = GlideGeometry.buildLayoutSpec(boxes, isHex = isHexActive)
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
            val sym = sideItems.getOrNull(i)
            if (sym != null) {
                // 读法可能长到 6 个字母（zhuang），放不下就按列宽缩字号
                textPaint.textSize = 18 * density
                val room = cell.width() - 4 * inset
                val w = textPaint.measureText(sym)
                if (w > room && w > 0f) textPaint.textSize *= room / w
                drawCentered(canvas, sym, cell, textPaint)
            } else {
                glyphPainter.draw(canvas, PanelIcon.Glyph.SETTINGS, cell.centerX(), cell.centerY(), 20 * density, palette.icon)
            }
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
        KeyHaptics.tap(this)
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

    /** 左列第 [index] 格被点（手指或读屏）：符号原样上屏，「自定义」格开设置页 */
    private fun clickSide(index: Int) {
        if (showingReadings) {
            if (index in sideReadings.indices) listener?.onSideReading(index)
            return
        }
        val sym = sideItems.getOrNull(index)
        if (sym != null) {
            listener?.onKeyAction(KeyAction.Commit(sym), shifted = false)
        } else if (sideCustomizeOn && index == sideItems.size) {
            listener?.onSideCustomize(t9 = layer == KeyboardLayer.LETTERS)
        }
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
                drawCentered(canvas, spaceLabel, rect, smallPaint)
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
            // 预编辑次选（R7）的上滑仅在空格 / 中英键藏着：常驻一个「次选」角标在空白功能键上没意义
            val hideCandidateHint = (key.action == KeyAction.Space || key.action == KeyAction.SwitchLang) &&
                (key.upOut as? KeyOutput.Func)?.name in CANDIDATE_SWIPES
            val hint = if (isLetter && !showSwipeHints || hideCandidateHint) null else upLabelOf(key)
            val downHint = if (isLetter && !showSwipeHints) null else downLabelOf(key)
            // 有角标的字母键：主字下移一点，给顶上居中的角标让出位置（豆包的排法）
            val shiftDown = if (hint != null && isLetter) 4 * density else 0f
            val textY = rect.centerY() - (textPaint.ascent() + textPaint.descent()) / 2 + shiftDown
            // 水平按**字形包围盒**居中，而不是按字符前进宽度居中：全角标点「，」「。」的
            // 字形挤在字模左下角，按前进宽度居中会明显偏左（真机反馈的就是这个）。
            // 竖向仍按 ascent/descent 居中——按包围盒居竖向会让 q 与 a 的基线上下乱跳。
            textPaint.getTextBounds(label, 0, label.length, glyphBounds)
            canvas.drawText(label, rect.centerX() - glyphBounds.exactCenterX(), textY, textPaint)
            // 副字符角标（按当前模式显示中英形态）：字母键在顶上居中（豆包、微信都这么排，
            // 一眼扫过去数字行就是一排 1–0），其余键仍在右上角；字母键的角标受开关控制
            if (downHint != null) {
                hintPaint.textAlign = Paint.Align.CENTER
                canvas.drawText(downHint, rect.centerX(), rect.bottom - 5 * density, hintPaint)
                hintPaint.textAlign = Paint.Align.RIGHT
            }
            if (hint != null) {
                val text = hint
                if (isLetter) {
                    hintPaint.textAlign = Paint.Align.CENTER
                    canvas.drawText(text, rect.centerX(), rect.top + 12 * density, hintPaint)
                    hintPaint.textAlign = Paint.Align.RIGHT
                } else {
                    canvas.drawText(text, rect.right - 5 * density, rect.top + 13 * density, hintPaint)
                }
            }
        }
        drawGlideTrail(canvas)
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
            val hideCandidateHint = (key.action == KeyAction.Space || key.action == KeyAction.SwitchLang) &&
                (key.upOut as? KeyOutput.Func)?.name in CANDIDATE_SWIPES
            val rawHint = if (isLetter && !showSwipeHints || hideCandidateHint) null else upLabelOf(key)
            val hint = if (shiftLocked && isHexShiftLockSwipe(key)) null else rawHint
            val downHint = if (isLetter && !showSwipeHints) null else downLabelOf(key)
            val hexWidthScale = (rect.width() / (58f * density)).coerceIn(0.75f, 1.0f)

            // 尖顶六边形上下角标居中置于上下尖帽内，避免被斜边裁切；2 字顶标下移到较宽处防切角
            if (hint != null) {
                val hintY = cell.cy - cell.ry * if (hint.length >= 2) 0.44f else 0.56f
                drawHexHint(canvas, hint, cell.cx, hintY, hexWidthScale)
            }
            if (downHint != null) {
                drawHexHint(canvas, downHint, cell.cx, cell.cy + cell.ry * 0.62f, hexWidthScale)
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
                key.action == KeyAction.Space && spaceLabel.isNotEmpty() -> {
                    smallPaint.textSize = 12 * density * labelScale * hexWidthScale
                    val maxW = rect.width() * 0.78f
                    val measured = smallPaint.measureText(spaceLabel)
                    if (measured > maxW && measured > 0f) smallPaint.textSize *= maxW / measured
                    drawCentered(canvas, spaceLabel, rect, smallPaint)
                    smallPaint.textSize = 12 * density * labelScale
                }
                key.action == KeyAction.Shift && !splitMode -> {
                    val shiftScale = hexWidthScale * when {
                        downHint != null && hint != null -> 0.80f
                        downHint != null -> 0.84f
                        hint != null -> 0.88f
                        else -> 1f
                    }
                    val shiftCy = when {
                        downHint != null && hint == null -> cell.cy - cell.ry * 0.14f
                        downHint != null -> cell.cy - cell.ry * 0.04f
                        hint != null -> cell.cy + cell.ry * 0.08f
                        else -> cell.cy
                    }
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
                    val shiftDown = when {
                        hint != null && downHint == null -> cell.ry * if (hint.length >= 2) 0.16f else 0.10f
                        hint == null && downHint != null -> -cell.ry * 0.08f
                        else -> 0f
                    }
                    val textY = cell.cy - (textPaint.ascent() + textPaint.descent()) / 2 + shiftDown
                    textPaint.getTextBounds(label, 0, label.length, glyphBounds)
                    canvas.drawText(label, cell.cx - glyphBounds.exactCenterX(), textY, textPaint)
                }
            }
        }
    }

    private fun drawHexHint(canvas: Canvas, text: String, cx: Float, baselineY: Float, widthScale: Float) {
        val savedSize = hintPaint.textSize
        val savedAlign = hintPaint.textAlign
        hintPaint.textAlign = Paint.Align.CENTER
        hintPaint.textSize = (if (text.length >= 2) 8.5f else 10.5f) * density * labelScale * widthScale
        canvas.drawText(text, cx, baselineY, hintPaint)
        hintPaint.textSize = savedSize
        hintPaint.textAlign = savedAlign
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
        smallPaint.textSize = 10.5f * density * labelScale * widthScale
        canvas.drawText(
            minor,
            rect.left + rect.width() * 0.56f,
            cell.cy + yOffset + cell.ry * 0.28f,
            smallPaint,
        )
        smallPaint.textSize = 12 * density * labelScale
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
        // 九宫格的分词键：组码时切音节，空闲时键面 @#（候选栏列出符号来选）
        if (key.action == KeyAction.Keypad(T9_SEPARATOR) && !composing) return T9_SYMBOL_LABEL
        key.tapOut?.let { o ->
            return when (o) {
                is KeyOutput.Char -> Punct.display(o.c, chinesePunct)
                is KeyOutput.Text -> if (o.text.length == 1) Punct.display(o.text[0], chinesePunct) else (KeymapMerge.keycapLabel(o) ?: key.label)
                else -> key.label
            }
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
        (if (label.length >= 2) 16 else 20) * density * labelScale

    private val smallPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = hintColor
        textSize = 12 * density * labelScale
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
        smallPaint.textSize = 11 * density * labelScale
        canvas.drawText(
            minor,
            rect.left + rect.width() * 0.52f,
            rect.top + rect.height() * 0.80f,
            smallPaint,
        )
        smallPaint.textSize = 12 * density * labelScale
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
                if (pressedKey != null) finishPress()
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
                    if (glideEligible && !popupManager.isPopupShown) {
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
                if (pressedKey != null) KeyDropStats.global.record(KeyDropStats.Reason.CANCEL_ACTION)
                cancelPress()
                activePointerId = MotionEvent.INVALID_POINTER_ID
            }
        }
        return true
    }

    private fun gestureInProgress(): Boolean =
        glideActive || popupManager.isPopupShown || swipeShown || swipeDownShown || spaceSwipeActive ||
            backspaceGesture.isEngaged || hexSwipe.isActive || longPressFired

    private fun resetGlideState(clearTrail: Boolean) {
        glideEligible = false
        glideActive = false
        glideCount = 0
        lastGlidePreviewAt = 0L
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
        swipeShown = false
        swipeArmed = false
        swipeDownShown = false
        swipeDownArmed = false
        optionsAction = null
        longPressFired = false
        spaceSwipeActive = false
        lastStepX = x
        hexTapCancelled = false
        hexDeleteFirstStep = true
        hexSwipe.reset()
        resetGlideState(clearTrail = false)
        val hexIndex = if (isHexActive) HexGeometry.nearestHex(hexCells, x, y) else -1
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
            appendGlidePoint(x, y, eventTimeMs, force = true)
        }
        if (isHexActive && !glideEligible) hexSwipe.onDown(x, y)
        // 高亮立刻改指新键（连击时上一键的延迟清除不会误伤：clearHighlight 已撤销）
        handler.removeCallbacks(clearHighlight)
        highlightKey = key
        highlightFrames = 0
        highlightAt = android.os.SystemClock.uptimeMillis()
        if (key != null) {
            feedback(key)
            if (previewEnabled && isTextLikeTap(key)) {
                popupManager.showPreview(bounds.rect, displayLabel(key))
            }
            if (key.action == KeyAction.Backspace) {
                backspaceGesture.down(this, bounds.rect, x, y)
            }
            if (popupChars(key).isNotEmpty() || hasLongPressAction(key.action)) {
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
        val key = pressedKey ?: return
        lastY = y
        if (popupManager.isPopupShown) {
            if (optionsAction != null && !optionsMoved) {
                if (kotlin.math.abs(y - optionsAnchorY) < touchSlopPx) return
                optionsMoved = true
            }
            popupManager.updatePopupSelection(x, y)
            return
        }
        val dy = downY - y
        val dx = x - downX

        // 英文滑行优先模式（与 FUTO Keyboard 一致）：从字母键起手移动过阈值即进入滑行，
        // 优先于字母上滑符号与蜂巢左滑删字（蜂巢英文模式下仍可从非字母键左滑删除）。
        if (glideEligible) {
            val dist = hypot(dx, dy)
            if (!glideActive) {
                if (dist > touchSlopPx) {
                    cancelTimers()
                }
                val leftStartKey = if (isHexActive) {
                    val cell = pressedHexCell
                    val margin = TapHit.margin(hexGapPx, touchSlopPx.toFloat())
                    cell != null && !HexGeometry.withinTapZone(cell, x, y, margin)
                } else {
                    val r = pressedRect
                    val margin = TapHit.margin(keyGapPx, touchSlopPx.toFloat())
                    r != null && !TapHit.withinTapZone(
                        TapHit.Rect(r.left, r.top, r.right, r.bottom), x, y, margin,
                    )
                }
                val activate = dist >= glideActivatePx ||
                    (leftStartKey && dist >= touchSlopPx * 1.25f)
                if (activate) {
                    glideActive = true
                    cancelTimers()
                    popupManager.dismissAll()
                    if (highlightKey != null) {
                        handler.removeCallbacks(clearHighlight)
                        finishHighlight()
                    }
                    appendGlidePoint(x, y, eventTimeMs, force = true)
                    invalidate()
                } else {
                    appendGlidePoint(x, y, eventTimeMs, force = false)
                }
                return
            }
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
            return
        }

        // 已进入蜂巢全局左右滑：锁死在此手势里，不再切到上滑/下滑或点按取消
        if (isHexActive && hexSwipe.isActive) {
            processHexSwipeEvents(hexSwipe.onMove(x, y))
            return
        }

        // 空格横向滑动：移动光标（步进制，进入后不再出空格）。
        // 蜂巢模式下若开启空格移光标，空格键保留光标滑动，其余键走全局左滑删除 / 右滑恢复。
        if (key.action == KeyAction.Space && spaceSwipeEnabled) {
            if (!spaceSwipeActive && kotlin.math.abs(dx) > swipeActivatePx) {
                spaceSwipeActive = true
                cancelTimers()
                popupManager.dismissAll()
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

        // 蜂巢全局左滑退格 / 右滑恢复（未进入气泡、菜单、已上膛上下滑或空格移光标时生效；允许抢占未上膛的上下滑）
        val canHexSwipe = isHexActive && backspaceSwipeEnabled &&
            !(key.action == KeyAction.Space && spaceSwipeEnabled) &&
            !swipeArmed && !swipeDownArmed && !spaceSwipeActive
        if (canHexSwipe) {
            val events = hexSwipe.onMove(x, y)
            if (hexSwipe.isActive) {
                swipeShown = false
                swipeDownShown = false
                cancelTimers()
                popupManager.dismissAll()
                if (highlightKey != null) {
                    handler.removeCallbacks(clearHighlight)
                    finishHighlight()
                    invalidate()
                }
                processHexSwipeEvents(events)
                return
            }
        }

        // 上滑副字符：往上一动就从键位长出一体式气泡（上半副字符、下半主字符），过阈值副字符
        // 变强调色，抬手才上屏——上滑途中看得见要出什么，滑过头了退回来还能反悔
        val upLabel = upLabelOf(key)
        if (!hexTapCancelled && swipeSymbolsEnabled && upLabel != null) {
            if (!swipeShown && dy > swipeActivatePx && dy > abs(dx)) {
                val rect = pressedRect ?: return
                swipeShown = true
                cancelTimers()
                popupManager.showSwipeBubble(rect, displayLabel(key), upLabel, y)
            }
            if (swipeShown) {
                val armed = dy > swipeThresholdPx
                val margin = TapHit.margin(if (isHexActive) hexGapPx else keyGapPx, touchSlopPx.toFloat())
                if (!armed && abs(dx) > margin && abs(dx) > abs(dy)) {
                    swipeShown = false
                    swipeArmed = false
                    popupManager.dismissAll()
                    if (isHexActive && canHexSwipe) {
                        hexTapCancelled = true
                        cancelTimers()
                        if (highlightKey != null) {
                            handler.removeCallbacks(clearHighlight)
                            finishHighlight()
                            invalidate()
                        }
                    } else {
                        KeyDropStats.global.record(KeyDropStats.Reason.DRIFT_CANCEL)
                        cancelPress()
                    }
                    return
                }
                popupManager.moveSwipeBubble(y)
                if (armed != swipeArmed) {
                    swipeArmed = armed
                    popupManager.setSwipeArmed(armed)
                    if (armed) KeyHaptics.tap(this)
                }
                return
            }
        }
        // 下滑（只有用户在 keymap.toml 里给这个键绑了下滑才有）：过起算距离后进入，过阈值「上膛」，
        // 抬手执行；滑回阈值内再抬手就作罢。没有上滑那样的气泡，靠键帽底部的角标提示
        if (!hexTapCancelled && swipeSymbolsEnabled && key.downOut != null) {
            val down = -dy
            if (!swipeDownShown && down > swipeActivatePx && down > abs(dx)) {
                swipeDownShown = true
                cancelTimers()
                popupManager.dismissAll()
            }
            if (swipeDownShown) {
                val armed = down > swipeThresholdPx
                if (armed != swipeDownArmed) {
                    swipeDownArmed = armed
                    if (armed) KeyHaptics.tap(this)
                }
                return
            }
        }
        // 滑出键位即取消（滑动输入为二期能力）。判据以**按下的键**为准、带键缝一半 + touchSlop 的
        // 容差：此前一出矩形就按「同行最近键」改判，快打时拇指蹭几像素整次点按就丢了（B4）
        if (isHexActive) {
            if (hexTapCancelled) return
            if (swipeSymbolsEnabled && key.downOut != null && dy < 0) return
            if (swipeSymbolsEnabled && upLabel != null && dy > 0 && dy >= abs(dx)) return
            val cell = pressedHexCell ?: return
            val margin = TapHit.margin(hexGapPx, touchSlopPx.toFloat())
            val inTapZone = HexGeometry.withinTapZone(cell, x, y, margin) || hypot(dx, dy) <= margin
            if (!inTapZone && dy < swipeThresholdPx / 2f) {
                if (canHexSwipe) {
                    // 蜂巢开启全局划动时：漂出六边形容差先作废点按与高亮，但保留按压继续监听水平划动
                    // （防止单手窄键或从键边缘起手时在未满 34dp 前就被取消）
                    hexTapCancelled = true
                    cancelTimers()
                    popupManager.dismissAll()
                    if (highlightKey != null) {
                        handler.removeCallbacks(clearHighlight)
                        finishHighlight()
                        invalidate()
                    }
                } else {
                    KeyDropStats.global.record(KeyDropStats.Reason.DRIFT_CANCEL)
                    cancelPress()
                }
            }
            return
        }
        val r = pressedRect ?: return
        // 绑了下滑的键：向下漂移不判取消（否则漂过容差就在起算距离之前被取消了）
        if (swipeSymbolsEnabled && key.downOut != null && dy < 0) return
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

    private fun processHexSwipeEvents(events: List<HexSwipeMachine.Event>) {
        for (event in events) {
            when (event) {
                HexSwipeMachine.Event.Delete -> {
                    KeyHaptics.tap(this)
                    val first = hexDeleteFirstStep
                    hexDeleteFirstStep = false
                    listener?.onHexSwipeDelete(first)
                }
                HexSwipeMachine.Event.Restore -> {
                    if (listener?.canRestoreDeleted() == true) {
                        KeyHaptics.tap(this)
                        listener?.onBackspaceRestore()
                    }
                }
            }
        }
    }

    /** 当前手指抬起（或被下一指顶替）：按本次按压的状态决定发什么 */
    private fun finishPress(
        finalX: Float = Float.NaN,
        finalY: Float = Float.NaN,
        eventTimeMs: Long = android.os.SystemClock.uptimeMillis(),
    ) {
        if (glideActive) {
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
            return
        }
        resetGlideState(clearTrail = false)
        if (hexSwipe.isActive) {
            hexSwipe.reset()
            hexDeleteFirstStep = true
            cancelPress()
            return
        }
        if (hexTapCancelled) {
            KeyDropStats.global.record(KeyDropStats.Reason.DRIFT_CANCEL)
            cancelPress()
            return
        }
        optionsAction?.let { action ->
            val index = popupManager.popupSelectedIndex()?.takeIf { it != optionsInitial }
            optionsAction = null
            cancelPress()
            listener?.onLongPressOption(action, index)
            return
        }
        val key = pressedKey
        val hexShiftLock = swipeArmed && key != null && isHexShiftLockSwipe(key)
        val swipeOutput: KeyOutput? = when {
            swipeArmed && key?.upOut != null -> key.upOut
            swipeDownArmed -> key?.downOut
            else -> null
        }
        val swipeChar = if (swipeArmed && swipeOutput == null && !hexShiftLock) key?.swipeFor(englishMode) else null
        val popupChoice = popupManager.popupSelectedIndex()
            ?.let { i -> key?.let { popupChars(it).getOrNull(i) } }
        // 长按触发过、字符气泡弹出过（含下滑取消）或已进入下滑手势（未过阈值 / 反悔抬手）都不补单击
        val skipTap = longPressFired || popupManager.isPopupShown || swipeDownShown
        // 字符气泡弹着、手指却滑出了气泡（选中项为空）：抬手既不上屏也不补单击——用户可能是
        // 慢点按，记一笔供诊断
        if (key != null && popupManager.isPopupShown && popupChoice == null && !longPressFired) {
            KeyDropStats.global.record(KeyDropStats.Reason.POPUP_CANCEL)
        }
        val wasSpaceSwipe = spaceSwipeActive
        if (key?.action == KeyAction.Backspace) {
            backspaceGesture.up()
            cancelPress()
            return
        }
        cancelPress()
        when {
            hexShiftLock -> {
                shiftLocked = !shiftLocked
                shifted = shiftLocked
                autoShifted = false
                invalidate()
            }
            swipeOutput != null -> {
                performOutput(swipeOutput)
                resetSingleShift(key)
            }
            // 九宫格编码键上滑出的是真数字：原样上屏（有编码先顶首选），不能再当编码键
            swipeChar != null && key?.action is KeyAction.Keypad -> {
                listener?.onKeyAction(KeyAction.Commit(swipeChar.toString()), shifted = false)
            }
            swipeChar != null -> {
                listener?.onKeyAction(symbolAction(swipeChar), shifted = false)
                resetSingleShift(key)
            }
            wasSpaceSwipe -> Unit
            // 九宫格编码键的长按气泡（数字、大小写字母）：选中的就是要的那个字，原样上屏，
            // 不能再进编码（字母进缓冲会变成锁定字母）
            popupChoice != null && key?.action is KeyAction.Keypad -> {
                listener?.onKeyAction(KeyAction.Commit(popupChoice.toString()), shifted = false)
            }
            // 大写字母按「Shift + 小写」发：与 ⇧ 单次态走同一条路（直接上屏大写）
            popupChoice != null && popupChoice.isUpperCase() -> {
                listener?.onKeyAction(KeyAction.Text(popupChoice.lowercaseChar()), shifted = true)
                resetSingleShift(key)
            }
            popupChoice != null -> {
                listener?.onKeyAction(symbolAction(popupChoice), shifted = false)
                resetSingleShift(key)
            }
            key != null && !skipTap -> handleKey(key)
        }
    }

    /**
     * 上滑 / 长按气泡选中的符号转动作：ASCII 走引擎（标点转换、配对）；非 ASCII 字面字符
     * （中文模式 j 的右引号 ”）引擎翻不出 VK，用 [KeyAction.Commit] 直接上屏（有编码时先顶首选）。
     */
    private fun symbolAction(c: Char): KeyAction = symbolActionFor(c, chinesePunct)

    /** 蜂巢模式下 ⇧ 未被用户覆写上滑且非分词态时，上滑切换大写锁定（⇪） */
    private fun isHexShiftLockSwipe(key: KeyDef): Boolean =
        isHexActive && key.action == KeyAction.Shift && !splitMode && key.upOut == null && key.swipeUp == null

    /** 上滑角标 / 气泡上显示的文字：用户覆盖的文本与功能名，或出厂的副字符（按当前中英标点形态） */
    private fun upLabelOf(key: KeyDef): String? = when (val o = key.upOut) {
        null -> when {
            isHexShiftLockSwipe(key) -> "⇪"
            else -> key.swipeFor(englishMode)?.let { Punct.display(it, chinesePunct) }
        }
        else -> KeymapMerge.outputLabel(o)
    }

    private fun downLabelOf(key: KeyDef): String? = when (val o = key.downOut) {
        null -> null
        is KeyOutput.Char -> Punct.display(o.c, chinesePunct)
        is KeyOutput.Text -> if (o.text.length == 1) Punct.display(o.text[0], chinesePunct) else o.text
        else -> KeymapMerge.outputLabel(o)
    }

    /** 执行上滑 / 下滑绑定的输出：字符走原有的符号动作，多字符文本原样上屏，功能交给宿主 */
    private fun performOutput(o: KeyOutput) {
        when (o) {
            is KeyOutput.Char -> listener?.onKeyAction(symbolAction(o.c), shifted = false)
            is KeyOutput.Text ->
                if (o.text.length == 1) listener?.onKeyAction(symbolAction(o.text[0]), shifted = false)
                else listener?.onKeyAction(KeyAction.Commit(o.text), shifted = false)
            is KeyOutput.Func -> listener?.onKeyFunc(o.name)
            is KeyOutput.Template -> {
                val text = KeyTemplate.render(o.template, java.time.LocalDateTime.now())
                if (text.isNotEmpty()) listener?.onKeyAction(KeyAction.Commit(text), shifted = false)
            }
            is KeyOutput.Phrase -> listener?.onKeyPhrase(o.id)
        }
    }

    /** 按下反馈：震动 + 按键音，各自受开关控制 */
    private fun feedback(key: KeyDef) {
        KeyHaptics.tap(this)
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
        pressedKey?.let { feedback(it) }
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

    private fun cancelPress() {
        backspaceGesture.cancel()
        hexSwipe.reset()
        hexTapCancelled = false
        hexDeleteFirstStep = true
        cancelTimers()
        popupManager.dismissAll()
        clearPressed()
    }

    /**
     * 命中的键。蜂巢模式按归一化椭圆 Voronoi 归最近六边形中心；矩形模式落在键缝、占位空白或边缘
     * 留白里时，归到矩形边距离最近的键（见 [TapHit.nearest]）。
     */
    private fun findBounds(x: Float, y: Float): KeyBounds? {
        if (isHexActive) {
            return keyBounds.getOrNull(HexGeometry.nearestHex(hexCells, x, y))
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
     * 切换布局层（EditorInfo 场景感知 / 符号键共用入口）。
     * [returnTo]：进数字键盘时记下「←」回哪一层。
     */
    fun setLayer(newLayer: KeyboardLayer, returnTo: KeyboardLayer = KeyboardLayer.LETTERS) {
        if (newLayer == KeyboardLayer.NUMBER) numberReturnLayer = returnTo
        if (layer == newLayer) return
        if (glideActive) listener?.onGlideCancel()
        resetGlideState(clearTrail = true)
        cancelPress()
        activePointerId = MotionEvent.INVALID_POINTER_ID
        layer = newLayer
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
        val label = when {
            i in sideItems.indices -> "左列·${sideItems[i]}"
            sideCustomizeOn && i == sideItems.size -> "自定义"
            else -> null
        }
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
    private fun a11yLabel(key: KeyDef): String = key.tapOut?.let {
        KeymapMerge.outputA11yLabel(it, chinesePunct)
    } ?: when (key.action) {
        KeyAction.Shift -> when {
            splitMode -> "分词"
            shiftLocked -> "大写锁定"
            shifted -> "上档，已开"
            else -> "上档"
        }
        KeyAction.Backspace -> "删除"
        KeyAction.Space -> "空格"
        KeyAction.SwitchLang -> "中英切换"
        KeyAction.Emoji -> "表情"
        KeyAction.SymbolPage -> "符号"
        KeyAction.NumberPad -> "数字键盘"
        KeyAction.ClearInput -> "重输"
        is KeyAction.Keypad -> if (key.action.key == '\'') "分词" else "${key.action.key} ${key.label}"
        else -> displayLabel(key)
    }

    private fun handleKey(key: KeyDef) {
        key.tapOut?.let { o ->
            performOutput(o)
            resetSingleShift(key)
            return
        }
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
                        KeyboardLayer.NUMBER -> numberReturnLayer
                    },
                )
            }
            // 九宫页上的「123」：去 123 全键盘数字页（九宫作默认时的互切键，见 LayoutTweaks）
            KeyAction.NumberPad ->
                if (layer == KeyboardLayer.NUMBER) {
                    setLayer(KeyboardLayer.SYMBOLS)
                } else {
                    setLayer(KeyboardLayer.NUMBER, returnTo = layer)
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

    /** 点按是否属于「文本/字符输入」而非功能键（考虑 tapOut 覆盖，避免功能覆写弹字符气泡或吃掉单次 Shift） */
    private fun isTextLikeTap(key: KeyDef): Boolean = when (key.tapOut) {
        null -> !key.isSpecial && key.action is KeyAction.Text
        is KeyOutput.Func -> false
        is KeyOutput.Char, is KeyOutput.Text, is KeyOutput.Template, is KeyOutput.Phrase -> true
    }
}

/** 九宫格分词键上报的键字符（与核心的分词符一致） */
const val T9_SEPARATOR = '\''

/** 九宫格分词键空闲时的键面（左栏已有，。？！，这个键给的是其余符号） */
const val T9_SYMBOL_LABEL = "@#"

/**
 * 上滑 / 长按气泡符号 → 动作。ASCII 走引擎；非 ASCII 字面字符引擎翻不出 VK，直接上屏。
 * 中文标点关闭时，字面的全角引号退回半角 `"`（与同一排 h 键经引擎出半角保持对称）。
 */
internal fun symbolActionFor(c: Char, chinesePunct: Boolean): KeyAction = when {
    c.code < 0x80 -> KeyAction.Text(c)
    c == '”' || c == '“' -> if (chinesePunct) KeyAction.Commit(c.toString()) else KeyAction.Text('"')
    else -> KeyAction.Commit(c.toString())
}

/** 选候选的上滑（R7）：不画角标——空格 / 中英键上本来就没有字可写，画个「次选」反而像要上屏的字 */
private val CANDIDATE_SWIPES = setOf("candidate_2", "candidate_3")
