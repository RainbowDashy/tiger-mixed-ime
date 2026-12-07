package com.tigerime.android.ui.bar

import android.content.Context
import android.graphics.Rect
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Handler
import android.os.Looper
import android.text.TextUtils
import android.util.TypedValue
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.TouchDelegate
import android.view.View
import android.view.ViewGroup
import android.widget.FrameLayout
import android.widget.HorizontalScrollView
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import com.tigerime.android.bridge.CandidateView
import com.tigerime.android.bridge.PreeditSegment
import com.tigerime.android.bridge.SessionSnapshot
import com.tigerime.android.ui.icons.TigerIcon
import com.tigerime.android.ui.icons.TigerIcons
import com.tigerime.android.ui.theme.KeyboardPalette
import kotlin.math.max
import kotlin.math.roundToInt

class PreeditCandidateBar(
    context: Context,
    private var palette: KeyboardPalette,
) : LinearLayout(context) {

    interface Listener {
        fun onSelectCandidate(oneBasedIndex: Int)
        fun onForgetCandidateHabit(surfaceText: String)
        fun onCopyCandidateText(surfaceText: String)
        fun onPagePrev()
        fun onPageNext()
        fun onBackspace()
        fun onClearPreedit()
        fun onTriggerReverseLookup()
        fun onToggleTwoCode()
        fun onToggleTraditional()
        fun onToggleTextEditPanel()
        fun onCycleOneHandedMode()
        fun onPasteClipboard(text: String)
        fun onDismissClipboard()
        fun onSwitchNextIme()
        fun onOpenSettings()
        fun onHideKeyboard()
        fun onExpandedChanged(expanded: Boolean)
    }

    var listener: Listener? = null
    var hapticEnabled: Boolean = true

    var bottomOffsetDp: Int = 0
        set(value) {
            val clamped = value.coerceIn(0, 36)
            if (field != clamped) {
                field = clamped
                applyExpandedFooterPadding()
            }
        }

    private val density = resources.displayMetrics.density
    private fun dp(v: Float): Int = (v * density + 0.5f).toInt()
    private val hairlinePx: Int = max(1, (0.5f * density).roundToInt())
    private val mediumTypeface: Typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)

    private val row1Container: LinearLayout
    private val topStripScroll: HorizontalScrollView
    private val topStripRow: LinearLayout
    private val clearPreeditBtn: FrameLayout
    private val clearPreeditIcon: ImageView

    private val row2Container: LinearLayout
    private val candScroll: HorizontalScrollView
    private val candRow: LinearLayout
    private val rightEdgeDivider: View
    private val rightActionBtn: FrameLayout
    private val rightActionIcon: ImageView
    private val bottomDivider: View

    // Expandable multi-row candidate overlay mounted inside bodyFrame over KeyboardView
    val expandedPanel: LinearLayout
    private val expandedScroll: ScrollView
    private val expandedRowsContainer: LinearLayout
    private val expandedFooter: LinearLayout
    private val pageStatusLabel: TextView
    private val pagePrevBtn: TextView
    private val pageNextBtn: TextView
    private val sheetBackspaceBtn: FrameLayout
    private val sheetBackspaceIcon: ImageView
    private val closeSheetBtn: TextView

    var isExpanded: Boolean = false
        private set

    private var lastSnapshot: SessionSnapshot? = null
    private var twoCodeEnabled: Boolean = true
    private var traditionalEnabled: Boolean = false
    private var textEditActive: Boolean = false
    private var oneHandedMode: String = "off"
    private var isPasswordOrRaw: Boolean = false
    private var isIncognito: Boolean = false
    private var clipboardSnippet: String? = null

    private var inspectedCandidateText: String? = null
    private val handler = Handler(Looper.getMainLooper())
    private var transientNotice: String? = null
    private val clearNoticeRunnable = Runnable {
        transientNotice = null
        val snap = lastSnapshot
        if (snap == null || !snap.hasActivePreedit) {
            renderIdleTopCaption()
        }
    }

    init {
        orientation = VERTICAL
        layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, dp(70f))

        // Row 1: 24dp Segmented Preedit (Composing) OR Inert Status Caption (Idle)
        row1Container = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, dp(24f))
            setPadding(dp(10f), 0, dp(4f), 0)
        }

        topStripRow = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        topStripScroll = HorizontalScrollView(context).apply {
            isHorizontalScrollBarEnabled = false
            overScrollMode = OVER_SCROLL_NEVER
            layoutParams = LayoutParams(0, LayoutParams.MATCH_PARENT, 1f)
            addView(topStripRow)
        }

        clearPreeditIcon = ImageView(context).apply {
            layoutParams = FrameLayout.LayoutParams(dp(14f), dp(14f), Gravity.CENTER)
        }
        clearPreeditBtn = FrameLayout(context).apply {
            contentDescription = "清空当前预编辑"
            visibility = GONE
            layoutParams = LayoutParams(dp(44f), LayoutParams.MATCH_PARENT)
            addView(clearPreeditIcon)
            setOnClickListener {
                performTap()
                inspectedCandidateText = null
                listener?.onClearPreedit()
            }
        }

        row1Container.addView(topStripScroll)
        row1Container.addView(clearPreeditBtn)
        // Extend vertical touch delegate of clearPreeditBtn slightly downward without overlapping Row 2 right button
        row1Container.post {
            val bounds = Rect()
            clearPreeditBtn.getHitRect(bounds)
            bounds.top -= dp(8f)
            bounds.bottom += dp(6f)
            bounds.left -= dp(6f)
            row1Container.touchDelegate = TouchDelegate(bounds, clearPreeditBtn)
        }
        addView(row1Container)

        // Row 2: 45dp Primary Candidate Strip (Composing) OR Spacious Touch Toolbar (Idle)
        row2Container = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, dp(45f))
            setPadding(dp(6f), 0, 0, 0)
        }

        candRow = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        candScroll = HorizontalScrollView(context).apply {
            isHorizontalScrollBarEnabled = false
            overScrollMode = OVER_SCROLL_IF_CONTENT_SCROLLS
            layoutParams = LayoutParams(0, LayoutParams.MATCH_PARENT, 1f)
            addView(candRow)
        }

        rightEdgeDivider = View(context).apply {
            layoutParams = LayoutParams(hairlinePx, dp(22f))
        }

        rightActionIcon = ImageView(context).apply {
            layoutParams = FrameLayout.LayoutParams(dp(19f), dp(19f), Gravity.CENTER)
        }
        rightActionBtn = FrameLayout(context).apply {
            minimumWidth = dp(46f)
            minimumHeight = dp(45f)
            layoutParams = LayoutParams(dp(46f), LayoutParams.MATCH_PARENT)
            addView(rightActionIcon)
            setOnClickListener {
                performTap()
                val composing = lastSnapshot?.hasActivePreedit == true
                if (composing) {
                    setExpandedState(!isExpanded)
                } else if (textEditActive) {
                    listener?.onToggleTextEditPanel()
                } else {
                    listener?.onHideKeyboard()
                }
            }
        }

        row2Container.addView(candScroll)
        row2Container.addView(rightEdgeDivider)
        row2Container.addView(rightActionBtn)
        addView(row2Container)

        bottomDivider = View(context).apply {
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, hairlinePx)
        }
        addView(bottomDivider)

        // Expanded Candidate Sheet
        expandedPanel = LinearLayout(context).apply {
            orientation = VERTICAL
            visibility = GONE
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT,
            )
        }

        expandedRowsContainer = LinearLayout(context).apply {
            orientation = VERTICAL
            setPadding(dp(8f), dp(8f), dp(8f), dp(4f))
        }
        expandedScroll = ScrollView(context).apply {
            overScrollMode = OVER_SCROLL_IF_CONTENT_SCROLLS
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, 0, 1f)
            addView(expandedRowsContainer)
        }

        expandedFooter = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT)
        }
        applyExpandedFooterPadding()

        pagePrevBtn = makeFooterButton("上一页", "上一页候选词") { listener?.onPagePrev() }
        pageStatusLabel = TextView(context).apply {
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            fontFeatureSettings = "tnum"
            gravity = Gravity.CENTER
            layoutParams = LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f)
        }
        pageNextBtn = makeFooterButton("下一页", "下一页候选词") { listener?.onPageNext() }

        sheetBackspaceIcon = ImageView(context).apply {
            layoutParams = FrameLayout.LayoutParams(dp(19f), dp(19f), Gravity.CENTER)
        }
        sheetBackspaceBtn = FrameLayout(context).apply {
            contentDescription = "退格修改编码"
            minimumWidth = dp(48f)
            minimumHeight = dp(40f)
            layoutParams = LayoutParams(dp(50f), dp(40f)).apply {
                marginStart = dp(6f)
                marginEnd = dp(6f)
            }
            addView(sheetBackspaceIcon)
            setOnClickListener {
                performTap()
                listener?.onBackspace()
            }
        }

        closeSheetBtn = makeFooterButton("返回", "收起候选面板并返回键盘") { setExpandedState(false) }

        expandedFooter.addView(pagePrevBtn)
        expandedFooter.addView(pageStatusLabel)
        expandedFooter.addView(pageNextBtn)
        expandedFooter.addView(sheetBackspaceBtn)
        expandedFooter.addView(closeSheetBtn)

        expandedPanel.addView(expandedScroll)
        expandedPanel.addView(expandedFooter)

        applyPaletteColors()
        renderIdleState()
    }

    private fun applyExpandedFooterPadding() {
        expandedFooter.setPadding(dp(8f), dp(4f), dp(8f), dp(6f + bottomOffsetDp))
    }

    private fun makeFooterButton(label: String, desc: String, onClick: () -> Unit): TextView {
        return TextView(context).apply {
            text = label
            contentDescription = desc
            typeface = mediumTypeface
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            gravity = Gravity.CENTER
            minHeight = dp(40f)
            minWidth = dp(58f)
            setPadding(dp(12f), dp(6f), dp(12f), dp(6f))
            setOnClickListener {
                performTap()
                onClick()
            }
        }
    }

    fun showStatusNotice(message: String) {
        transientNotice = message
        handler.removeCallbacks(clearNoticeRunnable)
        handler.postDelayed(clearNoticeRunnable, 2200L)
        val snap = lastSnapshot
        if (snap == null || !snap.hasActivePreedit) {
            renderIdleTopCaption()
        }
    }

    fun updatePalette(newPalette: KeyboardPalette) {
        palette = newPalette
        applyPaletteColors()
        val snap = lastSnapshot
        if (snap != null && snap.hasActivePreedit) {
            renderActivePreedit(snap)
        } else {
            renderIdleState()
        }
    }

    fun updateQuickStates(
        twoCode: Boolean,
        traditional: Boolean,
        clipboardText: String?,
        textEditPanelOpen: Boolean = textEditActive,
        oneHandMode: String = oneHandedMode,
        passwordOrRaw: Boolean = isPasswordOrRaw,
        incognito: Boolean = isIncognito,
    ) {
        twoCodeEnabled = twoCode
        traditionalEnabled = traditional
        clipboardSnippet = clipboardText?.trim()?.takeIf { it.isNotEmpty() }
        textEditActive = textEditPanelOpen
        oneHandedMode = oneHandMode
        isPasswordOrRaw = passwordOrRaw
        isIncognito = incognito
        val snap = lastSnapshot
        if (snap == null || !snap.hasActivePreedit) {
            renderIdleState()
        }
    }

    fun setExpandedState(expanded: Boolean) {
        if (isExpanded == expanded) return
        isExpanded = expanded
        expandedPanel.visibility = if (expanded) VISIBLE else GONE
        updateRightActionButton(composing = lastSnapshot?.hasActivePreedit == true)
        if (expanded) {
            lastSnapshot?.let { renderExpandedCandidates(it) }
        }
        listener?.onExpandedChanged(expanded)
    }

    fun renderSnapshot(snapshot: SessionSnapshot?) {
        lastSnapshot = snapshot
        inspectedCandidateText = null
        if (snapshot == null || !snapshot.hasActivePreedit) {
            if (isExpanded) setExpandedState(false)
            renderIdleState()
        } else {
            renderActivePreedit(snapshot)
        }
    }

    private fun applyPaletteColors() {
        setBackgroundColor(palette.barBg)
        rightEdgeDivider.setBackgroundColor(palette.hairlineDivider)
        bottomDivider.setBackgroundColor(palette.barDivider)
        clearPreeditIcon.setImageDrawable(
            TigerIcons.drawable(context, TigerIcon.CLOSE, palette.textSecondary, sizeDp = 14f)
        )
        expandedPanel.setBackgroundColor(palette.keyboardBg)
        pageStatusLabel.setTextColor(palette.textSecondary)

        for (btn in listOf(pagePrevBtn, pageNextBtn)) {
            btn.setTextColor(palette.textPrimary)
            btn.background = pillDrawable(palette.keyFuncBg, dp(8f))
        }
        sheetBackspaceBtn.background = pillDrawable(palette.keyFuncBg, dp(8f))
        sheetBackspaceIcon.setImageDrawable(
            TigerIcons.drawable(context, TigerIcon.BACKSPACE, palette.textPrimary, sizeDp = 19f)
        )
        closeSheetBtn.setTextColor(palette.accentPrimary)
        closeSheetBtn.background = pillDrawable(palette.accentSoft, dp(8f))
    }

    private fun updateRightActionButton(composing: Boolean) {
        rightEdgeDivider.visibility = VISIBLE
        if (composing) {
            val canExpand = (lastSnapshot?.candidates?.size ?: 0) > 2 || (lastSnapshot?.totalPages ?: 1) > 1
            rightActionBtn.visibility = if (canExpand) VISIBLE else INVISIBLE
            rightEdgeDivider.visibility = if (canExpand) VISIBLE else INVISIBLE
            val icon = if (isExpanded) TigerIcon.CHEVRON_UP else TigerIcon.CHEVRON_DOWN
            rightActionBtn.contentDescription = if (isExpanded) "收起候选面板" else "展开全部候选词"
            rightActionIcon.setImageDrawable(
                TigerIcons.drawable(context, icon, palette.textPrimary, sizeDp = 19f)
            )
        } else {
            rightActionBtn.visibility = VISIBLE
            val icon = if (textEditActive) TigerIcon.CLOSE else TigerIcon.CHEVRON_DOWN
            rightActionBtn.contentDescription = if (textEditActive) "关闭光标编辑面板" else "收起键盘"
            val tint = if (textEditActive) palette.accentPrimary else palette.textSecondary
            rightActionIcon.setImageDrawable(
                TigerIcons.drawable(context, icon, tint, sizeDp = 18f)
            )
        }
    }

    private fun renderIdleTopCaption() {
        topStripRow.removeAllViews()
        topStripScroll.isClickable = false
        topStripRow.importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_NO_HIDE_DESCENDANTS

        val notice = transientNotice
        if (!notice.isNullOrEmpty()) {
            val iconView = ImageView(context).apply {
                setImageDrawable(TigerIcons.drawable(context, TigerIcon.CHECK, palette.statusOkFg, sizeDp = 12f))
                layoutParams = LayoutParams(dp(13f), dp(13f)).apply { marginEnd = dp(4f) }
            }
            val tv = TextView(context).apply {
                text = notice
                typeface = mediumTypeface
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
                setTextColor(palette.statusOkFg)
            }
            topStripRow.addView(iconView)
            topStripRow.addView(tv)
            return
        }

        if (isPasswordOrRaw || isIncognito) {
            val lockIcon = ImageView(context).apply {
                setImageDrawable(
                    TigerIcons.drawable(context, TigerIcon.SHIELD_LOCK, palette.textHint, sizeDp = 12f)
                )
                layoutParams = LayoutParams(dp(13f), dp(13f)).apply { marginEnd = dp(4f) }
            }
            val label = if (isPasswordOrRaw) "密码直通" else "无痕模式"
            val tv = TextView(context).apply {
                text = label
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
                setTextColor(palette.textHint)
            }
            topStripRow.addView(lockIcon)
            topStripRow.addView(tv)
        }
    }

    private fun renderIdleState() {
        clearPreeditBtn.visibility = GONE
        updateRightActionButton(composing = false)
        renderIdleTopCaption()

        // Row 2 (45dp): Spacious >=44dp Touch Toolbar
        candRow.removeAllViews()
        candScroll.scrollTo(0, 0)

        // 1. Smart Dismissible Clipboard Suggestion Chip (skipped in password/raw fields)
        val clip = if (!isPasswordOrRaw) clipboardSnippet else null
        if (!clip.isNullOrEmpty()) {
            candRow.addView(buildClipboardChip(clip))
        }

        // 2. Password fields only expose Cursor Pad, One-Handed, Switch IME, Settings
        if (!isPasswordOrRaw) {
            candRow.addView(
                buildToolbarPill(
                    label = if (twoCodeEnabled) "2码" else "混输",
                    contentDesc = if (twoCodeEnabled) "当前二码巡航已开启，点击切换标准二三四码" else "当前标准二三四码，点击开启二码巡航",
                    highlighted = twoCodeEnabled,
                    leadingIcon = null,
                ) { listener?.onToggleTwoCode() }
            )

            candRow.addView(
                buildToolbarPill(
                    label = "拆根",
                    contentDesc = "进入拼音拆根反查",
                    highlighted = false,
                    leadingIcon = TigerIcon.REVERSE_LOOKUP,
                ) { listener?.onTriggerReverseLookup() }
            )
        }

        candRow.addView(
            buildToolbarPill(
                label = "光标",
                contentDesc = if (textEditActive) "关闭光标与文本编辑面板" else "打开光标与文本编辑面板",
                highlighted = textEditActive,
                leadingIcon = TigerIcon.CURSOR_EDIT,
            ) { listener?.onToggleTextEditPanel() }
        )

        if (!isPasswordOrRaw) {
            candRow.addView(
                buildToolbarPill(
                    label = if (traditionalEnabled) "繁" else "简",
                    contentDesc = if (traditionalEnabled) "当前繁体输出，点击切换简体" else "当前简体输出，点击切换繁体",
                    highlighted = traditionalEnabled,
                    leadingIcon = null,
                ) { listener?.onToggleTraditional() }
            )
        }

        val oneHandActive = oneHandedMode == "left" || oneHandedMode == "right"
        val oneHandIcon = if (oneHandedMode == "left") TigerIcon.ONE_HAND_LEFT else TigerIcon.ONE_HAND_RIGHT
        candRow.addView(
            buildToolbarIconButton(
                icon = oneHandIcon,
                contentDesc = "切换单手键盘模式",
                highlighted = oneHandActive,
            ) { listener?.onCycleOneHandedMode() }
        )

        candRow.addView(
            buildToolbarIconButton(
                icon = TigerIcon.GLOBE,
                contentDesc = "切换系统输入法",
                highlighted = false,
            ) { listener?.onSwitchNextIme() }
        )

        candRow.addView(
            buildToolbarIconButton(
                icon = TigerIcon.SETTINGS,
                contentDesc = "打开虎码键盘设置",
                highlighted = false,
            ) { listener?.onOpenSettings() }
        )
    }

    private fun buildClipboardChip(clipText: String): View {
        val singleLine = clipText.replace('\n', ' ').replace('\r', ' ').trim()
        val preview = if (singleLine.length > 12) singleLine.take(12) + "…" else singleLine

        val outerSlot = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            minimumHeight = dp(45f)
            layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.MATCH_PARENT).apply {
                marginEnd = dp(6f)
            }
        }

        val pill = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            background = pillDrawable(palette.accentSoft, dp(10f), strokeColor = palette.accentPrimary)
            layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, dp(36f))
        }

        val pasteArea = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            contentDescription = "粘贴剪贴板内容：$preview"
            minimumHeight = dp(36f)
            setPadding(dp(10f), 0, dp(8f), 0)
            setOnClickListener {
                performTap()
                listener?.onPasteClipboard(clipText)
            }
        }
        val clipIcon = ImageView(context).apply {
            setImageDrawable(TigerIcons.drawable(context, TigerIcon.CLIPBOARD, palette.accentPrimary, sizeDp = 15f))
            layoutParams = LayoutParams(dp(15f), dp(15f)).apply { marginEnd = dp(5f) }
        }
        val textTv = TextView(context).apply {
            text = preview
            typeface = mediumTypeface
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            setTextColor(palette.accentPrimary)
            maxLines = 1
        }
        pasteArea.addView(clipIcon)
        pasteArea.addView(textTv)

        val divider = View(context).apply {
            setBackgroundColor(palette.accentSoft)
            layoutParams = LayoutParams(hairlinePx, dp(18f))
        }

        val dismissBtn = FrameLayout(context).apply {
            contentDescription = "忽略此条剪贴板建议"
            layoutParams = LayoutParams(dp(36f), LayoutParams.MATCH_PARENT)
            val xIcon = ImageView(context).apply {
                setImageDrawable(TigerIcons.drawable(context, TigerIcon.CLOSE, palette.accentPrimary, sizeDp = 12f))
                layoutParams = FrameLayout.LayoutParams(dp(12f), dp(12f), Gravity.CENTER)
            }
            addView(xIcon)
            setOnClickListener {
                performTap()
                listener?.onDismissClipboard()
            }
        }

        pill.addView(pasteArea)
        pill.addView(divider)
        pill.addView(dismissBtn)
        outerSlot.addView(pill)
        return outerSlot
    }

    private fun buildToolbarPill(
        label: String,
        contentDesc: String,
        highlighted: Boolean,
        leadingIcon: TigerIcon?,
        onClick: () -> Unit,
    ): View {
        // 45dp full-height touch target wrapping a 34dp visual pill (`>= 44dp` hit area!)
        val touchSlot = FrameLayout(context).apply {
            contentDescription = contentDesc
            minimumWidth = dp(46f)
            minimumHeight = dp(45f)
            layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.MATCH_PARENT).apply {
                marginEnd = dp(5f)
            }
            setOnClickListener {
                performTap()
                onClick()
            }
        }

        val pill = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER
            val fill = if (highlighted) palette.accentSoft else palette.keyFuncBg
            background = pillDrawable(fill, dp(9f))
            // Optical alignment: slightly tighter leading padding when icon precedes text (`emil-ui-polish` #9)
            val padStart = if (leadingIcon != null) dp(9f) else dp(11f)
            setPadding(padStart, 0, dp(11f), 0)
            layoutParams = FrameLayout.LayoutParams(
                LayoutParams.WRAP_CONTENT,
                dp(34f),
                Gravity.CENTER,
            )
            minimumWidth = dp(42f)
        }

        val fg = if (highlighted) palette.accentPrimary else palette.textPrimary
        if (leadingIcon != null) {
            val iv = ImageView(context).apply {
                setImageDrawable(TigerIcons.drawable(context, leadingIcon, fg, sizeDp = 15f))
                layoutParams = LayoutParams(dp(15f), dp(15f)).apply { marginEnd = dp(4f) }
            }
            pill.addView(iv)
        }

        val tv = TextView(context).apply {
            text = label
            // Constant font weight — never shift weight on toggle (`emil-ui-polish` #2)
            typeface = mediumTypeface
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            setTextColor(fg)
            maxLines = 1
        }
        pill.addView(tv)
        touchSlot.addView(pill)
        return touchSlot
    }

    private fun buildToolbarIconButton(
        icon: TigerIcon,
        contentDesc: String,
        highlighted: Boolean,
        onClick: () -> Unit,
    ): View {
        val touchSlot = FrameLayout(context).apply {
            contentDescription = contentDesc
            minimumWidth = dp(44f)
            minimumHeight = dp(45f)
            layoutParams = LayoutParams(dp(44f), LayoutParams.MATCH_PARENT).apply {
                marginEnd = dp(4f)
            }
            setOnClickListener {
                performTap()
                onClick()
            }
        }

        val visualBox = FrameLayout(context).apply {
            val fill = if (highlighted) palette.accentSoft else palette.keyFuncBg
            background = pillDrawable(fill, dp(9f))
            layoutParams = FrameLayout.LayoutParams(dp(36f), dp(34f), Gravity.CENTER)
        }
        val fg = if (highlighted) palette.accentPrimary else palette.textSecondary
        val iv = ImageView(context).apply {
            setImageDrawable(TigerIcons.drawable(context, icon, fg, sizeDp = 17f))
            layoutParams = FrameLayout.LayoutParams(dp(17f), dp(17f), Gravity.CENTER)
        }
        visualBox.addView(iv)
        touchSlot.addView(visualBox)
        return touchSlot
    }

    private fun renderActivePreedit(snapshot: SessionSnapshot) {
        clearPreeditBtn.visibility = VISIBLE
        topStripRow.importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_AUTO
        topStripRow.removeAllViews()

        if (snapshot.preeditSegments.isNotEmpty()) {
            for (seg in snapshot.preeditSegments) {
                topStripRow.addView(buildPreeditSegmentView(seg))
            }
        } else if (snapshot.rawDisplay.isNotEmpty()) {
            val rawTv = TextView(context).apply {
                text = snapshot.rawDisplay
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
                setTextColor(palette.textPrimary)
            }
            topStripRow.addView(rawTv)
        }

        topStripScroll.post { topStripScroll.fullScroll(View.FOCUS_RIGHT) }

        updateRightActionButton(composing = true)

        val inspected = inspectedCandidateText
        if (inspected != null) {
            renderCandidateActionRow(inspected)
            return
        }

        // Render 45dp Candidate Strip
        candRow.removeAllViews()
        candScroll.scrollTo(0, 0)
        val cands = snapshot.candidates

        for ((idx, cand) in cands.withIndex()) {
            if (idx > 1) {
                val sep = View(context).apply {
                    setBackgroundColor(palette.hairlineDivider)
                    layoutParams = LayoutParams(hairlinePx, dp(16f)).apply {
                        marginStart = dp(2f)
                        marginEnd = dp(2f)
                    }
                }
                candRow.addView(sep)
            }
            candRow.addView(buildCandidateItem(idx, cand, isGrid = false))
        }

        if (isExpanded) {
            renderExpandedCandidates(snapshot)
        }
    }

    private fun renderCandidateActionRow(surface: String) {
        candRow.removeAllViews()
        candScroll.scrollTo(0, 0)

        val preview = if (surface.length > 8) surface.take(8) + "…" else surface
        val titleTv = TextView(context).apply {
            text = "「$preview」"
            typeface = mediumTypeface
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            setTextColor(palette.textPrimary)
            setPadding(dp(4f), 0, dp(8f), 0)
        }
        candRow.addView(titleTv)

        candRow.addView(
            buildToolbarPill(
                label = "忘却词频",
                contentDesc = "忘却此词习惯",
                highlighted = true,
                leadingIcon = null,
            ) {
                inspectedCandidateText = null
                listener?.onForgetCandidateHabit(surface)
            }
        )

        candRow.addView(
            buildToolbarPill(
                label = "复制",
                contentDesc = "复制该候选词文本",
                highlighted = false,
                leadingIcon = TigerIcon.CLIPBOARD,
            ) {
                inspectedCandidateText = null
                listener?.onCopyCandidateText(surface)
                lastSnapshot?.let { renderActivePreedit(it) }
            }
        )

        candRow.addView(
            buildToolbarPill(
                label = "取消",
                contentDesc = "取消并返回候选列表",
                highlighted = false,
                leadingIcon = null,
            ) {
                inspectedCandidateText = null
                lastSnapshot?.let { renderActivePreedit(it) }
            }
        )
    }

    private fun buildPreeditSegmentView(seg: PreeditSegment): View {
        val wrap = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.WRAP_CONTENT).apply {
                marginEnd = dp(3f)
            }
        }

        val bgColor = when (seg.style) {
            "en_verbatim", "en_cap", "en_auto" -> palette.enCapsuleBg
            "py_lookup" -> palette.pyCapsuleBg
            else -> 0
        }
        if (bgColor != 0) {
            wrap.background = pillDrawable(bgColor, dp(5f))
            wrap.setPadding(dp(5f), dp(1f), dp(5f), dp(1f))
        } else {
            wrap.setPadding(dp(1f), dp(1f), dp(1f), dp(1f))
        }

        val textTv = TextView(context).apply {
            text = seg.display
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            setTextColor(
                when {
                    seg.style.startsWith("en_") -> palette.enCapsuleText
                    seg.style == "py_lookup" -> palette.pyCapsuleText
                    seg.frozen -> palette.textSecondary
                    seg.style == "tail_raw" -> palette.accentPrimary
                    else -> palette.textPrimary
                }
            )
            if (!seg.frozen && seg.style == "active_zh") {
                typeface = mediumTypeface
            }
        }
        wrap.addView(textTv)

        if (!seg.badge.isNullOrEmpty()) {
            val badgeTv = TextView(context).apply {
                text = seg.badge
                fontFeatureSettings = "tnum"
                typeface = mediumTypeface
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 9.5f)
                setTextColor(palette.accentPrimary)
                background = pillDrawable(palette.accentSoft, dp(4f))
                setPadding(dp(3.5f), 0, dp(3.5f), 0)
                layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.WRAP_CONTENT).apply {
                    marginStart = dp(2f)
                }
            }
            wrap.addView(badgeTv)
        }
        return wrap
    }

    private fun buildCandidateItem(zeroIndex: Int, cand: CandidateView, isGrid: Boolean): View {
        val isTop1 = zeroIndex == 0
        val touchSlot = FrameLayout(context).apply {
            minimumWidth = dp(48f)
            minimumHeight = dp(44f)
            layoutParams = if (isGrid) {
                LayoutParams(LayoutParams.WRAP_CONTENT, dp(44f)).apply {
                    marginEnd = dp(6f)
                    bottomMargin = dp(6f)
                }
            } else {
                LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.MATCH_PARENT).apply {
                    marginEnd = if (isTop1) dp(4f) else 0
                }
            }
            setOnClickListener {
                performTap()
                setExpandedState(false)
                listener?.onSelectCandidate(zeroIndex + 1)
            }
            setOnLongClickListener {
                performTick()
                if (isExpanded) setExpandedState(false)
                inspectedCandidateText = cand.text
                renderCandidateActionRow(cand.text)
                true
            }
        }

        val pill = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(11f), 0, dp(11f), 0)
            if (isTop1) {
                background = pillDrawable(palette.candidateTop1Bg, dp(9f))
            } else if (isGrid) {
                background = pillDrawable(palette.keyAlphaBg, dp(8.5f))
            }
            layoutParams = FrameLayout.LayoutParams(
                LayoutParams.WRAP_CONTENT,
                if (isGrid) dp(42f) else dp(36f),
                Gravity.CENTER,
            )
            minimumWidth = dp(44f)
        }

        val surfaceTv = TextView(context).apply {
            text = cand.text
            setTextSize(TypedValue.COMPLEX_UNIT_SP, if (isTop1) 16.5f else 15.5f)
            setTextColor(if (isTop1) palette.accentPrimary else palette.textPrimary)
            if (isTop1) typeface = mediumTypeface
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
        }
        pill.addView(surfaceTv)

        if (!cand.comment.isNullOrEmpty()) {
            // Strip any raw emoji markers from backend comments (`⚡习惯` -> `习惯`)
            val cleanComment = cand.comment.replace("⚡", "").trim()
            if (cleanComment.isNotEmpty()) {
                val commentTv = TextView(context).apply {
                    text = cleanComment
                    fontFeatureSettings = "tnum"
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
                    setTextColor(palette.textHint)
                    maxLines = 1
                    ellipsize = TextUtils.TruncateAt.END
                    layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.WRAP_CONTENT).apply {
                        marginStart = dp(4f)
                    }
                }
                pill.addView(commentTv)
            }
        }
        touchSlot.addView(pill)
        return touchSlot
    }

    private fun renderExpandedCandidates(snapshot: SessionSnapshot) {
        expandedRowsContainer.removeAllViews()
        val widthPx = (width.takeIf { it > 0 } ?: resources.displayMetrics.widthPixels) - dp(16f)
        var currentRow = newGridRow()
        var usedWidth = 0

        for ((idx, cand) in snapshot.candidates.withIndex()) {
            val item = buildCandidateItem(idx, cand, isGrid = true)
            item.measure(
                MeasureSpec.makeMeasureSpec(widthPx, MeasureSpec.AT_MOST),
                MeasureSpec.makeMeasureSpec(dp(44f), MeasureSpec.EXACTLY),
            )
            val w = item.measuredWidth + dp(6f)
            if (usedWidth > 0 && usedWidth + w > widthPx) {
                expandedRowsContainer.addView(currentRow)
                currentRow = newGridRow()
                usedWidth = 0
            }
            currentRow.addView(item)
            usedWidth += w
        }
        if (currentRow.childCount > 0) {
            expandedRowsContainer.addView(currentRow)
        }

        pageStatusLabel.text = "${snapshot.pageIndex + 1} / ${snapshot.totalPages}"
        val hasPrev = snapshot.pageIndex > 0
        val hasNext = snapshot.pageIndex + 1 < snapshot.totalPages
        pagePrevBtn.isEnabled = hasPrev
        pagePrevBtn.setTextColor(if (hasPrev) palette.textPrimary else palette.textDisabled)
        pageNextBtn.isEnabled = hasNext
        pageNextBtn.setTextColor(if (hasNext) palette.textPrimary else palette.textDisabled)
    }

    private fun newGridRow(): LinearLayout = LinearLayout(context).apply {
        orientation = HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT)
    }

    private fun pillDrawable(color: Int, radiusPx: Int, strokeColor: Int = 0): GradientDrawable {
        return GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = radiusPx.toFloat()
            setColor(color)
            if (strokeColor != 0) {
                setStroke(hairlinePx, strokeColor)
            }
        }
    }

    private fun performTap() {
        if (hapticEnabled) {
            performHapticFeedback(
                HapticFeedbackConstants.KEYBOARD_TAP,
                HapticFeedbackConstants.FLAG_IGNORE_VIEW_SETTING,
            )
        }
    }

    private fun performTick() {
        if (hapticEnabled) {
            performHapticFeedback(
                HapticFeedbackConstants.CLOCK_TICK,
                HapticFeedbackConstants.FLAG_IGNORE_VIEW_SETTING,
            )
        }
    }
}
