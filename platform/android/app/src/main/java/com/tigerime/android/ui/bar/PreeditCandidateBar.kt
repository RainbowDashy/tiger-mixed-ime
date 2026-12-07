package com.tigerime.android.ui.bar

import android.content.Context
import android.graphics.Color
import android.graphics.Rect
import android.graphics.Typeface
import android.os.Handler
import android.os.Looper
import android.text.TextUtils
import android.util.TypedValue
import android.view.Gravity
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
import com.tigerime.android.ui.dp
import com.tigerime.android.ui.hairlinePx
import com.tigerime.android.ui.icons.TigerIcon
import com.tigerime.android.ui.icons.TigerIcons
import com.tigerime.android.ui.mediumSans
import com.tigerime.android.ui.performImeHaptic
import com.tigerime.android.ui.pressableBox
import com.tigerime.android.ui.roundedBox
import com.tigerime.android.ui.theme.KeyboardPalette

class PreeditCandidateBar(context: Context, private var palette: KeyboardPalette) : LinearLayout(context) {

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
    var hapticStrength: Int = 2
    var bottomOffsetDp: Int = 0
        set(value) {
            val clamped = value.coerceIn(0, 36)
            if (field != clamped) { field = clamped; applyExpandedFooterPadding() }
        }

    private val hairline = context.hairlinePx()
    private val topStripScroll: HorizontalScrollView
    private val topStripRow: LinearLayout
    private val clearPreeditBtn: FrameLayout
    private val clearPreeditIcon: ImageView
    private val candScroll: HorizontalScrollView
    private val candRow: LinearLayout
    private val rightEdgeDivider: View
    private val rightActionBtn: FrameLayout
    private val rightActionIcon: ImageView
    private val bottomDivider: View

    val expandedPanel: LinearLayout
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
    private var twoCodeEnabled = true
    private var traditionalEnabled = false
    private var textEditActive = false
    private var oneHandedMode = "off"
    private var isPasswordOrRaw = false
    private var isIncognito = false
    private var clipboardSnippet: String? = null
    private var inspectedCandidateText: String? = null
    private val handler = Handler(Looper.getMainLooper())
    private var transientNotice: String? = null
    private val clearNoticeRunnable = Runnable {
        transientNotice = null
        if (lastSnapshot?.hasActivePreedit != true) renderIdleTopCaption()
    }

    override fun onDetachedFromWindow() {
        super.onDetachedFromWindow()
        handler.removeCallbacks(clearNoticeRunnable)
    }

    init {
        orientation = VERTICAL
        clipChildren = false
        layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, dp(70f))

        topStripRow = LinearLayout(context).apply { orientation = HORIZONTAL; gravity = Gravity.CENTER_VERTICAL }
        topStripScroll = HorizontalScrollView(context).apply {
            isHorizontalScrollBarEnabled = false
            overScrollMode = OVER_SCROLL_NEVER
            layoutParams = LayoutParams(0, LayoutParams.MATCH_PARENT, 1f)
            addView(topStripRow)
        }
        clearPreeditIcon = ImageView(context).apply { layoutParams = FrameLayout.LayoutParams(dp(14f), dp(14f), Gravity.CENTER) }
        clearPreeditBtn = FrameLayout(context).apply {
            contentDescription = "清空当前预编辑"
            visibility = GONE
            minimumWidth = dp(44f)
            layoutParams = LayoutParams(dp(44f), LayoutParams.MATCH_PARENT)
            addView(clearPreeditIcon)
            setOnClickListener { tapHaptic(); inspectedCandidateText = null; listener?.onClearPreedit() }
        }
        val row1 = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, dp(24f))
            setPadding(dp(10f), 0, dp(2f), 0)
            addView(topStripScroll); addView(clearPreeditBtn)
            addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ ->
                if (clearPreeditBtn.visibility == VISIBLE && clearPreeditBtn.width > 0 && clearPreeditBtn.height > 0) {
                    val bounds = Rect()
                    clearPreeditBtn.getHitRect(bounds)
                    bounds.top -= dp(12f)
                    bounds.bottom += dp(12f)
                    bounds.left -= dp(6f)
                    bounds.right += dp(2f)
                    touchDelegate = TouchDelegate(bounds, clearPreeditBtn)
                } else {
                    touchDelegate = null
                }
            }
        }
        addView(row1)

        candRow = LinearLayout(context).apply { orientation = HORIZONTAL; gravity = Gravity.CENTER_VERTICAL }
        candScroll = HorizontalScrollView(context).apply {
            isHorizontalScrollBarEnabled = false
            overScrollMode = OVER_SCROLL_IF_CONTENT_SCROLLS
            layoutParams = LayoutParams(0, LayoutParams.MATCH_PARENT, 1f)
            addView(candRow)
        }
        rightEdgeDivider = View(context).apply { layoutParams = LayoutParams(hairline, dp(22f)) }
        rightActionIcon = ImageView(context).apply { layoutParams = FrameLayout.LayoutParams(dp(19f), dp(19f), Gravity.CENTER) }
        rightActionBtn = FrameLayout(context).apply {
            minimumWidth = dp(46f); minimumHeight = dp(45f)
            layoutParams = LayoutParams(dp(46f), LayoutParams.MATCH_PARENT)
            addView(rightActionIcon)
            setOnClickListener {
                tapHaptic()
                when {
                    lastSnapshot?.hasActivePreedit == true -> setExpandedState(!isExpanded)
                    textEditActive -> listener?.onToggleTextEditPanel()
                    else -> listener?.onHideKeyboard()
                }
            }
        }
        addView(LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, dp(45f))
            setPadding(dp(6f), 0, 0, 0)
            addView(candScroll); addView(rightEdgeDivider); addView(rightActionBtn)
        })

        bottomDivider = View(context).apply { layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, hairline) }
        addView(bottomDivider)

        expandedRowsContainer = LinearLayout(context).apply {
            orientation = VERTICAL
            setPadding(dp(8f), dp(8f), dp(8f), dp(4f))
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
        sheetBackspaceIcon = ImageView(context).apply { layoutParams = FrameLayout.LayoutParams(dp(19f), dp(19f), Gravity.CENTER) }
        sheetBackspaceBtn = FrameLayout(context).apply {
            contentDescription = "退格修改编码"
            minimumWidth = dp(50f); minimumHeight = dp(44f)
            layoutParams = LayoutParams(dp(50f), dp(44f)).apply { marginStart = dp(6f); marginEnd = dp(6f) }
            addView(sheetBackspaceIcon)
            setOnClickListener { tapHaptic(); listener?.onBackspace() }
        }
        closeSheetBtn = makeFooterButton("返回", "收起候选面板并返回键盘") { setExpandedState(false) }
        expandedFooter.apply {
            addView(pagePrevBtn); addView(pageStatusLabel); addView(pageNextBtn); addView(sheetBackspaceBtn); addView(closeSheetBtn)
        }

        expandedPanel = LinearLayout(context).apply {
            orientation = VERTICAL
            visibility = GONE
            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
            addView(ScrollView(context).apply {
                overScrollMode = OVER_SCROLL_IF_CONTENT_SCROLLS
                layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, 0, 1f)
                addView(expandedRowsContainer)
            })
            addView(expandedFooter)
        }

        applyPaletteColors()
        renderIdleState()
    }

    private fun tapHaptic() = performImeHaptic(this, hapticStrength)
    private fun tickHaptic() = performImeHaptic(this, hapticStrength, tick = true)
    private fun applyExpandedFooterPadding() = expandedFooter.setPadding(dp(8f), dp(4f), dp(8f), dp(6f + bottomOffsetDp))

    private fun makeFooterButton(label: String, desc: String, onClick: () -> Unit): TextView = TextView(context).apply {
        text = label
        contentDescription = desc
        typeface = mediumSans
        setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
        gravity = Gravity.CENTER
        minHeight = dp(44f); minWidth = dp(58f)
        setPadding(dp(12f), dp(6f), dp(12f), dp(6f))
        setOnClickListener { tapHaptic(); onClick() }
    }

    fun showStatusNotice(message: String) {
        transientNotice = message
        handler.removeCallbacks(clearNoticeRunnable)
        handler.postDelayed(clearNoticeRunnable, 2200L)
        if (lastSnapshot?.hasActivePreedit != true) renderIdleTopCaption()
    }

    fun updatePalette(newPalette: KeyboardPalette) {
        palette = newPalette
        applyPaletteColors()
        val snap = lastSnapshot
        if (snap != null && snap.hasActivePreedit) renderActivePreedit(snap) else renderIdleState()
    }

    fun updateQuickStates(
        twoCode: Boolean, traditional: Boolean, clipboardText: String?,
        textEditPanelOpen: Boolean = textEditActive, oneHandMode: String = oneHandedMode,
        passwordOrRaw: Boolean = isPasswordOrRaw, incognito: Boolean = isIncognito,
    ) {
        twoCodeEnabled = twoCode; traditionalEnabled = traditional
        clipboardSnippet = clipboardText?.trim()?.takeIf { it.isNotEmpty() }
        textEditActive = textEditPanelOpen; oneHandedMode = oneHandMode
        isPasswordOrRaw = passwordOrRaw; isIncognito = incognito
        if (lastSnapshot?.hasActivePreedit != true) renderIdleState()
    }

    fun setExpandedState(expanded: Boolean) {
        if (isExpanded == expanded) return
        isExpanded = expanded
        expandedPanel.visibility = if (expanded) VISIBLE else GONE
        updateRightActionButton(lastSnapshot?.hasActivePreedit == true)
        if (expanded) lastSnapshot?.let { renderExpandedCandidates(it) }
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
        clearPreeditBtn.background = pressableBox(Color.TRANSPARENT, palette.candidatePressedBg, dp(8f), overlayPressed = true)
        clearPreeditIcon.setImageDrawable(TigerIcons.drawable(context, TigerIcon.CLOSE, palette.textSecondary, sizeDp = 14f))
        rightActionBtn.background = pressableBox(Color.TRANSPARENT, palette.candidatePressedBg, dp(8f), overlayPressed = true)
        expandedPanel.setBackgroundColor(palette.keyboardBg)
        pageStatusLabel.setTextColor(palette.textSecondary)
        for (btn in listOf(pagePrevBtn, pageNextBtn)) {
            btn.setTextColor(palette.textPrimary)
            btn.background = pressableBox(palette.keyFuncBg, palette.keyFuncPressedBg, dp(8f))
        }
        sheetBackspaceBtn.background = pressableBox(palette.keyFuncBg, palette.keyFuncPressedBg, dp(8f))
        sheetBackspaceIcon.setImageDrawable(TigerIcons.drawable(context, TigerIcon.BACKSPACE, palette.textPrimary, sizeDp = 19f))
        closeSheetBtn.setTextColor(palette.accentPrimary)
        closeSheetBtn.background = pressableBox(palette.accentSoft, palette.candidatePressedBg, dp(8f), overlayPressed = true)
    }

    private fun updateRightActionButton(composing: Boolean) {
        if (composing) {
            val canExpand = (lastSnapshot?.candidates?.size ?: 0) > 2 || (lastSnapshot?.totalPages ?: 1) > 1
            val vis = if (canExpand) VISIBLE else INVISIBLE
            rightActionBtn.visibility = vis; rightEdgeDivider.visibility = vis
            rightActionBtn.contentDescription = if (isExpanded) "收起候选面板" else "展开全部候选词"
            val icon = if (isExpanded) TigerIcon.CHEVRON_UP else TigerIcon.CHEVRON_DOWN
            rightActionIcon.setImageDrawable(TigerIcons.drawable(context, icon, palette.textPrimary, sizeDp = 19f))
        } else {
            rightEdgeDivider.visibility = VISIBLE; rightActionBtn.visibility = VISIBLE
            rightActionBtn.contentDescription = if (textEditActive) "关闭光标编辑面板" else "收起键盘"
            val icon = if (textEditActive) TigerIcon.CLOSE else TigerIcon.CHEVRON_DOWN
            val tint = if (textEditActive) palette.accentPrimary else palette.textSecondary
            rightActionIcon.setImageDrawable(TigerIcons.drawable(context, icon, tint, sizeDp = 18f))
        }
    }

    private fun renderIdleTopCaption() {
        topStripRow.removeAllViews()
        topStripScroll.isClickable = false
        topStripRow.importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_NO_HIDE_DESCENDANTS

        val notice = transientNotice
        val icon: TigerIcon; val label: String; val tint: Int; val bold: Boolean
        when {
            !notice.isNullOrEmpty() -> { icon = TigerIcon.CHECK; label = notice; tint = palette.statusOkFg; bold = true }
            isPasswordOrRaw -> { icon = TigerIcon.SHIELD_LOCK; label = "密码直通"; tint = palette.textHint; bold = false }
            isIncognito -> { icon = TigerIcon.SHIELD_LOCK; label = "无痕模式"; tint = palette.textHint; bold = false }
            else -> return
        }
        topStripRow.addView(ImageView(context).apply {
            setImageDrawable(TigerIcons.drawable(context, icon, tint, sizeDp = 12f))
            layoutParams = LayoutParams(dp(13f), dp(13f)).apply { marginEnd = dp(4f) }
        })
        topStripRow.addView(TextView(context).apply {
            text = label
            if (bold) typeface = mediumSans
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
            setTextColor(tint)
        })
    }

    private fun renderIdleState() {
        clearPreeditBtn.visibility = GONE
        updateRightActionButton(false)
        renderIdleTopCaption()
        candRow.removeAllViews()
        candScroll.scrollTo(0, 0)

        if (!isPasswordOrRaw) {
            clipboardSnippet?.takeIf { it.isNotEmpty() }?.let { candRow.addView(buildClipboardChip(it)) }
            candRow.addView(buildToolbarItem(
                if (twoCodeEnabled) "2码" else "混输",
                if (twoCodeEnabled) "当前二码巡航已开启，点击切换标准二三四码" else "当前标准二三四码，点击开启二码巡航",
                twoCodeEnabled, null,
            ) { listener?.onToggleTwoCode() })
            candRow.addView(buildToolbarItem("拆根", "进入拼音拆根反查", false, TigerIcon.REVERSE_LOOKUP) { listener?.onTriggerReverseLookup() })
        }

        candRow.addView(buildToolbarItem(
            "光标",
            if (textEditActive) "关闭光标与文本编辑面板" else "打开光标与文本编辑面板",
            textEditActive, TigerIcon.CURSOR_EDIT,
        ) { listener?.onToggleTextEditPanel() })

        if (!isPasswordOrRaw) {
            candRow.addView(buildToolbarItem(
                if (traditionalEnabled) "繁" else "简",
                if (traditionalEnabled) "当前繁体输出，点击切换简体" else "当前简体输出，点击切换繁体",
                traditionalEnabled, null,
            ) { listener?.onToggleTraditional() })
        }

        val oneHandActive = oneHandedMode == "left" || oneHandedMode == "right"
        val oneHandIcon = if (oneHandedMode == "left") TigerIcon.ONE_HAND_LEFT else TigerIcon.ONE_HAND_RIGHT
        candRow.addView(buildToolbarItem(null, "切换单手键盘模式", oneHandActive, oneHandIcon) { listener?.onCycleOneHandedMode() })
        candRow.addView(buildToolbarItem(null, "切换系统输入法", false, TigerIcon.GLOBE) { listener?.onSwitchNextIme() })
        candRow.addView(buildToolbarItem(null, "打开虎码键盘设置", false, TigerIcon.SETTINGS) { listener?.onOpenSettings() })
    }

    private fun buildClipboardChip(clipText: String): View {
        val single = clipText.replace('\n', ' ').replace('\r', ' ').trim()
        val preview = if (single.length > 12) single.take(12) + "…" else single

        val pill = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            background = roundedBox(palette.accentSoft, dp(10f), palette.accentPrimary, hairline)
            layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, dp(44f))
        }
        pill.addView(LinearLayout(context).apply {
            orientation = HORIZONTAL; gravity = Gravity.CENTER_VERTICAL
            contentDescription = "粘贴剪贴板内容：$preview"
            minimumHeight = dp(44f); minimumWidth = dp(48f)
            background = pressableBox(Color.TRANSPARENT, palette.candidatePressedBg, dp(10f), overlayPressed = true)
            setPadding(dp(10f), 0, dp(8f), 0)
            setOnClickListener { tapHaptic(); listener?.onPasteClipboard(clipText) }
            addView(ImageView(context).apply {
                setImageDrawable(TigerIcons.drawable(context, TigerIcon.CLIPBOARD, palette.accentPrimary, sizeDp = 15f))
                layoutParams = LayoutParams(dp(15f), dp(15f)).apply { marginEnd = dp(5f) }
            })
            addView(TextView(context).apply {
                text = preview; typeface = mediumSans; maxLines = 1
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f); setTextColor(palette.accentPrimary)
            })
        })
        pill.addView(View(context).apply {
            setBackgroundColor(palette.accentSoft)
            layoutParams = LayoutParams(hairline, dp(18f))
        })
        pill.addView(FrameLayout(context).apply {
            contentDescription = "忽略此条剪贴板建议"
            minimumWidth = dp(44f); minimumHeight = dp(44f)
            background = pressableBox(Color.TRANSPARENT, palette.candidatePressedBg, dp(10f), overlayPressed = true)
            layoutParams = LayoutParams(dp(44f), LayoutParams.MATCH_PARENT)
            addView(ImageView(context).apply {
                setImageDrawable(TigerIcons.drawable(context, TigerIcon.CLOSE, palette.accentPrimary, sizeDp = 12f))
                layoutParams = FrameLayout.LayoutParams(dp(12f), dp(12f), Gravity.CENTER)
            })
            setOnClickListener { tapHaptic(); listener?.onDismissClipboard() }
        })

        return LinearLayout(context).apply {
            orientation = HORIZONTAL; gravity = Gravity.CENTER_VERTICAL; minimumHeight = dp(45f)
            layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.MATCH_PARENT).apply { marginEnd = dp(6f) }
            addView(pill)
        }
    }

    private fun buildToolbarItem(
        label: String?, contentDesc: String, highlighted: Boolean, icon: TigerIcon?, onClick: () -> Unit,
    ): View {
        val iconOnly = label == null
        val baseFill = if (highlighted) palette.accentSoft else palette.keyFuncBg
        val fg = when {
            highlighted -> palette.accentPrimary
            iconOnly -> palette.textSecondary
            else -> palette.textPrimary
        }
        val inner: View = if (iconOnly && icon != null) {
            FrameLayout(context).apply {
                isDuplicateParentStateEnabled = true
                background = pressableBox(baseFill, palette.candidatePressedBg, dp(9f), overlayPressed = true)
                layoutParams = FrameLayout.LayoutParams(dp(36f), dp(34f), Gravity.CENTER)
                addView(ImageView(context).apply {
                    setImageDrawable(TigerIcons.drawable(context, icon, fg, sizeDp = 17f))
                    layoutParams = FrameLayout.LayoutParams(dp(17f), dp(17f), Gravity.CENTER)
                })
            }
        } else {
            LinearLayout(context).apply {
                orientation = HORIZONTAL; gravity = Gravity.CENTER; isDuplicateParentStateEnabled = true
                background = pressableBox(baseFill, palette.candidatePressedBg, dp(9f), overlayPressed = true)
                setPadding(if (icon != null) dp(9f) else dp(11f), 0, dp(11f), 0)
                layoutParams = FrameLayout.LayoutParams(LayoutParams.WRAP_CONTENT, dp(34f), Gravity.CENTER)
                minimumWidth = dp(42f)
                if (icon != null) addView(ImageView(context).apply {
                    setImageDrawable(TigerIcons.drawable(context, icon, fg, sizeDp = 15f))
                    layoutParams = LayoutParams(dp(15f), dp(15f)).apply { marginEnd = dp(4f) }
                })
                addView(TextView(context).apply {
                    text = label; typeface = mediumSans; maxLines = 1
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f); setTextColor(fg)
                })
            }
        }
        return FrameLayout(context).apply {
            contentDescription = contentDesc
            isSelected = highlighted
            minimumWidth = dp(if (iconOnly) 44f else 46f)
            minimumHeight = dp(45f)
            layoutParams = LayoutParams(if (iconOnly) dp(44f) else LayoutParams.WRAP_CONTENT, LayoutParams.MATCH_PARENT).apply {
                marginEnd = dp(if (iconOnly) 4f else 5f)
            }
            setOnClickListener { tapHaptic(); onClick() }
            addView(inner)
        }
    }

    private fun renderActivePreedit(snapshot: SessionSnapshot) {
        clearPreeditBtn.visibility = VISIBLE
        topStripRow.importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_AUTO
        topStripRow.removeAllViews()
        if (snapshot.preeditSegments.isNotEmpty()) {
            for (seg in snapshot.preeditSegments) topStripRow.addView(buildPreeditSegmentView(seg))
        } else if (snapshot.rawDisplay.isNotEmpty()) {
            topStripRow.addView(TextView(context).apply {
                text = snapshot.rawDisplay; typeface = Typeface.MONOSPACE
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f); setTextColor(palette.textPrimary)
            })
        }
        topStripScroll.post { topStripScroll.fullScroll(View.FOCUS_RIGHT) }
        updateRightActionButton(true)

        inspectedCandidateText?.let { renderCandidateActionRow(it); return }

        candRow.removeAllViews()
        candScroll.scrollTo(0, 0)
        for ((idx, cand) in snapshot.candidates.withIndex()) {
            if (idx > 1) {
                candRow.addView(View(context).apply {
                    setBackgroundColor(palette.hairlineDivider)
                    layoutParams = LayoutParams(hairline, dp(16f)).apply { marginStart = dp(2f); marginEnd = dp(2f) }
                })
            }
            candRow.addView(buildCandidateItem(idx, cand, false))
        }
        if (isExpanded) renderExpandedCandidates(snapshot)
    }

    private fun renderCandidateActionRow(surface: String) {
        candRow.removeAllViews()
        candScroll.scrollTo(0, 0)
        val preview = if (surface.length > 8) surface.take(8) + "…" else surface
        candRow.addView(TextView(context).apply {
            text = "「$preview」"; typeface = mediumSans
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f); setTextColor(palette.textPrimary)
            setPadding(dp(4f), 0, dp(8f), 0)
        })
        candRow.addView(buildToolbarItem("忘却词频", "忘却此词习惯", true, null) {
            inspectedCandidateText = null
            listener?.onForgetCandidateHabit(surface)
        })
        candRow.addView(buildToolbarItem("复制", "复制该候选词文本", false, TigerIcon.CLIPBOARD) {
            inspectedCandidateText = null
            listener?.onCopyCandidateText(surface)
            lastSnapshot?.let { renderActivePreedit(it) }
        })
        candRow.addView(buildToolbarItem("取消", "取消并返回候选列表", false, null) {
            inspectedCandidateText = null
            lastSnapshot?.let { renderActivePreedit(it) }
        })
    }

    private fun buildPreeditSegmentView(seg: PreeditSegment): View = LinearLayout(context).apply {
        orientation = HORIZONTAL; gravity = Gravity.CENTER_VERTICAL
        layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.WRAP_CONTENT).apply { marginEnd = dp(5f) }
        val bgColor = when (seg.style) {
            "en_verbatim", "en_cap", "en_auto" -> palette.enCapsuleBg
            "py_lookup" -> palette.pyCapsuleBg
            else -> 0
        }
        if (bgColor != 0) {
            background = roundedBox(bgColor, dp(5f))
            setPadding(dp(5f), dp(1f), dp(5f), dp(1f))
        } else {
            setPadding(dp(1f), dp(1f), dp(1f), dp(1f))
        }
        addView(TextView(context).apply {
            text = seg.display; typeface = Typeface.MONOSPACE
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            setTextColor(when {
                seg.style.startsWith("en_") -> palette.enCapsuleText
                seg.style == "py_lookup" -> palette.pyCapsuleText
                seg.frozen -> palette.textSecondary
                seg.style == "tail_raw" -> palette.accentPrimary
                else -> palette.textPrimary
            })
        })
        if (!seg.badge.isNullOrEmpty()) addView(TextView(context).apply {
            text = seg.badge; fontFeatureSettings = "tnum"; typeface = mediumSans
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 9.5f); setTextColor(palette.accentPrimary)
            background = roundedBox(palette.accentSoft, dp(4f))
            setPadding(dp(3.5f), 0, dp(3.5f), 0)
            layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.WRAP_CONTENT).apply { marginStart = dp(2f) }
        })
    }

    private fun buildCandidateItem(zeroIndex: Int, cand: CandidateView, isGrid: Boolean): View {
        val isTop1 = zeroIndex == 0
        val cleanComment = cand.comment?.replace("⚡", "")?.trim().orEmpty()
        val baseFill = when {
            isTop1 -> palette.candidateTop1Bg
            isGrid -> palette.keyAlphaBg
            else -> Color.TRANSPARENT
        }
        val pill = LinearLayout(context).apply {
            orientation = HORIZONTAL; gravity = Gravity.CENTER_VERTICAL; isDuplicateParentStateEnabled = true
            setPadding(dp(11f), 0, dp(11f), 0)
            background = pressableBox(baseFill, palette.candidatePressedBg, dp(if (isGrid) 8.5f else 9f), overlayPressed = true)
            layoutParams = FrameLayout.LayoutParams(LayoutParams.WRAP_CONTENT, dp(if (isGrid) 42f else 36f), Gravity.CENTER)
            minimumWidth = dp(44f)
            addView(TextView(context).apply {
                text = cand.text; maxLines = 1; ellipsize = TextUtils.TruncateAt.END
                setTextSize(TypedValue.COMPLEX_UNIT_SP, if (isTop1) 16.5f else 15.5f)
                setTextColor(if (isTop1) palette.accentPrimary else palette.textPrimary)
                if (isTop1) typeface = mediumSans
            })
            if (cleanComment.isNotEmpty()) addView(TextView(context).apply {
                text = cleanComment; fontFeatureSettings = "tnum"; maxLines = 1; ellipsize = TextUtils.TruncateAt.END
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f); setTextColor(palette.textHint)
                layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.WRAP_CONTENT).apply { marginStart = dp(4f) }
            })
        }
        return FrameLayout(context).apply {
            contentDescription = if (cleanComment.isNotEmpty()) "${cand.text}，$cleanComment" else cand.text
            minimumWidth = dp(48f); minimumHeight = dp(44f)
            layoutParams = if (isGrid) {
                LayoutParams(LayoutParams.WRAP_CONTENT, dp(44f)).apply { marginEnd = dp(6f); bottomMargin = dp(6f) }
            } else {
                LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.MATCH_PARENT).apply { marginEnd = if (isTop1) dp(4f) else 0 }
            }
            setOnClickListener { tapHaptic(); setExpandedState(false); listener?.onSelectCandidate(zeroIndex + 1) }
            setOnLongClickListener {
                tickHaptic()
                if (isExpanded) setExpandedState(false)
                inspectedCandidateText = cand.text
                renderCandidateActionRow(cand.text)
                true
            }
            addView(pill)
        }
    }

    private fun renderExpandedCandidates(snapshot: SessionSnapshot) {
        expandedRowsContainer.removeAllViews()
        val widthPx = (width.takeIf { it > 0 } ?: resources.displayMetrics.widthPixels) - dp(16f)
        fun newRow() = LinearLayout(context).apply {
            orientation = HORIZONTAL; gravity = Gravity.CENTER_VERTICAL
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT)
        }
        var currentRow = newRow()
        var usedWidth = 0
        for ((idx, cand) in snapshot.candidates.withIndex()) {
            val item = buildCandidateItem(idx, cand, true)
            item.measure(MeasureSpec.makeMeasureSpec(widthPx, MeasureSpec.AT_MOST), MeasureSpec.makeMeasureSpec(dp(44f), MeasureSpec.EXACTLY))
            val w = item.measuredWidth + dp(6f)
            if (usedWidth > 0 && usedWidth + w > widthPx) {
                expandedRowsContainer.addView(currentRow)
                currentRow = newRow(); usedWidth = 0
            }
            currentRow.addView(item); usedWidth += w
        }
        if (currentRow.childCount > 0) expandedRowsContainer.addView(currentRow)

        pageStatusLabel.text = "${snapshot.pageIndex + 1} / ${snapshot.totalPages}"
        val hasPrev = snapshot.pageIndex > 0
        val hasNext = snapshot.pageIndex + 1 < snapshot.totalPages
        pagePrevBtn.isEnabled = hasPrev; pagePrevBtn.setTextColor(if (hasPrev) palette.textPrimary else palette.textDisabled)
        pageNextBtn.isEnabled = hasNext; pageNextBtn.setTextColor(if (hasNext) palette.textPrimary else palette.textDisabled)
    }
}
