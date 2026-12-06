package com.tigerime.android.ui.bar

import android.content.Context
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.text.TextUtils
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.FrameLayout
import android.widget.HorizontalScrollView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import com.tigerime.android.bridge.CandidateView
import com.tigerime.android.bridge.PreeditSegment
import com.tigerime.android.bridge.SessionSnapshot
import com.tigerime.android.ui.theme.KeyboardPalette

/**
 * Constant-height (`68dp`) header combining:
 *  - Row 1 (`28dp`): Chime-style segmented Preedit strip (when composing) OR quick 1-tap Toolbar
 *    chips (`2码`, `简/繁`, `` `反查 ``, `粘贴`, `🌐`, `⚙`) when Idle — zero layout shift!
 *  - Row 2 (`40dp`): Scrollable horizontal candidate strip + expand chevron (`⌄`/`⌃`).
 *
 * Also manages an optional full-keyboard-area expandable candidate grid panel so users can browse
 * multi-page candidates comfortably on touch screens.
 */
class PreeditCandidateBar(
    context: Context,
    private var palette: KeyboardPalette,
) : LinearLayout(context) {

    interface Listener {
        fun onSelectCandidate(oneBasedIndex: Int)
        fun onPagePrev()
        fun onPageNext()
        fun onClearPreedit()
        fun onQuickText(text: String)
        fun onTriggerReverseLookup()
        fun onToggleTwoCode()
        fun onToggleTraditional()
        fun onPasteClipboard(text: String)
        fun onSwitchNextIme()
        fun onOpenSettings()
        fun onExpandedChanged(expanded: Boolean)
    }

    var listener: Listener? = null

    private val density = resources.displayMetrics.density
    private fun dp(v: Float): Int = (v * density + 0.5f).toInt()

    private val topStripScroll: HorizontalScrollView
    private val topStripRow: LinearLayout
    private val clearPreeditBtn: TextView

    private val candScroll: HorizontalScrollView
    private val candRow: LinearLayout
    private val expandBtn: TextView
    private val bottomDivider: View

    // Expandable multi-row candidate overlay mounted inside the parent container over KeyboardView
    val expandedPanel: LinearLayout
    private val expandedScroll: ScrollView
    private val expandedRowsContainer: LinearLayout
    private val pageStatusLabel: TextView
    private val pagePrevBtn: TextView
    private val pageNextBtn: TextView

    var isExpanded: Boolean = false
        private set

    private var lastSnapshot: SessionSnapshot? = null
    private var twoCodeEnabled: Boolean = true
    private var traditionalEnabled: Boolean = false
    private var clipboardSnippet: String? = null

    private val idleQuickPunct = listOf("，", "。", "？", "！", "、", "：", "“”", "；", "/", "`")

    init {
        orientation = VERTICAL
        layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, dp(68f))

        // Row 1: Preedit / Toolbar strip (28dp)
        val row1 = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, dp(28f))
            setPadding(dp(8f), 0, dp(6f), 0)
        }

        topStripRow = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        topStripScroll = HorizontalScrollView(context).apply {
            isHorizontalScrollBarEnabled = false
            layoutParams = LayoutParams(0, LayoutParams.MATCH_PARENT, 1f)
            addView(topStripRow)
        }

        clearPreeditBtn = TextView(context).apply {
            text = "✕"
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            gravity = Gravity.CENTER
            visibility = GONE
            setPadding(dp(8f), 0, dp(8f), 0)
            setOnClickListener { listener?.onClearPreedit() }
        }

        row1.addView(topStripScroll)
        row1.addView(clearPreeditBtn)
        addView(row1)

        // Row 2: Candidate strip + expand chevron (39dp)
        val row2 = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, dp(39f))
            setPadding(dp(6f), 0, dp(4f), 0)
        }

        candRow = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        candScroll = HorizontalScrollView(context).apply {
            isHorizontalScrollBarEnabled = false
            layoutParams = LayoutParams(0, LayoutParams.MATCH_PARENT, 1f)
            addView(candRow)
        }

        expandBtn = TextView(context).apply {
            text = "⌄"
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 16f)
            gravity = Gravity.CENTER
            visibility = GONE
            layoutParams = LayoutParams(dp(38f), LayoutParams.MATCH_PARENT)
            setOnClickListener { setExpandedState(!isExpanded) }
        }

        row2.addView(candScroll)
        row2.addView(expandBtn)
        addView(row2)

        bottomDivider = View(context).apply {
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, dp(1f))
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
            setPadding(dp(8f), dp(8f), dp(8f), dp(8f))
        }
        expandedScroll = ScrollView(context).apply {
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, 0, 1f)
            addView(expandedRowsContainer)
        }

        val footer = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, dp(42f))
            setPadding(dp(10f), dp(4f), dp(10f), dp(4f))
        }

        pagePrevBtn = makeFooterButton("‹ 上一页") { listener?.onPagePrev() }
        pageNextBtn = makeFooterButton("下一页 ›") { listener?.onPageNext() }
        pageStatusLabel = TextView(context).apply {
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            gravity = Gravity.CENTER
            layoutParams = LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f)
        }
        val closeSheetBtn = makeFooterButton("返回键盘 ⌃") { setExpandedState(false) }

        footer.addView(pagePrevBtn)
        footer.addView(pageStatusLabel)
        footer.addView(pageNextBtn)
        footer.addView(View(context).apply { layoutParams = LayoutParams(dp(8f), 1) })
        footer.addView(closeSheetBtn)

        expandedPanel.addView(expandedScroll)
        expandedPanel.addView(footer)

        applyPaletteColors()
        renderIdleState()
    }

    private fun makeFooterButton(label: String, onClick: () -> Unit): TextView {
        return TextView(context).apply {
            text = label
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            gravity = Gravity.CENTER
            setPadding(dp(12f), dp(5f), dp(12f), dp(5f))
            setOnClickListener { onClick() }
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

    fun updateQuickStates(twoCode: Boolean, traditional: Boolean, clipboardText: String?) {
        twoCodeEnabled = twoCode
        traditionalEnabled = traditional
        clipboardSnippet = clipboardText?.trim()?.takeIf { it.isNotEmpty() }
        val snap = lastSnapshot
        if (snap == null || !snap.hasActivePreedit) {
            renderIdleState()
        }
    }

    fun setExpandedState(expanded: Boolean) {
        if (isExpanded == expanded) return
        isExpanded = expanded
        expandedPanel.visibility = if (expanded) VISIBLE else GONE
        expandBtn.text = if (expanded) "⌃" else "⌄"
        listener?.onExpandedChanged(expanded)
    }

    fun renderSnapshot(snapshot: SessionSnapshot?) {
        lastSnapshot = snapshot
        if (snapshot == null || !snapshot.hasActivePreedit) {
            if (isExpanded) setExpandedState(false)
            renderIdleState()
        } else {
            renderActivePreedit(snapshot)
        }
    }

    private fun applyPaletteColors() {
        setBackgroundColor(palette.barBg)
        bottomDivider.setBackgroundColor(palette.barDivider)
        clearPreeditBtn.setTextColor(palette.textSecondary)
        expandBtn.setTextColor(palette.textPrimary)
        expandedPanel.setBackgroundColor(palette.keyboardBg)
        pageStatusLabel.setTextColor(palette.textSecondary)

        for (btn in listOf(pagePrevBtn, pageNextBtn)) {
            btn.setTextColor(palette.textPrimary)
            btn.background = pillDrawable(palette.keyFuncBg, dp(6f))
        }
        // Style "返回键盘" button at end of footer
        val footer = expandedPanel.getChildAt(1) as LinearLayout
        val closeBtn = footer.getChildAt(footer.childCount - 1) as TextView
        closeBtn.setTextColor(palette.accentAmber)
        closeBtn.background = pillDrawable(palette.accentAmberSoft, dp(6f))
    }

    private fun renderIdleState() {
        clearPreeditBtn.visibility = GONE
        expandBtn.visibility = GONE

        // Top row: Quick toolbar chips
        topStripRow.removeAllViews()
        addToolbarChip(
            label = if (twoCodeEnabled) "2码巡航 · 开" else "2/3/4标准",
            highlighted = twoCodeEnabled,
        ) { listener?.onToggleTwoCode() }

        addToolbarChip(
            label = if (traditionalEnabled) "繁" else "简",
            highlighted = traditionalEnabled,
        ) { listener?.onToggleTraditional() }

        addToolbarChip(label = "` 拼音拆根", highlighted = false) {
            listener?.onTriggerReverseLookup()
        }

        val clip = clipboardSnippet
        if (!clip.isNullOrEmpty()) {
            val preview = if (clip.length > 10) clip.take(10) + "…" else clip
            addToolbarChip(label = "📋 $preview", highlighted = false) {
                listener?.onPasteClipboard(clip)
            }
        }

        addToolbarChip(label = "🌐 切换", highlighted = false) {
            listener?.onSwitchNextIme()
        }

        addToolbarChip(label = "⚙ 设置", highlighted = false) {
            listener?.onOpenSettings()
        }

        // Candidate row: Idle quick punctuation strip
        candRow.removeAllViews()
        for (sym in idleQuickPunct) {
            val chip = TextView(context).apply {
                text = if (sym == "`") "`反查" else sym
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f)
                setTextColor(palette.textSecondary)
                gravity = Gravity.CENTER
                setPadding(dp(12f), dp(4f), dp(12f), dp(4f))
                setOnClickListener {
                    if (sym == "`") {
                        listener?.onTriggerReverseLookup()
                    } else if (sym == "“”") {
                        listener?.onQuickText("\"")
                    } else {
                        listener?.onQuickText(sym)
                    }
                }
            }
            candRow.addView(chip)
        }
    }

    private fun addToolbarChip(label: String, highlighted: Boolean, onClick: () -> Unit) {
        val tv = TextView(context).apply {
            text = label
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            setTextColor(if (highlighted) palette.accentAmber else palette.textSecondary)
            background = pillDrawable(
                if (highlighted) palette.accentAmberSoft else palette.keyFuncBg,
                dp(10f),
            )
            setPadding(dp(8f), dp(2f), dp(8f), dp(2f))
            layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.WRAP_CONTENT).apply {
                marginEnd = dp(6f)
            }
            setOnClickListener { onClick() }
        }
        topStripRow.addView(tv)
    }

    private fun renderActivePreedit(snapshot: SessionSnapshot) {
        clearPreeditBtn.visibility = VISIBLE
        topStripRow.removeAllViews()

        if (snapshot.preeditSegments.isNotEmpty()) {
            for (seg in snapshot.preeditSegments) {
                topStripRow.addView(buildPreeditSegmentView(seg))
            }
        } else if (snapshot.rawDisplay.isNotEmpty()) {
            val rawTv = TextView(context).apply {
                text = snapshot.rawDisplay
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
                setTextColor(palette.textPrimary)
            }
            topStripRow.addView(rawTv)
        }

        if (snapshot.neuralPending) {
            val pendingBadge = TextView(context).apply {
                text = "⚡精排中"
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 10f)
                setTextColor(palette.accentAmber)
                setPadding(dp(6f), 0, dp(2f), 0)
            }
            topStripRow.addView(pendingBadge)
        }

        // Scroll preedit bar to the right tail as user types long sentences
        topStripScroll.post { topStripScroll.fullScroll(View.FOCUS_RIGHT) }

        // Render Candidate Strip
        candRow.removeAllViews()
        candScroll.scrollTo(0, 0)
        val cands = snapshot.candidates
        expandBtn.visibility = if (cands.size > 2 || snapshot.totalPages > 1) VISIBLE else GONE

        for ((idx, cand) in cands.withIndex()) {
            candRow.addView(buildCandidateItem(idx, cand, isGrid = false))
        }

        if (isExpanded) {
            renderExpandedCandidates(snapshot)
        }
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
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            setTextColor(
                when {
                    seg.style.startsWith("en_") -> palette.enCapsuleText
                    seg.style == "py_lookup" -> palette.pyCapsuleText
                    seg.frozen -> palette.textSecondary
                    seg.style == "tail_raw" -> palette.accentAmber
                    else -> palette.textPrimary
                }
            )
            if (!seg.frozen && seg.style == "active_zh") {
                typeface = Typeface.DEFAULT_BOLD
            }
        }
        wrap.addView(textTv)

        if (!seg.badge.isNullOrEmpty()) {
            val badgeTv = TextView(context).apply {
                text = seg.badge
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 9.5f)
                setTextColor(palette.accentAmber)
                background = pillDrawable(palette.accentAmberSoft, dp(4f))
                setPadding(dp(3f), 0, dp(3f), 0)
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
        val box = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            val padH = if (isGrid) dp(10f) else dp(10f)
            val padV = if (isGrid) dp(7f) else dp(4f)
            setPadding(padH, padV, padH, padV)
            if (isTop1) {
                background = pillDrawable(palette.candidateTop1Bg, dp(8f))
            } else if (isGrid) {
                background = pillDrawable(palette.keyAlphaBg, dp(8f))
            }
            layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.WRAP_CONTENT).apply {
                marginEnd = dp(6f)
                if (isGrid) bottomMargin = dp(6f)
            }
            setOnClickListener {
                setExpandedState(false)
                listener?.onSelectCandidate(zeroIndex + 1)
            }
        }

        val surfaceTv = TextView(context).apply {
            text = cand.text
            setTextSize(TypedValue.COMPLEX_UNIT_SP, if (isTop1) 16.5f else 15.5f)
            setTextColor(if (isTop1) palette.accentAmber else palette.textPrimary)
            if (isTop1) typeface = Typeface.DEFAULT_BOLD
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
        }
        box.addView(surfaceTv)

        if (!cand.comment.isNullOrEmpty()) {
            val commentTv = TextView(context).apply {
                text = cand.comment
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
                setTextColor(palette.textHint)
                maxLines = 1
                ellipsize = TextUtils.TruncateAt.END
                layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.WRAP_CONTENT).apply {
                    marginStart = dp(4f)
                }
            }
            box.addView(commentTv)
        }
        return box
    }

    private fun renderExpandedCandidates(snapshot: SessionSnapshot) {
        expandedRowsContainer.removeAllViews()
        val widthPx = resources.displayMetrics.widthPixels - dp(16f)
        var currentRow = newGridRow()
        var usedWidth = 0

        for ((idx, cand) in snapshot.candidates.withIndex()) {
            val item = buildCandidateItem(idx, cand, isGrid = true)
            item.measure(
                MeasureSpec.makeMeasureSpec(widthPx, MeasureSpec.AT_MOST),
                MeasureSpec.makeMeasureSpec(0, MeasureSpec.UNSPECIFIED),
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

        pageStatusLabel.text = "第 ${snapshot.pageIndex + 1} / ${snapshot.totalPages} 页"
        pagePrevBtn.alpha = if (snapshot.pageIndex > 0) 1.0f else 0.38f
        pagePrevBtn.isEnabled = snapshot.pageIndex > 0
        pageNextBtn.alpha = if (snapshot.pageIndex + 1 < snapshot.totalPages) 1.0f else 0.38f
        pageNextBtn.isEnabled = snapshot.pageIndex + 1 < snapshot.totalPages
    }

    private fun newGridRow(): LinearLayout = LinearLayout(context).apply {
        orientation = HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT)
    }

    private fun pillDrawable(color: Int, radiusPx: Int): GradientDrawable {
        return GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = radiusPx.toFloat()
            setColor(color)
        }
    }
}
