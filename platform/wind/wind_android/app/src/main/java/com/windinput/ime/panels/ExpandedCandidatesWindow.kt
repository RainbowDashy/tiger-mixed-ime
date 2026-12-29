package com.windinput.ime.panels

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Typeface
import android.text.SpannableStringBuilder
import android.text.TextUtils
import android.text.style.ForegroundColorSpan
import android.text.style.RelativeSizeSpan
import android.text.style.StyleSpan
import android.text.style.UnderlineSpan
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.recyclerview.widget.GridLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.windinput.ime.core.LeadingReading
import com.windinput.ime.core.TextSegment
import com.windinput.ime.keyboard.CandidateBarView
import com.windinput.ime.keyboard.CandidateText
import com.windinput.ime.keyboard.InputWindow
import com.windinput.ime.keyboard.OneHandStrip
import com.windinput.ime.keyboard.Palette
import com.windinput.ime.keyboard.setHapticClick

/**
 * 展开式候选面板：条区的展开钮进入，整个面板区铺开全部候选。
 *
 * 采用 12 列自适应跨列网格（[ExpandedCandidateLayout]）：
 * - 单字/短词保留 4 列（有读法栏时 3 列）紧凑选字效率；
 * - 中等词组自动占 3 列或 2 列；
 * - 长整句自动独占整行，并在超长时动态微缩字号与多行换行，彻底消除“每格最多 6 字”截断。
 *
 * # 为什么不用 PanelScaffold
 *
 * 它没有自己的标题栏与返回按钮：**选中即原位返回**，或点条区尾格返回。
 * [keepsBar] 为 true，视图高度取键盘高度而非整体面板高，前后总高不变、键盘不跳。
 */
class ExpandedCandidatesWindow(private val listener: Listener) : InputWindow() {

    override val keepsBar: Boolean get() = true

    interface Listener {
        fun onExpandedCandidateSelected(index: Int)

        /** 按文本稳定点选：携带点击瞬间该格显示的候选文本，防异步重排误选 */
        fun onExpandedCandidateSelected(index: Int, expectedText: String) =
            onExpandedCandidateSelected(index)

        /** 长按某个候选：弹候选菜单（与候选栏长按同一个菜单） */
        fun onExpandedCandidateLongPressed(index: Int) = Unit

        /** 按文本稳定长按：携带长按瞬间该格显示的候选文本，防异步重排误操作 */
        fun onExpandedCandidateLongPressed(index: Int, expectedText: String) =
            onExpandedCandidateLongPressed(index)

        /** 滚到接近底部、且核心那边还有更多：请求续取一段 */
        fun onNeedMoreCandidates()

        /** 点了左栏的一种读法：候选按它重算（编码不动） */
        fun onReadingTapped(reading: LeadingReading) = Unit
    }

    private companion object {
        /** 读法栏占面板宽度的比例 */
        const val READING_COLUMN_RATIO = 0.22f

        /** 距底部还剩几条就预约续取：不按 spanCount 乘，免得全行整句场景过早触发 */
        const val PREFETCH_ITEMS = 8
    }

    private var grid: RecyclerView? = null
    private var gridLayout: GridLayoutManager? = null
    private var readingScroll: ScrollView? = null
    private var readingList: LinearLayout? = null
    private var readings: List<LeadingReading> = emptyList()
    private var oneHandMode: String = OneHandStrip.OFF
    private val adapter = CandidateAdapter(
        onClick = { idx, text -> listener.onExpandedCandidateSelected(idx, text) },
        onLongClick = { idx, text -> listener.onExpandedCandidateLongPressed(idx, text) },
    )

    /** 已请求续取、尚未到货：挡住重复请求 */
    private var loadingMore = false

    /** 合并去重的宽度同步任务：不在 layout 回调中提前改写 cachedSpans，避免与当前帧布局失步 */
    private val syncGridWidth = Runnable {
        val rv = grid ?: return@Runnable
        val w = rv.width
        if (w > 0 && adapter.setLayoutContext(w, readings.isNotEmpty())) {
            gridLayout?.spanSizeLookup?.invalidateSpanIndexCache()
            adapter.notifySpansChanged()
        }
    }

    /** 同步单手模式（右手模式下独占整行的长句同步右对齐，方便右手拇指点选） */
    fun setOneHandMode(mode: String) {
        if (oneHandMode == mode) return
        oneHandMode = mode
        adapter.setRightAligned(mode == OneHandStrip.RIGHT)
    }

    /** 会话候选更新入口（附着与否都先存着）：新一轮候选，回到顶部 */
    fun setCandidates(
        items: List<String>,
        comments: List<String> = emptyList(),
        segments: List<List<TextSegment>> = emptyList(),
    ) {
        loadingMore = false
        gridLayout?.spanSizeLookup?.invalidateSpanIndexCache()
        adapter.submit(items, comments, segments)
        grid?.scrollToPosition(0)
    }

    /** 核心扩容重建后整份替换，**不回到顶部**（用户正往下滑） */
    fun replaceCandidates(
        items: List<String>,
        comments: List<String>,
        segments: List<List<TextSegment>> = emptyList(),
    ) {
        loadingMore = false
        gridLayout?.spanSizeLookup?.invalidateSpanIndexCache()
        adapter.submit(items, comments, segments)
    }

    /** 续取到货：**只通知新增区间**，不动已绑定的 ViewHolder */
    fun appendCandidates(
        more: List<String>,
        moreComments: List<String> = emptyList(),
        moreSegments: List<List<TextSegment>> = emptyList(),
    ) {
        loadingMore = false
        if (more.isEmpty()) return
        gridLayout?.spanSizeLookup?.invalidateSpanIndexCache()
        adapter.append(more, moreComments, moreSegments)
    }

    private fun readingWidthPx(screenWidth: Int): Int =
        (screenWidth * READING_COLUMN_RATIO).toInt()

    private fun targetGridWidthPx(containerWidth: Int, screenWidth: Int, readingsVisible: Boolean): Int {
        val readingW = if (readingsVisible) readingWidthPx(screenWidth) else 0
        return (containerWidth - readingW).coerceAtLeast(1)
    }

    override fun onCreateView(context: Context): View {
        val density = context.resources.displayMetrics.density
        val screenWidth = context.resources.displayMetrics.widthPixels
        val readingW = readingWidthPx(screenWidth)
        adapter.setDensity(density)
        adapter.setRightAligned(oneHandMode == OneHandStrip.RIGHT)
        adapter.setLayoutContext(
            targetGridWidthPx(screenWidth, screenWidth, readings.isNotEmpty()),
            readings.isNotEmpty(),
        )

        val lm = GridLayoutManager(context, ExpandedCandidateLayout.TOTAL_SPAN).apply {
            spanSizeLookup = object : GridLayoutManager.SpanSizeLookup() {
                override fun getSpanSize(position: Int): Int = adapter.spanForPosition(position)
            }.also { it.isSpanIndexCacheEnabled = true }
        }
        gridLayout = lm
        grid = RecyclerView(context).apply {
            layoutManager = lm
            adapter = this@ExpandedCandidatesWindow.adapter
            setBackgroundColor(Palette.current.panelBackground)
            addItemDecoration(FullRowDividerDecoration(density, this@ExpandedCandidatesWindow.adapter))
            addOnLayoutChangeListener { _, left, _, right, _, _, _, _, _ ->
                val newW = right - left
                if (newW > 0 &&
                    this@ExpandedCandidatesWindow.adapter.needsLayoutContextUpdate(newW, readings.isNotEmpty())
                ) {
                    removeCallbacks(syncGridWidth)
                    post(syncGridWidth)
                }
            }
            addOnAttachStateChangeListener(
                object : View.OnAttachStateChangeListener {
                    override fun onViewAttachedToWindow(v: View) = Unit
                    override fun onViewDetachedFromWindow(v: View) {
                        v.removeCallbacks(syncGridWidth)
                    }
                },
            )
            addOnScrollListener(
                object : RecyclerView.OnScrollListener() {
                    override fun onScrolled(rv: RecyclerView, dx: Int, dy: Int) {
                        if (loadingMore || dy <= 0) return
                        val last = lm.findLastVisibleItemPosition()
                        val threshold = this@ExpandedCandidatesWindow.adapter.itemCount - PREFETCH_ITEMS
                        if (last >= threshold) {
                            loadingMore = true
                            listener.onNeedMoreCandidates()
                        }
                    }
                },
            )
        }
        // 读法栏：最前面那个单元的几种读法，点一个候选就按它重算（编码不动）。没得选时整栏收起
        val list = LinearLayout(context).apply { orientation = LinearLayout.VERTICAL }
        readingList = list
        readingScroll = ScrollView(context).apply {
            visibility = View.GONE
            setBackgroundColor(Palette.current.background)
            isVerticalScrollBarEnabled = false
            addView(
                list,
                ViewGroup.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                ),
            )
        }
        val root = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            // 锁 LTR：保证读法栏始终在物理左侧、单手右手对齐始终靠物理右侧，与 BarView / oneHandRow 一致
            layoutDirection = View.LAYOUT_DIRECTION_LTR
            addView(
                readingScroll,
                LinearLayout.LayoutParams(
                    readingW,
                    ViewGroup.LayoutParams.MATCH_PARENT,
                ),
            )
            addView(grid, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, 1f))
        }
        // 条区留着（keepsBar），故只占键盘四行的高度，前后总高不变、键盘不跳
        root.layoutParams = ViewGroup.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT,
            PanelScaffold.keyboardHeightPx(context),
        )
        renderReadings()
        return root
    }

    /** 读法栏数据到达（附着与否都先存着）。空 = 没得选，栏收起、网格恢复满宽。 */
    fun setReadings(list: List<LeadingReading>) {
        readings = list
        renderReadings()
    }

    private fun renderReadings() {
        val list = readingList ?: return
        list.removeAllViews()
        val show = readings.isNotEmpty()
        readingScroll?.visibility = if (show) View.VISIBLE else View.GONE
        val ctx = list.context
        val screenWidth = ctx.resources.displayMetrics.widthPixels
        val containerW = (grid?.parent as? View)?.width?.takeIf { it > 0 } ?: screenWidth
        val targetW = targetGridWidthPx(containerW, screenWidth, show)
        grid?.removeCallbacks(syncGridWidth)
        if (adapter.setLayoutContext(targetW, show)) {
            gridLayout?.spanSizeLookup?.invalidateSpanIndexCache()
            adapter.notifySpansChanged()
        }
        if (!show) return
        val density = ctx.resources.displayMetrics.density
        val palette = Palette.current
        for (r in readings) {
            val row = TextView(ctx).apply {
                text = r.label
                textSize = 17f
                gravity = Gravity.CENTER_VERTICAL
                setPadding((14 * density).toInt(), 0, (6 * density).toInt(), 0)
                setTextColor(if (r.selected) palette.accentText else palette.text)
                if (r.selected) {
                    background = android.graphics.drawable.GradientDrawable().apply {
                        cornerRadius = 8 * density
                        setColor(palette.accentSoft)
                    }
                }
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    (46 * density).toInt(),
                ).apply { setMargins((4 * density).toInt(), 0, (4 * density).toInt(), 0) }
                setHapticClick { listener.onReadingTapped(r) }
            }
            list.addView(row)
        }
    }

    /** 独占整行的长句之间画一道淡色细线，视觉分界清晰但不加序号干扰 */
    private class FullRowDividerDecoration(
        density: Float,
        private val adapter: CandidateAdapter,
    ) : RecyclerView.ItemDecoration() {

        private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Palette.current.separator
            strokeWidth = (0.75f * density).coerceAtLeast(1f)
        }
        private val insetH = 12 * density

        override fun onDrawOver(c: Canvas, parent: RecyclerView, state: RecyclerView.State) {
            val count = parent.childCount
            val lastAdapterPos = adapter.itemCount - 1
            for (i in 0 until count) {
                val child = parent.getChildAt(i)
                val pos = parent.getChildAdapterPosition(child)
                if (pos < 0 || pos >= lastAdapterPos) continue
                if (adapter.spanForPosition(pos) == ExpandedCandidateLayout.TOTAL_SPAN) {
                    val y = child.bottom.toFloat()
                    c.drawLine(insetH, y, parent.width - insetH, y, paint)
                }
            }
        }
    }

    private class CandidateAdapter(
        private val onClick: (Int, String) -> Unit,
        private val onLongClick: (Int, String) -> Unit,
    ) : RecyclerView.Adapter<CandidateAdapter.Holder>() {

        private var items: List<String> = emptyList()
        private var comments: List<String> = emptyList()
        private var segments: List<List<TextSegment>> = emptyList()

        /** 初值 0f 确保 mdpi (density=1f) 设备首次调用 setDensity 也必然初始化画笔字号 */
        private var density = 0f
        private var gridWidthPx = 0
        private var hasReadings = false
        private var rightAligned = false

        private val measurePaint = Paint(Paint.ANTI_ALIAS_FLAG)
        private val diffMeasurePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { isFakeBoldText = true }
        private val commentMeasurePaint = Paint(Paint.ANTI_ALIAS_FLAG)

        /** 缓存每条候选对应的列宽（12 列制）与基准字号下的自然文本宽度（px） */
        private val cachedSpans = mutableListOf<Int>()
        private val cachedTextWidths = mutableListOf<Float>()

        fun setDensity(d: Float) {
            if (d <= 0f || density == d) return
            density = d
            measurePaint.textSize = ExpandedCandidateLayout.BASE_TEXT_DP * density
            diffMeasurePaint.textSize = measurePaint.textSize
            commentMeasurePaint.textSize = measurePaint.textSize * COMMENT_SCALE
            if (items.isNotEmpty() && gridWidthPx > 0) {
                recomputeSpansFrom(0)
            }
        }

        fun needsLayoutContextUpdate(widthPx: Int, readingsVisible: Boolean): Boolean =
            widthPx != gridWidthPx || readingsVisible != hasReadings

        fun setLayoutContext(widthPx: Int, readingsVisible: Boolean): Boolean {
            if (!needsLayoutContextUpdate(widthPx, readingsVisible)) return false
            gridWidthPx = widthPx
            hasReadings = readingsVisible
            recomputeSpansFrom(0)
            return true
        }

        @Suppress("NotifyDataSetChanged")
        fun setRightAligned(right: Boolean) {
            if (rightAligned == right) return
            rightAligned = right
            notifyDataSetChanged()
        }

        @Suppress("NotifyDataSetChanged")
        fun notifySpansChanged() {
            notifyDataSetChanged()
        }

        @Suppress("NotifyDataSetChanged")
        fun submit(newItems: List<String>, newComments: List<String>, newSegments: List<List<TextSegment>>) {
            items = newItems
            comments = newComments
            segments = newSegments
            cachedSpans.clear()
            cachedTextWidths.clear()
            recomputeSpansFrom(0)
            notifyDataSetChanged()
        }

        /** 追加：只计算新增区间的 span，并只通知新增区间 */
        fun append(more: List<String>, moreComments: List<String>, moreSegments: List<List<TextSegment>>) {
            val from = items.size
            if (moreComments.isNotEmpty()) {
                comments = CandidateBarView.alignComments(comments, from) + moreComments
            }
            if (moreSegments.isNotEmpty()) {
                segments = CandidateText.align(segments, from, emptyList()) + moreSegments
            }
            items = items + more
            recomputeSpansFrom(from)
            notifyItemRangeInserted(from, more.size)
        }

        fun spanForPosition(position: Int): Int =
            cachedSpans.getOrElse(position) { if (hasReadings) 4 else 3 }

        private fun recomputeSpansFrom(from: Int) {
            if (from == 0) {
                cachedSpans.clear()
                cachedTextWidths.clear()
            }
            val effectiveDensity = if (density > 0f) density else 1f
            val cellMarginPx = 24f * effectiveDensity
            val spaceW = measurePaint.measureText(" ")
            for (i in from until items.size) {
                val bodyW = CandidateText.widthByRole(items[i], segments.getOrNull(i)) { t, role ->
                    (if (role == TextSegment.ROLE_DIFF) diffMeasurePaint else measurePaint).measureText(t)
                }
                val comment = comments.getOrNull(i).orEmpty()
                val commentW = if (comment.isEmpty()) 0f else spaceW + commentMeasurePaint.measureText(comment)
                val textW = bodyW + commentW
                cachedTextWidths += textW
                cachedSpans += ExpandedCandidateLayout.spanForItem(
                    itemTotalWidthPx = textW + cellMarginPx,
                    availWidthPx = gridWidthPx.toFloat(),
                    hasReadings = hasReadings,
                )
            }
        }

        class Holder(val view: TextView) : RecyclerView.ViewHolder(view)

        override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): Holder {
            val d = parent.resources.displayMetrics.density
            if (density != d) setDensity(d)
            val tv = TextView(parent.context).apply {
                layoutDirection = View.LAYOUT_DIRECTION_LTR
                setTextSize(TypedValue.COMPLEX_UNIT_DIP, ExpandedCandidateLayout.BASE_TEXT_DP)
                gravity = Gravity.CENTER
                setTextColor(Palette.current.text)
                layoutParams = RecyclerView.LayoutParams(
                    RecyclerView.LayoutParams.MATCH_PARENT,
                    (46 * d).toInt(),
                )
            }
            return Holder(tv)
        }

        override fun onBindViewHolder(holder: Holder, position: Int) {
            val tv = holder.view
            val span = spanForPosition(position)
            val isFullRow = span == ExpandedCandidateLayout.TOTAL_SPAN
            val textW = cachedTextWidths.getOrElse(position) { 0f }
            val minRowH = (46 * density).toInt()
            val lp = tv.layoutParams as RecyclerView.LayoutParams

            if (isFullRow) {
                val padH = (14 * density).toInt()
                val padV = (10 * density).toInt()
                lp.height = RecyclerView.LayoutParams.WRAP_CONTENT
                tv.layoutParams = lp
                tv.minHeight = minRowH
                tv.setPadding(padH, padV, padH, padV)
                tv.gravity = Gravity.CENTER_VERTICAL or if (rightAligned) Gravity.END else Gravity.START
                tv.maxLines = 3
                tv.ellipsize = TextUtils.TruncateAt.END
                val availW = (gridWidthPx - padH * 2).toFloat().coerceAtLeast(1f)
                val dp = ExpandedCandidateLayout.fullRowTextSizeDp(textW, availW)
                tv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, dp)
            } else {
                val padH = (6 * density).toInt()
                lp.height = minRowH
                tv.layoutParams = lp
                tv.minHeight = minRowH
                tv.setPadding(padH, 0, padH, 0)
                tv.gravity = Gravity.CENTER
                tv.maxLines = 1
                tv.ellipsize = TextUtils.TruncateAt.END
                val cellW = (gridWidthPx * (span.toFloat() / ExpandedCandidateLayout.TOTAL_SPAN) - padH * 2)
                    .coerceAtLeast(1f)
                val dp = ExpandedCandidateLayout.cellTextSizeDp(textW, cellW)
                tv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, dp)
            }

            tv.setTextColor(if (position == 0) Palette.current.candidateSelected else Palette.current.text)

            val comment = comments.getOrNull(position).orEmpty()
            val segs = segments.getOrNull(position)
            tv.text = if (comment.isEmpty() && segs.isNullOrEmpty()) {
                items[position]
            } else {
                SpannableStringBuilder().apply {
                    if (segs.isNullOrEmpty()) {
                        append(items[position])
                    } else {
                        for (s in segs) {
                            val start = length
                            append(s.text)
                            if (CandidateText.isDiff(s)) {
                                setSpan(ForegroundColorSpan(CandidateText.diffColor(Palette.current)), start, length, 0)
                                setSpan(StyleSpan(Typeface.BOLD), start, length, 0)
                                setSpan(UnderlineSpan(), start, length, 0)
                            } else if (CandidateText.isHint(s)) {
                                val color = CandidateText.hintColor(Palette.current)
                                setSpan(ForegroundColorSpan(color), start, length, 0)
                            }
                        }
                    }
                    if (comment.isNotEmpty()) {
                        append(' ')
                        val start = length
                        append(comment)
                        setSpan(RelativeSizeSpan(COMMENT_SCALE), start, length, 0)
                        setSpan(ForegroundColorSpan(Palette.current.hint), start, length, 0)
                    }
                }
            }
            val itemText = items[position]
            tv.setHapticClick {
                val pos = holder.bindingAdapterPosition.takeIf { it != RecyclerView.NO_POSITION } ?: position
                onClick(pos, itemText)
            }
            tv.setOnLongClickListener {
                val pos = holder.bindingAdapterPosition.takeIf { it != RecyclerView.NO_POSITION } ?: position
                onLongClick(pos, itemText)
                true
            }
        }

        override fun getItemCount() = items.size

        companion object {
            private const val COMMENT_SCALE = 0.6f
        }
    }
}
