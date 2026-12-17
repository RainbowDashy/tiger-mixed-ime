package com.windinput.ime.settings

import android.util.Log
import android.widget.Toast
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.sizeIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.windinput.ime.WindInputApp
import com.windinput.ime.core.DataDirs
import com.windinput.ime.core.UserConfig
import com.windinput.ime.keyboard.KeyAction
import com.windinput.ime.keyboard.KeyDef
import com.windinput.ime.keyboard.KeyboardLayer
import com.windinput.ime.keyboard.LayoutRepository
import com.windinput.ime.keyboard.LayoutTweaks
import com.windinput.ime.keyboard.keymap.Gesture
import com.windinput.ime.keyboard.keymap.GestureOverride
import com.windinput.ime.keyboard.keymap.KeyOutput
import com.windinput.ime.keyboard.keymap.KeymapMerge
import com.windinput.ime.keyboard.keymap.KeymapMigration
import com.windinput.ime.keyboard.keymap.KeymapParseResult
import com.windinput.ime.keyboard.keymap.KeymapParser
import com.windinput.ime.keyboard.keymap.KeymapWriter
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import top.yukonga.miuix.kmp.basic.Card
import top.yukonga.miuix.kmp.basic.Text
import top.yukonga.miuix.kmp.basic.TextButton
import top.yukonga.miuix.kmp.basic.TextField
import top.yukonga.miuix.kmp.theme.MiuixTheme
import java.io.File

internal const val SUB_KEYMAP_EDITOR = "自定义键位"

/** 页面编辑的层：字母层（数字 / 符号层受保护，不开放破坏返回的覆盖） */
private const val EDIT_LAYER = "letters"

/**
 * 进程内编辑缓存 + 串行异步落盘：
 * - 入口摘要读内存缓存，不阻塞主线程做磁盘 I/O 与 ANTLR 解析；
 * - 每次改动立即更新缓存并递增 [revision]，同时排队在独立 IO 作用域写盘——返回上级页、切去别的应用试打、
 *   或点击「恢复默认」都不会丢改动、不互相踩 `.tmp`，摘要在返回第 0 帧即反映最新状态。
 */
internal object KeymapEditorCache {
    private const val TAG = "KeymapEditorCache"
    private val writeLock = Mutex()
    private val writeScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

    var revision by mutableIntStateOf(0)
        private set

    @Volatile
    private var cachedEdits: Map<String, Map<Gesture, GestureOverride>>? = null

    fun peekEdits(): Map<String, Map<Gesture, GestureOverride>>? = cachedEdits

    suspend fun ensureLoaded(dirs: DataDirs): Map<String, Map<Gesture, GestureOverride>> {
        cachedEdits?.let { return it }
        return withContext(Dispatchers.IO) {
            writeLock.withLock {
                cachedEdits?.let { return@withLock it }
                KeymapMigration.migrate(UserConfig(dirs.keyboardConfigFile), dirs.keymapEditorFile, dirs::resolveDataFile)
                val loaded = KeymapParser.load(dirs.keymapEditorFile).layers[EDIT_LAYER].orEmpty()
                cachedEdits = loaded
                revision++
                loaded
            }
        }
    }

    fun save(
        file: File,
        edits: Map<String, Map<Gesture, GestureOverride>>,
        onError: ((String) -> Unit)? = null,
    ) {
        cachedEdits = edits
        revision++
        writeScope.launch {
            val err = persistLocked(file, edits)
            if (err != null && onError != null) {
                withContext(Dispatchers.Main) { onError(err) }
            }
        }
    }

    suspend fun saveNow(file: File, edits: Map<String, Map<Gesture, GestureOverride>>): String? {
        cachedEdits = edits
        revision++
        return withContext(Dispatchers.IO) { persistLocked(file, edits) }
    }

    fun invalidate() {
        cachedEdits = null
        revision++
    }

    private suspend fun persistLocked(
        file: File,
        edits: Map<String, Map<Gesture, GestureOverride>>,
    ): String? = writeLock.withLock {
        try {
            KeymapWriter.writeFile(file, if (edits.isEmpty()) emptyMap() else mapOf(EDIT_LAYER to edits))
            null
        } catch (e: Exception) {
            Log.w(TAG, "保存自定义键位失败", e)
            e.message ?: e.toString()
        }
    }
}

/** 键盘页底部的入口：汇总当前自定义键位与底行排法的调整状态 */
@Composable
internal fun KeymapEditorEntry(
    manifest: SettingsManifestData,
    values: SettingsValues,
    onOpen: () -> Unit,
) {
    @Suppress("UNUSED_EXPRESSION") values.version
    @Suppress("UNUSED_EXPRESSION") KeymapEditorCache.revision
    val context = LocalContext.current
    val dirs = (context.applicationContext as WindInputApp).dataDirs
    var loadedEdits by remember { mutableStateOf(KeymapEditorCache.peekEdits()) }
    LaunchedEffect(dirs, KeymapEditorCache.revision) {
        loadedEdits = KeymapEditorCache.ensureLoaded(dirs)
    }
    val editedKeys = (KeymapEditorCache.peekEdits() ?: loadedEdits).orEmpty().size
    val changedSettings = values.customized(manifest.itemsOf(SettingsManifest.KEYMAP_CUSTOM_PAGE)).size
    SectionTitle("自定义键位")
    Card(modifier = Modifier.fillMaxWidth()) {
        NavRow(
            SUB_KEYMAP_EDITOR,
            KeymapEdit.entrySummary(editedKeys, changedSettings),
            null,
            onClick = onOpen,
        )
    }
}

/**
 * 「自定义键位」：字母页底行排法 + 单键点按 / 上滑 / 下滑 / 长按可视化编辑。
 *
 * - 改动通过 [KeymapEditorCache] 串行落盘到 `mobile/keymap_editor.toml`，与用户手写的 `keymap.toml`
 *   分开：本页只重写前者，不动后者里的手写内容 / 注释；叠加时手写文件优先。
 * - 默认键位一个字都不改：没编辑过的键、点了「恢复默认」的手势都不留在文件里。
 */
@Composable
internal fun KeymapEditorSection(
    manifest: SettingsManifestData,
    values: SettingsValues,
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val dirs = (context.applicationContext as WindInputApp).dataDirs
    @Suppress("UNUSED_EXPRESSION") values.version
    val kb = values.keyboardValues()
    val hexLayout = kb["ui.android.hex_layout"] == true
    val bottomRow = kb["ui.android.bottom_row"] as? String ?: LayoutTweaks.BOTTOM_SPLIT
    val repo = remember(dirs) { LayoutRepository(dirs) }
    val baseRows = remember(hexLayout, bottomRow) {
        if (hexLayout) {
            repo.hexRows()
        } else {
            LayoutTweaks.apply(
                repo.rows(KeyboardLayer.LETTERS), KeyboardLayer.LETTERS,
                bottomRow = bottomRow,
                numberPage = LayoutTweaks.NUMBER_PAD9,
            )
        }
    }
    var edits by remember { mutableStateOf(KeymapEditorCache.peekEdits().orEmpty()) }
    var syncVersion by remember { mutableIntStateOf(0) }
    var handWritten by remember { mutableStateOf<Map<String, Map<Gesture, GestureOverride>>>(emptyMap()) }
    LaunchedEffect(dirs) {
        edits = KeymapEditorCache.ensureLoaded(dirs)
        syncVersion++
        handWritten = withContext(Dispatchers.IO) {
            KeymapParser.load(dirs.keymapFile).layers[EDIT_LAYER].orEmpty()
        }
    }

    fun updateEdits(next: Map<String, Map<Gesture, GestureOverride>>) {
        edits = next
        KeymapEditorCache.save(dirs.keymapEditorFile, next) { err ->
            Toast.makeText(context, "保存失败：$err", Toast.LENGTH_SHORT).show()
        }
    }

    val previewRows = remember(baseRows, edits, handWritten) {
        val merged = KeymapParseResult(1, false, mapOf(EDIT_LAYER to edits), emptyList())
            .overlaid(KeymapParseResult(1, false, mapOf(EDIT_LAYER to handWritten), emptyList()))
        KeymapMerge.apply(baseRows, KeyboardLayer.LETTERS, merged)
    }
    var selectedId by remember { mutableStateOf<String?>(null) }
    // 当前持有焦点的输入框回调（带唯一 token，避免失焦或切键后误写旧键或覆盖 FUNC 绑定）
    var quickTarget by remember { mutableStateOf<Pair<Any, (String) -> Unit>?>(null) }
    var resetAsk by remember { mutableStateOf<Pair<List<SettingItem>, Int>?>(null) }

    LaunchedEffect(selectedId) {
        quickTarget = null
    }

    ResetInTitle {
        scope.launch {
            val items = manifest.itemsOf(SettingsManifest.KEYMAP_CUSTOM_PAGE).filter { values.available(it) }
            val changed = withContext(Dispatchers.IO) { values.customized(items) }
            val keyCount = edits.size
            if (changed.isEmpty() && keyCount == 0) {
                Toast.makeText(context, "本页都是默认设置", Toast.LENGTH_SHORT).show()
            } else {
                resetAsk = changed to keyCount
            }
        }
    }

    resetAsk?.let { (changed, keyCount) ->
        ConfirmDialog(
            title = "恢复默认",
            text = KeymapEdit.resetDialogText(changed.map { it.title }, keyCount),
            confirmText = "恢复",
            onDismiss = { resetAsk = null },
            onConfirm = {
                resetAsk = null
                edits = emptyMap()
                syncVersion++
                selectedId = null
                quickTarget = null
                scope.launch {
                    val persistErr = KeymapEditorCache.saveNow(dirs.keymapEditorFile, emptyMap())
                    val cfgErr = if (changed.isNotEmpty()) {
                        withContext(Dispatchers.IO) { values.reset(changed) }
                    } else null
                    val err = persistErr ?: cfgErr
                    if (err != null) Toast.makeText(context, "恢复失败：$err", Toast.LENGTH_SHORT).show()
                }
            },
        )
    }

    for ((name, items) in visibleSections(manifest, SettingsManifest.KEYMAP_CUSTOM_PAGE, values)) {
        if (hexLayout) {
            SectionTitle(name)
            Card(modifier = Modifier.fillMaxWidth()) {
                for (item in items) androidx.compose.runtime.key(item.key) {
                    ItemRow(item, values, enabled = false)
                }
            }
            Text(
                text = "当前为六边形蜂巢键盘，底行排法仅对 26 键全键盘生效。",
                modifier = Modifier.padding(horizontal = 16.dp, vertical = 6.dp),
                fontSize = 13.sp,
                color = MiuixTheme.colorScheme.onSurfaceVariantSummary,
            )
        } else {
            SettingsCard(name, items, values)
        }
    }

    SectionTitle("点选要改的键")
    Card(modifier = Modifier.fillMaxWidth()) {
        Column(modifier = Modifier.padding(8.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            for (row in previewRows) {
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                    for (key in row) {
                        if (key.action == KeyAction.Spacer) {
                            Box(modifier = Modifier.weight(key.widthWeight))
                        } else {
                            KeyCell(
                                key = key,
                                selected = key.id == selectedId,
                                edited = key.id in edits,
                                modifier = Modifier.weight(key.widthWeight),
                                onClick = { if (KeymapEdit.editable(key)) selectedId = key.id },
                            )
                        }
                    }
                }
            }
        }
    }

    val visibleIds = remember(baseRows) { baseRows.flatten().map { it.id }.toSet() }
    val hiddenEdits = edits.keys.count { it !in visibleIds }
    if (hiddenEdits > 0) {
        Text(
            text = "另有 $hiddenEdits 个其他布局模式下的自定义键，标题栏「恢复默认」会一并清除。",
            modifier = Modifier.padding(horizontal = 16.dp, vertical = 6.dp),
            fontSize = 13.sp,
            color = MiuixTheme.colorScheme.onSurfaceVariantSummary,
        )
    }

    val baseKey = baseRows.flatten().firstOrNull { it.id == selectedId }
    val previewKey = previewRows.flatten().firstOrNull { it.id == selectedId }
    if (baseKey == null || previewKey == null) {
        Text(
            text = "点上面键盘里的一个键开始编辑。底行标点与符号 / 123 键额外支持改点按；圆点表示已自定义，退格键不可改。",
            modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp),
            fontSize = 13.sp,
            color = MiuixTheme.colorScheme.onSurfaceVariantSummary,
        )
    } else {
        androidx.compose.runtime.key(baseKey.id) {
            SectionTitle(KeymapEdit.keySectionTitle(baseKey, previewKey))
            val mine = edits[baseKey.id].orEmpty()
            val hand = handWritten[baseKey.id].orEmpty()
            val gestures = if (KeymapEdit.tapEditable(baseKey)) {
                listOf(Gesture.TAP, Gesture.SWIPE_UP, Gesture.SWIPE_DOWN)
            } else {
                listOf(Gesture.SWIPE_UP, Gesture.SWIPE_DOWN)
            }
            Card(modifier = Modifier.fillMaxWidth()) {
                Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(14.dp)) {
                    for (g in gestures) androidx.compose.runtime.key(g) {
                        GestureRow(
                            title = when (g) {
                                Gesture.TAP -> "点按"
                                Gesture.SWIPE_UP -> "上滑"
                                Gesture.SWIPE_DOWN -> "下滑"
                                Gesture.LONG_PRESS -> "长按"
                            },
                            current = mine[g]?.output,
                            syncVersion = syncVersion,
                            funcChoices = KeymapEdit.funcChoicesFor(baseKey, g, hexLayout),
                            hint = if (g == Gesture.TAP) KeymapEdit.tapHint(baseKey, mine[g]?.output, hexLayout) else null,
                            handWritten = hand[g] != null,
                            onChange = {
                                updateEdits(
                                    KeymapEdit.withGesture(edits, baseKey.id, g, it?.let { o -> GestureOverride(output = o) }),
                                )
                            },
                            registerQuick = { token, fn -> quickTarget = token to fn },
                            clearQuick = { token -> if (quickTarget?.first === token) quickTarget = null },
                        )
                    }
                    BubbleRow(
                        current = mine[Gesture.LONG_PRESS],
                        syncVersion = syncVersion,
                        handWritten = hand[Gesture.LONG_PRESS] != null,
                        hasBubble = baseKey.longPress.isNotEmpty() || (baseKey.action as? KeyAction.Text)?.char?.isLetter() == true,
                        onChange = { updateEdits(KeymapEdit.withGesture(edits, baseKey.id, Gesture.LONG_PRESS, it)) },
                        registerQuick = { token, fn -> quickTarget = token to fn },
                        clearQuick = { token -> if (quickTarget?.first === token) quickTarget = null },
                    )
                }
            }
            quickTarget?.second?.let { insert ->
                SectionTitle("常用符号（点一下加到当前输入框）")
                Card(modifier = Modifier.fillMaxWidth()) {
                    Row(
                        modifier = Modifier.horizontalScroll(rememberScrollState()).padding(8.dp),
                        horizontalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        for (c in KeymapEdit.QUICK_SYMBOLS) {
                            Chip(text = c.toString(), selected = null) { insert(c.toString()) }
                        }
                    }
                }
            }
        }
    }

    KeymapStatusNote()
}

@Composable
private fun KeyCell(key: KeyDef, selected: Boolean, edited: Boolean, modifier: Modifier, onClick: () -> Unit) {
    val colors = MiuixTheme.colorScheme
    val editable = KeymapEdit.editable(key)
    val a11yName = KeymapEdit.keyA11yName(key, editable)
    Box(
        modifier = modifier
            .height(44.dp)
            .clip(RoundedCornerShape(8.dp))
            .background(
                when {
                    selected -> colors.primary.copy(alpha = 0.20f)
                    editable -> colors.onSurface.copy(alpha = 0.08f)
                    else -> colors.onSurface.copy(alpha = 0.03f)
                },
            )
            .semantics {
                contentDescription = a11yName
                this.selected = selected
                if (edited) stateDescription = "已自定义"
            }
            .clickable(enabled = editable, role = Role.Button, onClick = onClick)
            .padding(horizontal = 2.dp),
        contentAlignment = Alignment.Center,
    ) {
        Text(
            text = key.label.ifBlank { key.id },
            fontSize = 13.sp,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            color = when {
                selected -> colors.primary
                editable -> colors.onSurface
                else -> colors.onSurfaceVariantSummary
            },
        )
        if (edited) {
            Box(
                modifier = Modifier.align(Alignment.TopEnd).padding(4.dp).size(6.dp)
                    .clip(CircleShape).background(colors.primary),
            )
        }
    }
}

/**
 * 选项胶囊：[selected] 为 null 时是无状态操作按钮（如快捷符号插入），不为 null 时为单选态。
 * 保证 ≥ 44×44dp 触控区，窄符号也不易误触。
 */
@Composable
private fun Chip(text: String, selected: Boolean?, onClick: () -> Unit) {
    val colors = MiuixTheme.colorScheme
    val isSelected = selected == true
    val role = if (selected != null) Role.RadioButton else Role.Button
    Box(
        modifier = Modifier
            .sizeIn(minWidth = 44.dp, minHeight = 44.dp)
            .clip(RoundedCornerShape(8.dp))
            .background(if (isSelected) colors.primary.copy(alpha = 0.20f) else colors.onSurface.copy(alpha = 0.08f))
            .semantics { if (selected != null) this.selected = selected }
            .clickable(role = role, onClick = onClick)
            .padding(horizontal = 12.dp, vertical = 8.dp),
        contentAlignment = Alignment.Center,
    ) {
        Text(
            text = text,
            fontSize = 14.sp,
            maxLines = 1,
            color = if (isSelected) colors.primary else colors.onSurface,
        )
    }
}

/** 点按 / 上滑 / 下滑的一行：类型 + 输入 + 恢复默认 */
@Composable
private fun GestureRow(
    title: String,
    current: KeyOutput?,
    syncVersion: Int,
    funcChoices: List<String>,
    hint: String?,
    handWritten: Boolean,
    onChange: (KeyOutput?) -> Unit,
    registerQuick: (Any, (String) -> Unit) -> Unit,
    clearQuick: (Any) -> Unit,
) {
    var kind by remember(syncVersion) { mutableStateOf(KeymapEdit.kindOf(current)) }
    var input by remember(syncVersion) { mutableStateOf(KeymapEdit.inputOf(current)) }
    fun commit(k: EditKind, text: String) {
        kind = k
        input = text
        onChange(KeymapEdit.output(k, text))
    }
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Row(
            modifier = Modifier.fillMaxWidth().heightIn(min = 40.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(text = title, fontSize = 15.sp, modifier = Modifier.weight(1f))
            if (kind != EditKind.NONE) {
                TextButton(text = "恢复默认", onClick = { commit(EditKind.NONE, "") })
            }
        }
        Row(modifier = Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(4.dp)) {
            for (k in EditKind.entries) {
                Chip(k.label, selected = kind == k) {
                    // 换类型时清掉不合法的旧输入（功能名只能从下面选）
                    commit(k, if (k == kind) input else if (k == EditKind.FUNC) "" else input.takeIf { kind != EditKind.FUNC }.orEmpty())
                }
            }
        }
        when (kind) {
            EditKind.NONE -> Unit
            EditKind.FUNC -> Row(
                modifier = Modifier.horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                for (f in funcChoices) Chip(KeymapMerge.funcLabel(f), selected = input == f) { commit(EditKind.FUNC, f) }
            }
            else -> {
                val fieldToken = remember { Any() }
                DisposableEffect(fieldToken) {
                    onDispose { clearQuick(fieldToken) }
                }
                if (kind == EditKind.TEMPLATE) {
                    Row(modifier = Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                        for (t in KeymapEdit.TEMPLATE_CHOICES) Chip(t, selected = input == t) { commit(EditKind.TEMPLATE, t) }
                    }
                }
                TextField(
                    value = input,
                    onValueChange = { commit(kind, it) },
                    label = when (kind) {
                        EditKind.TEMPLATE -> "模板（{date} {time} {weekday} …）"
                        EditKind.PHRASE -> "命令短语的编码"
                        else -> "上屏的字符或文本"
                    },
                    modifier = Modifier.fillMaxWidth().onFocusChanged {
                        if (it.isFocused) registerQuick(fieldToken) { s -> commit(kind, input + s) }
                        else clearQuick(fieldToken)
                    },
                    singleLine = true,
                )
            }
        }
        if (hint != null) {
            Text(
                text = hint,
                fontSize = 12.sp,
                color = MiuixTheme.colorScheme.onSurfaceVariantSummary,
            )
        }
        if (handWritten) HandWrittenNote()
    }
}

/** 长按气泡：一个输入框，每个字符一项 */
@Composable
private fun BubbleRow(
    current: GestureOverride?,
    syncVersion: Int,
    handWritten: Boolean,
    hasBubble: Boolean,
    onChange: (GestureOverride?) -> Unit,
    registerQuick: (Any, (String) -> Unit) -> Unit,
    clearQuick: (Any) -> Unit,
) {
    var input by remember(syncVersion) { mutableStateOf(KeymapEdit.bubbleToString(current?.bubble.orEmpty())) }
    var active by remember(syncVersion) { mutableStateOf(current != null) }
    fun commit(text: String, on: Boolean) {
        input = text
        active = on
        // 打开却一个字没写 = 不覆盖（不把「清空气泡」当成默认动作）
        onChange(if (on && text.isNotEmpty()) GestureOverride(bubble = KeymapEdit.bubbleFromString(text)) else null)
    }
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Row(
            modifier = Modifier.fillMaxWidth().heightIn(min = 40.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(text = "长按气泡", fontSize = 15.sp, modifier = Modifier.weight(1f))
            if (active) TextButton(text = "恢复默认", onClick = { commit("", false) })
        }
        if (!active) {
            Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                Chip(if (hasBubble) "自定义气泡内容" else "加一个气泡", selected = null) { active = true }
            }
        } else {
            val fieldToken = remember { Any() }
            DisposableEffect(fieldToken) {
                onDispose { clearQuick(fieldToken) }
            }
            TextField(
                value = input,
                onValueChange = { commit(it, true) },
                label = "气泡里的字符（每个字符一项，顺序即位置）",
                modifier = Modifier.fillMaxWidth().onFocusChanged {
                    if (it.isFocused) registerQuick(fieldToken) { s -> commit(input + s, true) }
                    else clearQuick(fieldToken)
                },
                singleLine = true,
            )
        }
        if (handWritten) HandWrittenNote()
    }
}

@Composable
private fun HandWrittenNote() {
    Text(
        text = "keymap.toml 里手写了这一项，优先于本页的设置",
        fontSize = 12.sp,
        color = MiuixTheme.colorScheme.onSurfaceVariantSummary,
    )
}
