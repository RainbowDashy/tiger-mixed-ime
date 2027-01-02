package com.windinput.ime.swipe

import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import org.futo.ml.inference.SwipeDecoder
import java.io.File
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

/**
 * Single-threaded lifecycle & inference host for FUTO Swipe (full bundle:
 * `honorable_sturgeon` encoder + `magic_macaw` QWERTY decoder + `chosen_planarian` Context LM).
 *
 * - Thread-safety: [SwipeDecoder] is not thread-safe, so all native calls run exclusively on a
 *   single background worker pinned to big CPU cores (`SwipeDecoder.pinCores("big")`).
 * - Dual-beam UX: throttled live preview while dragging (`beamWidth = 32, topK = 1`, latest-wins)
 *   and high-accuracy final decode on lift (`beamWidth = 300, topK = 4`, FIFO so rapid back-to-back
 *   swipes never drop the earlier word unless explicitly cancelled via [cancelPending]).
 * - Layout switching: switches atomically between QWERTY (`magic_macaw` enabled) and Hex 5·5
 *   (`decoderPath = ""`, encoder-only + Context LM) via [SwipeDecoder.setMode].
 * - Homograph/contraction supplement: passes a compact secondary [NativeSwipeTrie] alongside
 *   `vocab_en.txt` so `chosen_planarian` Context LM can disambiguate common pairs (`its`/`it's`,
 *   `were`/`we're`, `well`/`we'll`, `ill`/`I'll`, `id`/`I'd`, etc.) and expose the alternate in `#2..#4`.
 */
class EnglishGlideEngine(
    private val swipeDir: File,
    private val isAssetsReady: () -> Boolean = { true },
) {

    companion object {
        private const val TAG = "EnglishGlideEngine"

        private const val ENCODER_REL = "honorable_sturgeon/model_fp32.pte"
        private const val DECODER_REL = "magic_macaw/model_fp32.pte"
        private const val LM_MODEL_REL = "chosen_planarian/context_lm.pte"
        private const val LM_VOCAB_REL = "chosen_planarian/vocab.txt"
        private const val SCORING_REL = "scoring.json"
        private const val VOCAB_REL = "vocab_en.txt"

        private const val PREVIEW_BEAM_WIDTH = 32
        private const val FINAL_BEAM_WIDTH = 300
        private const val FINAL_TOP_K = 4
        private const val WORKER_CONTEXT_TTL_MS = 2_000L
        private const val DEV_PACK_EN_REL = "packs/developer/en.tsv"
        private const val MAX_DEV_KEY_LEN = 32

        /**
         * Secondary ITrie supplementing `vocab_en.txt` (which stores only 1 surface per alpha key)
         * with high-frequency English contraction/homograph counterparts present in `chosen_planarian`.
         */
        private val CONTRACTION_ALTERNATES_TSV = """
            its	160	its
            were	165	we're
            well	160	we'll
            ill	145	ill
            id	132	id
            shell	120	she'll
            hell	118	he'll
            wed	112	we'd
            shed	110	she'd
            lets	135	lets
            im	155	I'm
            ive	150	I've
            cant	150	can't
            wont	148	won't
            dont	155	don't
            doesnt	140	doesn't
            didnt	142	didn't
            isnt	138	isn't
            arent	135	aren't
            wasnt	138	wasn't
            werent	130	weren't
            havent	136	haven't
            hasnt	134	hasn't
            hadnt	132	hadn't
            couldnt	138	couldn't
            shouldnt	136	shouldn't
            wouldnt	138	wouldn't
            hes	142	he's
            shes	140	she's
            thats	148	that's
            theres	142	there's
            whats	144	what's
            whos	134	who's
            wheres	132	where's
            whens	125	when's
            whys	122	why's
            hows	132	how's
            weve	134	we've
            youre	148	you're
            youve	136	you've
            youll	136	you'll
            youd	130	you'd
            theyre	144	they're
            theyve	134	they've
            theyll	132	they'll
            theyd	128	they'd
            oclock	115	o'clock
            yall	118	y'all
        """.trimIndent()
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private val worker = Executors.newSingleThreadExecutor { r ->
        Thread(r, "tiger-futo-swipe").apply { isDaemon = true }
    }

    private val closed = AtomicBoolean(false)

    // Latest-wins counter for live drag previews (bumped by preview, commit, cancelPreviewOnly, cancelPending).
    private val previewSeq = AtomicLong(0L)

    // Preview-only cancellation epoch (bumped by cancelPreviewOnly(), requestCommit(), cancelPending(), close()).
    private val previewCancelSeq = AtomicLong(0L)

    // Commit cancellation epoch (bumped ONLY by cancelPending() / close(), never by preview cancel).
    private val commitCancelSeq = AtomicLong(0L)

    // Monotonic commit IDs and worker-queue depth to prevent previews from blocking commits.
    private val commitSeq = AtomicLong(0L)
    private val workerPendingCommits = AtomicInteger(0)
    private val commitLock = Any()
    private val inFlightCommitIds = ArrayDeque<Long>()
    private val cancelledCommitIds = HashSet<Long>()

    @Volatile
    private var pendingLayout: GlideGeometry.LayoutSpec? = null

    @Volatile
    private var developerPackEnabled: Boolean = false

    @Volatile
    private var lastWorkerCommitWord: String? = null

    @Volatile
    private var lastWorkerCommitAtMs = 0L

    // Worker-thread-only state
    private var decoder: SwipeDecoder? = null
    private var mainTrie: NativeSwipeTrie? = null
    private var altTrie: NativeSwipeTrie? = null
    private var appliedLayout: GlideGeometry.LayoutSpec? = null
    private var appliedQwertyDecoder = false
    private var appliedDeveloperPackEnabled = false
    private var initFailedPermanently = false
    private var lastWorkerCommitCancelSeq = -1L
    private var lastWorkerCommitId = -1L

    /** Quick disk check: true if the required FUTO Swipe model + vocab files are staged. */
    fun hasAssets(): Boolean =
        isAssetsReady() && File(swipeDir, ENCODER_REL).isFile && File(swipeDir, VOCAB_REL).isFile

    /** Kick off lazy background initialization (safe to call repeatedly). */
    fun prewarm(layout: GlideGeometry.LayoutSpec?) {
        if (layout != null) pendingLayout = layout
        submitToWorker {
            ensureInitializedOnWorker()
            pendingLayout?.let(::applyLayoutOnWorker)
        }
    }

    /** Notify that keyboard geometry changed (QWERTY <-> Hex, portrait <-> landscape, one-hand mode). */
    fun updateLayout(layout: GlideGeometry.LayoutSpec) {
        pendingLayout = layout
        submitToWorker {
            if (decoder != null) {
                applyLayoutOnWorker(layout)
            }
        }
    }

    /** Toggle opt-in merging of `packs/developer/en.tsv` into the secondary swipe trie. */
    fun setDeveloperPackEnabled(enabled: Boolean) {
        developerPackEnabled = enabled
        submitToWorker {
            rebuildAltTrieIfNeededOnWorker()
        }
    }

    /** Clear worker carryover context after a non-glide commit (tap, punct, Chinese). */
    fun clearWorkerContext() {
        lastWorkerCommitWord = null
        lastWorkerCommitAtMs = 0L
        submitToWorker {
            lastWorkerCommitWord = null
            lastWorkerCommitAtMs = 0L
            lastWorkerCommitId = -1L
        }
    }

    /** Cancel only in-flight drag previews without affecting queued/running [requestCommit] calls. */
    fun cancelPreviewOnly() {
        previewSeq.incrementAndGet()
        previewCancelSeq.incrementAndGet()
    }

    /**
     * Cancel the most recently submitted un-delivered [requestCommit], returning true if one was
     * cancelled so the caller knows not to delete an earlier committed character on Backspace.
     */
    fun cancelLatestInFlightCommit(): Boolean {
        val cancelledId = synchronized(commitLock) {
            val id = inFlightCommitIds.removeLastOrNull() ?: return@synchronized -1L
            cancelledCommitIds.add(id)
            id
        }
        if (cancelledId >= 0L) {
            submitToWorker {
                if (lastWorkerCommitId == cancelledId) {
                    lastWorkerCommitWord = null
                    lastWorkerCommitAtMs = 0L
                    lastWorkerCommitId = -1L
                }
            }
            return true
        }
        return false
    }

    /** Cancel all in-flight preview and commit results (focus loss, explicit cancel, close). */
    fun cancelPending() {
        previewSeq.incrementAndGet()
        previewCancelSeq.incrementAndGet()
        commitCancelSeq.incrementAndGet()
        synchronized(commitLock) {
            inFlightCommitIds.clear()
            cancelledCommitIds.clear()
        }
    }

    /** Keep worker carryover context aligned when the user picks an alternative candidate. */
    fun notifyWordReplaced(oldWord: String, newWord: String) {
        val replacement = newWord.trim()
        if (replacement.isEmpty()) return
        submitToWorker {
            val cur = lastWorkerCommitWord
            if (cur == null || cur.equals(oldWord, ignoreCase = true)) {
                lastWorkerCommitWord = replacement
                lastWorkerCommitCancelSeq = commitCancelSeq.get()
                lastWorkerCommitAtMs = SystemClock.uptimeMillis()
            }
        }
    }

    /** Clear worker carryover context when the user undoes the just-glided word. */
    fun notifyWordUndone(undoneWord: String) {
        submitToWorker {
            val cur = lastWorkerCommitWord
            if (cur != null && (undoneWord.isBlank() || cur.equals(undoneWord, ignoreCase = true))) {
                lastWorkerCommitWord = null
                lastWorkerCommitAtMs = 0L
                lastWorkerCommitId = -1L
            }
        }
    }

    /**
     * Request a fast live preview (`beam = 32, topK = 1`) while dragging.
     * Drops superseded preview requests automatically and skips while a commit is in flight so
     * previews never head-of-line block [requestCommit].
     */
    fun requestPreview(
        layout: GlideGeometry.LayoutSpec,
        rawX: FloatArray,
        rawY: FloatArray,
        rawT: LongArray,
        pointCount: Int,
        contextWords: List<String>,
        allowWorkerCarryover: Boolean = true,
        onResult: (String?) -> Unit,
    ) {
        if (closed.get() || pointCount < 2 || workerPendingCommits.get() > 0) return
        pendingLayout = layout
        val pSeq = previewSeq.incrementAndGet()
        val pCancelSeq = previewCancelSeq.get()
        val cSeq = commitCancelSeq.get()
        // Copy snapshot arrays because KeyboardView reuses its touch buffers.
        val xCopy = rawX.copyOf(pointCount)
        val yCopy = rawY.copyOf(pointCount)
        val tCopy = rawT.copyOf(pointCount)

        submitToWorker {
            if (pSeq != previewSeq.get() ||
                pCancelSeq != previewCancelSeq.get() ||
                cSeq != commitCancelSeq.get()
            ) {
                return@submitToWorker
            }
            val dec = ensureInitializedOnWorker() ?: return@submitToWorker
            applyLayoutOnWorker(layout)
            val (nx, ny, nt) = GlideGeometry.normalizePoints(layout, xCopy, yCopy, tCopy, pointCount)
            if (nx.size < 2) return@submitToWorker
            dec.setContext(mergeWorkerContext(contextWords, cSeq, allowWorkerCarryover))
            val word = runCatching {
                dec.recognize(nx, ny, nt, topK = 1, beamWidth = PREVIEW_BEAM_WIDTH).firstOrNull()?.word
            }.getOrNull()
            if (pSeq != previewSeq.get() ||
                pCancelSeq != previewCancelSeq.get() ||
                cSeq != commitCancelSeq.get()
            ) {
                return@submitToWorker
            }
            mainHandler.post {
                if (!closed.get() &&
                    pSeq == previewSeq.get() &&
                    pCancelSeq == previewCancelSeq.get() &&
                    cSeq == commitCancelSeq.get()
                ) {
                    onResult(word)
                }
            }
        }
    }

    /**
     * Request final high-accuracy recognition (`beam = 300, topK = 4`) on finger lift.
     * Queued FIFO on the single worker thread so rapid back-to-back glides never drop earlier words.
     * Immediately bumps [previewCancelSeq] so any queued stale preview short-circuits before running.
     */
    fun requestCommit(
        layout: GlideGeometry.LayoutSpec,
        rawX: FloatArray,
        rawY: FloatArray,
        rawT: LongArray,
        pointCount: Int,
        contextWords: List<String>,
        allowWorkerCarryover: Boolean = true,
        onResult: (List<String>) -> Unit,
    ) {
        if (closed.get() || pointCount < 2) {
            val earlyCSeq = commitCancelSeq.get()
            mainHandler.post {
                if (!closed.get() && earlyCSeq == commitCancelSeq.get()) onResult(emptyList())
            }
            return
        }
        pendingLayout = layout
        previewSeq.incrementAndGet()
        previewCancelSeq.incrementAndGet()
        val cSeq = commitCancelSeq.get()
        val myCommitId = commitSeq.incrementAndGet()
        val xCopy = rawX.copyOf(pointCount)
        val yCopy = rawY.copyOf(pointCount)
        val tCopy = rawT.copyOf(pointCount)

        synchronized(commitLock) {
            inFlightCommitIds.addLast(myCommitId)
        }
        workerPendingCommits.incrementAndGet()

        val submitted = submitToWorker {
            var deliveredToMain = false
            try {
                if (isCommitCancelled(myCommitId, cSeq)) return@submitToWorker
                val dec = ensureInitializedOnWorker()
                if (dec == null) {
                    deliveredToMain = true
                    mainHandler.post {
                        if (claimCommitForDelivery(myCommitId, cSeq)) onResult(emptyList())
                    }
                    return@submitToWorker
                }
                applyLayoutOnWorker(layout)
                val (nx, ny, nt) = GlideGeometry.normalizePoints(layout, xCopy, yCopy, tCopy, pointCount)
                if (nx.size < 2) {
                    deliveredToMain = true
                    mainHandler.post {
                        if (claimCommitForDelivery(myCommitId, cSeq)) onResult(emptyList())
                    }
                    return@submitToWorker
                }
                dec.setContext(mergeWorkerContext(contextWords, cSeq, allowWorkerCarryover))
                val words = runCatching {
                    dec.recognize(nx, ny, nt, topK = FINAL_TOP_K, beamWidth = FINAL_BEAM_WIDTH)
                        .map { it.word }
                }.onFailure { err ->
                    Log.w(TAG, "SwipeDecoder.recognize failed", err)
                }.getOrDefault(emptyList())

                if (isCommitCancelled(myCommitId, cSeq)) return@submitToWorker
                words.firstOrNull()?.let { top ->
                    lastWorkerCommitId = myCommitId
                    lastWorkerCommitWord = top
                    lastWorkerCommitCancelSeq = cSeq
                    lastWorkerCommitAtMs = SystemClock.uptimeMillis()
                }
                deliveredToMain = true
                mainHandler.post {
                    if (claimCommitForDelivery(myCommitId, cSeq)) {
                        onResult(words)
                    }
                }
            } catch (t: Throwable) {
                Log.w(TAG, "requestCommit worker failed", t)
                if (!deliveredToMain && !isCommitCancelled(myCommitId, cSeq)) {
                    deliveredToMain = true
                    mainHandler.post {
                        if (claimCommitForDelivery(myCommitId, cSeq)) {
                            onResult(emptyList())
                        }
                    }
                }
            } finally {
                workerPendingCommits.decrementAndGet()
                if (!deliveredToMain) {
                    discardCommitTracking(myCommitId)
                }
            }
        }
        if (!submitted) {
            workerPendingCommits.decrementAndGet()
            mainHandler.post {
                if (claimCommitForDelivery(myCommitId, cSeq)) onResult(emptyList())
            }
        }
    }

    fun close() {
        if (!closed.compareAndSet(false, true)) return
        cancelPending()
        try {
            worker.execute {
                runCatching { decoder?.close() }
                decoder = null
                runCatching { altTrie?.close() }
                altTrie = null
                runCatching { mainTrie?.close() }
                mainTrie = null
                appliedLayout = null
                appliedQwertyDecoder = false
                appliedDeveloperPackEnabled = false
                lastWorkerCommitWord = null
                lastWorkerCommitAtMs = 0L
                lastWorkerCommitId = -1L
            }
        } catch (_: RejectedExecutionException) {
            // Worker already shutting down.
        }
        worker.shutdown()
    }

    // ── Worker-thread internals ─────────────────────────────────────────────

    private fun submitToWorker(task: () -> Unit): Boolean {
        if (closed.get()) return false
        return try {
            worker.execute {
                if (!closed.get()) task()
            }
            true
        } catch (_: RejectedExecutionException) {
            false
        }
    }

    private fun isCommitCancelled(commitId: Long, cSeq: Long): Boolean {
        if (closed.get() || cSeq != commitCancelSeq.get()) return true
        return synchronized(commitLock) {
            cancelledCommitIds.contains(commitId)
        }
    }

    private fun claimCommitForDelivery(commitId: Long, cSeq: Long): Boolean {
        val ok = synchronized(commitLock) {
            val wasCancelled = cancelledCommitIds.remove(commitId)
            val wasActive = inFlightCommitIds.remove(commitId)
            !closed.get() && cSeq == commitCancelSeq.get() && !wasCancelled && wasActive
        }
        return ok
    }

    private fun discardCommitTracking(commitId: Long) {
        synchronized(commitLock) {
            inFlightCommitIds.remove(commitId)
            cancelledCommitIds.remove(commitId)
        }
    }

    /**
     * When a user glides two words back-to-back faster than the main-thread commit callback lands
     * in the editor, append the just-decoded worker word so Context LM sees it immediately.
     */
    private fun mergeWorkerContext(
        callerContext: List<String>,
        cSeq: Long,
        allowWorkerCarryover: Boolean,
    ): List<String> {
        if (!allowWorkerCarryover) return callerContext
        val recent = lastWorkerCommitWord ?: return callerContext
        if (lastWorkerCommitCancelSeq != cSeq) return callerContext
        if (SystemClock.uptimeMillis() - lastWorkerCommitAtMs > WORKER_CONTEXT_TTL_MS) return callerContext
        if (callerContext.lastOrNull()?.equals(recent, ignoreCase = true) == true) return callerContext
        return (callerContext + recent).takeLast(10)
    }

    private fun buildSecondaryTrieTsv(includeDeveloperPack: Boolean): String {
        val lines = ArrayList<String>(256)
        val seenKeys = HashSet<String>(512)
        for (line in CONTRACTION_ALTERNATES_TSV.lineSequence()) {
            val key = line.substringBefore('\t').trim().lowercase(Locale.ROOT)
            if (key.isNotEmpty() && seenKeys.add(key)) {
                lines.add(line)
            }
        }
        if (!includeDeveloperPack) {
            return lines.joinToString("\n")
        }
        val devPackFile = swipeDir.parentFile?.let { File(it, DEV_PACK_EN_REL) }
        if (devPackFile == null || !devPackFile.isFile) {
            return lines.joinToString("\n")
        }
        val candidates = ArrayList<Triple<String, Int, String>>(1088)
        val devKeys = HashSet<String>(1536)
        runCatching {
            devPackFile.useLines(Charsets.UTF_8) { seq ->
                for (raw in seq) {
                    val line = raw.trim()
                    if (line.isEmpty() || line.startsWith('#')) continue
                    val parts = line.split('\t')
                    if (parts.size < 3) continue
                    val key = parts[0].trim().lowercase(Locale.ROOT)
                    val surface = parts[1].trim()
                    val logProb = parts[2].trim().toDoubleOrNull() ?: continue
                    if (key.length <= 2 || key.length > MAX_DEV_KEY_LEN || surface.isEmpty()) continue
                    if (!key.all { it in 'a'..'z' }) continue
                    if (!seenKeys.add(key)) continue
                    val freq = (128.0 + (logProb + 5.0) * 16.0).toInt().coerceIn(75, 128)
                    candidates.add(Triple(key, freq, surface))
                    devKeys.add(key)
                }
            }
        }.onFailure { err ->
            Log.d(TAG, "Skipped optional dev pack trie merge: ${err.message}")
        }
        if (candidates.isEmpty()) {
            return lines.joinToString("\n")
        }
        val mainHits = HashSet<String>(minOf(devKeys.size, 1024))
        val vocabFile = File(swipeDir, VOCAB_REL)
        if (vocabFile.isFile) {
            runCatching {
                vocabFile.useLines(Charsets.UTF_8) { seq ->
                    for (raw in seq) {
                        val line = raw.trim()
                        if (line.isEmpty() || line.startsWith('#')) continue
                        val alpha = if (line.startsWith("word=")) {
                            line.removePrefix("word=").substringBefore(',')
                        } else {
                            line.substringBefore('\t')
                        }.trim().lowercase(Locale.ROOT)
                        if (alpha in devKeys) {
                            mainHits.add(alpha)
                            if (mainHits.size == devKeys.size) break
                        }
                    }
                }
            }.onFailure { err ->
                Log.w(TAG, "Failed to scan main vocab keys from ${vocabFile.path}: ${err.message}")
            }
        }
        for ((key, freq, surface) in candidates) {
            if (key !in mainHits) {
                lines.add("$key\t$freq\t$surface")
            }
        }
        return lines.joinToString("\n")
    }

    private fun rebuildAltTrieIfNeededOnWorker(
        overrideLayout: GlideGeometry.LayoutSpec? = null,
    ): Boolean {
        val dec = decoder ?: return false
        val primary = mainTrie ?: return false
        val wantDev = developerPackEnabled
        if (wantDev == appliedDeveloperPackEnabled) return false
        val layout = overrideLayout ?: appliedLayout ?: pendingLayout ?: return false
        val newAltTrie = NativeSwipeTrie.loadFromBuffer(
            buildSecondaryTrieTsv(includeDeveloperPack = wantDev),
            GlideGeometry.EN_LETTERS,
        )
        if (newAltTrie == null) {
            Log.w(TAG, "Failed to rebuild alt swipe trie (developerPackEnabled=$wantDev)")
            return false
        }
        val decoderFile = File(swipeDir, DECODER_REL)
        val wantDecoder = layout.useQwertyDecoder && decoderFile.isFile
        val decoderPath = if (wantDecoder) decoderFile.absolutePath else ""
        val tries = longArrayOf(primary.itriePointer, newAltTrie.itriePointer)
        val ok = runCatching {
            dec.setMode(
                letters = layout.letters,
                cx = layout.cx,
                cy = layout.cy,
                tries = tries,
                decoderPath = decoderPath,
            )
        }.onFailure { err ->
            Log.w(TAG, "SwipeDecoder.setMode failed during alt trie rebuild", err)
        }.getOrDefault(false)
        if (ok) {
            val oldAlt = altTrie
            altTrie = newAltTrie
            appliedDeveloperPackEnabled = wantDev
            appliedLayout = layout
            appliedQwertyDecoder = dec.hasDecoder()
            oldAlt?.close()
            Log.i(
                TAG,
                "Rebuilt alt swipe trie (developerPack=$wantDev, words=${newAltTrie.wordCount})",
            )
            return true
        } else {
            newAltTrie.close()
            return false
        }
    }

    private fun ensureInitializedOnWorker(): SwipeDecoder? {
        decoder?.let { return it }
        if (!isAssetsReady()) {
            // AssetsInstaller is still extracting/upgrading assets/engine; retry after DeferredSession.onReady.
            Log.d(TAG, "Waiting for AssetsInstaller before initializing FUTO Swipe")
            return null
        }
        val encoderFile = File(swipeDir, ENCODER_REL)
        val vocabFile = File(swipeDir, VOCAB_REL)
        if (!encoderFile.isFile || !vocabFile.isFile) {
            Log.d(TAG, "FUTO Swipe assets not present in ${swipeDir.path}")
            return null
        }
        if (initFailedPermanently) return null

        val loadedMainTrie = NativeSwipeTrie.loadFromFile(vocabFile.absolutePath, GlideGeometry.EN_LETTERS)
        if (loadedMainTrie == null) {
            Log.w(TAG, "Failed to load English swipe trie from ${vocabFile.path}")
            initFailedPermanently = true
            return null
        }
        val wantDev = developerPackEnabled
        val loadedAltTrie = NativeSwipeTrie.loadFromBuffer(
            buildSecondaryTrieTsv(includeDeveloperPack = wantDev),
            GlideGeometry.EN_LETTERS,
        )

        val scoringPath = File(swipeDir, SCORING_REL).takeIf(File::isFile)?.absolutePath
        val lmModelPath = File(swipeDir, LM_MODEL_REL).takeIf(File::isFile)?.absolutePath
        val lmVocabPath = File(swipeDir, LM_VOCAB_REL).takeIf(File::isFile)?.absolutePath

        return try {
            val dec = SwipeDecoder(
                encoderPath = encoderFile.absolutePath,
                decoderPath = null, // Applied per-layout via setMode() (QWERTY vs Hex)
                threads = 1,
                beamWidth = FINAL_BEAM_WIDTH,
                topK = FINAL_TOP_K,
                useExpansion = false,
                lmModelPath = if (lmModelPath != null && lmVocabPath != null) lmModelPath else null,
                lmVocabPath = if (lmModelPath != null && lmVocabPath != null) lmVocabPath else null,
                scoringPath = scoringPath,
            )
            runCatching { SwipeDecoder.pinCores("big") }
            mainTrie = loadedMainTrie
            altTrie = loadedAltTrie
            appliedDeveloperPackEnabled = wantDev
            decoder = dec
            Log.i(
                TAG,
                "FUTO Swipe ready (words=${loadedMainTrie.wordCount}+${loadedAltTrie?.wordCount ?: 0}, " +
                    "devPack=$wantDev, hasLm=${dec.hasLm()}, dir=${swipeDir.path})",
            )
            dec
        } catch (t: Throwable) {
            Log.e(TAG, "Failed to initialize FUTO SwipeDecoder: ${t.message}", t)
            loadedAltTrie?.close()
            loadedMainTrie.close()
            if (isAssetsReady()) initFailedPermanently = true
            null
        }
    }

    private fun applyLayoutOnWorker(layout: GlideGeometry.LayoutSpec) {
        val dec = decoder ?: return
        val primary = mainTrie ?: return
        val decoderFile = File(swipeDir, DECODER_REL)
        val wantDecoder = layout.useQwertyDecoder && decoderFile.isFile
        if (appliedDeveloperPackEnabled != developerPackEnabled) {
            if (rebuildAltTrieIfNeededOnWorker(layout)) return
        }
        if (layout.geometryEquals(appliedLayout) && appliedQwertyDecoder == wantDecoder) return

        val decoderPath = if (wantDecoder) {
            decoderFile.absolutePath
        } else {
            "" // Explicit empty string unloads magic_macaw on Hex / non-QWERTY layouts
        }
        val tries = altTrie?.let { longArrayOf(primary.itriePointer, it.itriePointer) }
            ?: longArrayOf(primary.itriePointer)

        val ok = runCatching {
            dec.setMode(
                letters = layout.letters,
                cx = layout.cx,
                cy = layout.cy,
                tries = tries,
                decoderPath = decoderPath,
            )
        }.onFailure { err ->
            Log.w(TAG, "SwipeDecoder.setMode failed", err)
        }.getOrDefault(false)

        if (ok) {
            appliedLayout = layout
            appliedQwertyDecoder = dec.hasDecoder()
            Log.d(
                TAG,
                "Applied glide layout (qwertyDecoder=$appliedQwertyDecoder, hasLm=${dec.hasLm()})",
            )
        }
    }
}
