package com.windinput.ime.swipe

import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import org.futo.ml.inference.SwipeDecoder
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.atomic.AtomicBoolean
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
        """.trimIndent()
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private val worker = Executors.newSingleThreadExecutor { r ->
        Thread(r, "tiger-futo-swipe").apply { isDaemon = true }
    }

    private val closed = AtomicBoolean(false)

    // Latest-wins counter for live drag previews (bumped by preview, commit, and cancel).
    private val previewSeq = AtomicLong(0L)

    // Explicit cancellation epoch (bumped ONLY by cancelPending() / close(), NEVER by back-to-back commits).
    private val cancelSeq = AtomicLong(0L)

    @Volatile
    private var pendingLayout: GlideGeometry.LayoutSpec? = null

    // Worker-thread-only state
    private var decoder: SwipeDecoder? = null
    private var mainTrie: NativeSwipeTrie? = null
    private var altTrie: NativeSwipeTrie? = null
    private var appliedLayout: GlideGeometry.LayoutSpec? = null
    private var appliedQwertyDecoder = false
    private var initFailedPermanently = false
    private var lastWorkerCommitWord: String? = null
    private var lastWorkerCommitCancelSeq = -1L
    private var lastWorkerCommitAtMs = 0L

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

    /** Cancel any in-flight preview/commit results (e.g. on focus loss, cancel, tap, or mode switch). */
    fun cancelPending() {
        previewSeq.incrementAndGet()
        cancelSeq.incrementAndGet()
    }

    /**
     * Request a fast live preview (`beam = 32, topK = 1`) while dragging.
     * Drops superseded preview requests automatically.
     */
    fun requestPreview(
        layout: GlideGeometry.LayoutSpec,
        rawX: FloatArray,
        rawY: FloatArray,
        rawT: LongArray,
        pointCount: Int,
        contextWords: List<String>,
        onResult: (String?) -> Unit,
    ) {
        if (closed.get() || pointCount < 2) return
        pendingLayout = layout
        val pSeq = previewSeq.incrementAndGet()
        val cSeq = cancelSeq.get()
        // Copy snapshot arrays because KeyboardView reuses its touch buffers.
        val xCopy = rawX.copyOf(pointCount)
        val yCopy = rawY.copyOf(pointCount)
        val tCopy = rawT.copyOf(pointCount)

        submitToWorker {
            if (pSeq != previewSeq.get() || cSeq != cancelSeq.get()) return@submitToWorker
            val dec = ensureInitializedOnWorker() ?: return@submitToWorker
            applyLayoutOnWorker(layout)
            val (nx, ny, nt) = GlideGeometry.normalizePoints(layout, xCopy, yCopy, tCopy, pointCount)
            if (nx.size < 2) return@submitToWorker
            dec.setContext(mergeWorkerContext(contextWords, cSeq))
            val word = runCatching {
                dec.recognize(nx, ny, nt, topK = 1, beamWidth = PREVIEW_BEAM_WIDTH).firstOrNull()?.word
            }.getOrNull()
            if (pSeq != previewSeq.get() || cSeq != cancelSeq.get()) return@submitToWorker
            mainHandler.post {
                if (!closed.get() && pSeq == previewSeq.get() && cSeq == cancelSeq.get()) {
                    onResult(word)
                }
            }
        }
    }

    /**
     * Request final high-accuracy recognition (`beam = 300, topK = 4`) on finger lift.
     * Queued FIFO on the single worker thread so rapid back-to-back glides never drop earlier words.
     */
    fun requestCommit(
        layout: GlideGeometry.LayoutSpec,
        rawX: FloatArray,
        rawY: FloatArray,
        rawT: LongArray,
        pointCount: Int,
        contextWords: List<String>,
        onResult: (List<String>) -> Unit,
    ) {
        if (closed.get() || pointCount < 2) {
            mainHandler.post { if (!closed.get()) onResult(emptyList()) }
            return
        }
        pendingLayout = layout
        previewSeq.incrementAndGet()
        val cSeq = cancelSeq.get()
        val xCopy = rawX.copyOf(pointCount)
        val yCopy = rawY.copyOf(pointCount)
        val tCopy = rawT.copyOf(pointCount)

        val submitted = submitToWorker {
            if (cSeq != cancelSeq.get()) return@submitToWorker
            val dec = ensureInitializedOnWorker()
            if (dec == null) {
                mainHandler.post {
                    if (!closed.get() && cSeq == cancelSeq.get()) onResult(emptyList())
                }
                return@submitToWorker
            }
            applyLayoutOnWorker(layout)
            val (nx, ny, nt) = GlideGeometry.normalizePoints(layout, xCopy, yCopy, tCopy, pointCount)
            if (nx.size < 2) {
                mainHandler.post {
                    if (!closed.get() && cSeq == cancelSeq.get()) onResult(emptyList())
                }
                return@submitToWorker
            }
            dec.setContext(mergeWorkerContext(contextWords, cSeq))
            val words = runCatching {
                dec.recognize(nx, ny, nt, topK = FINAL_TOP_K, beamWidth = FINAL_BEAM_WIDTH)
                    .map { it.word }
            }.onFailure { err ->
                Log.w(TAG, "SwipeDecoder.recognize failed", err)
            }.getOrDefault(emptyList())

            if (cSeq != cancelSeq.get()) return@submitToWorker
            words.firstOrNull()?.let { top ->
                lastWorkerCommitWord = top
                lastWorkerCommitCancelSeq = cSeq
                lastWorkerCommitAtMs = SystemClock.uptimeMillis()
            }
            mainHandler.post {
                if (!closed.get() && cSeq == cancelSeq.get()) {
                    onResult(words)
                }
            }
        }
        if (!submitted) {
            mainHandler.post { if (!closed.get()) onResult(emptyList()) }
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
                lastWorkerCommitWord = null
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

    /**
     * When a user glides two words back-to-back faster than the main-thread commit callback lands
     * in the editor, append the just-decoded worker word so Context LM sees it immediately.
     */
    private fun mergeWorkerContext(callerContext: List<String>, cSeq: Long): List<String> {
        val recent = lastWorkerCommitWord ?: return callerContext
        if (lastWorkerCommitCancelSeq != cSeq) return callerContext
        if (SystemClock.uptimeMillis() - lastWorkerCommitAtMs > WORKER_CONTEXT_TTL_MS) return callerContext
        if (callerContext.lastOrNull()?.equals(recent, ignoreCase = true) == true) return callerContext
        return (callerContext + recent).takeLast(10)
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
        val loadedAltTrie = NativeSwipeTrie.loadFromBuffer(CONTRACTION_ALTERNATES_TSV, GlideGeometry.EN_LETTERS)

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
            decoder = dec
            Log.i(
                TAG,
                "FUTO Swipe ready (words=${loadedMainTrie.wordCount}+${loadedAltTrie?.wordCount ?: 0}, " +
                    "hasLm=${dec.hasLm()}, dir=${swipeDir.path})",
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
