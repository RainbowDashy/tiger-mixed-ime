package com.tigerime.android.ui.settings

import android.annotation.SuppressLint
import android.graphics.Color
import android.net.Uri
import android.os.Bundle
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.webkit.JavascriptInterface
import android.webkit.ValueCallback
import android.webkit.WebChromeClient
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.graphics.ColorUtils
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import androidx.webkit.WebViewAssetLoader
import com.tigerime.android.bridge.EngineRuntimeState
import com.tigerime.android.bridge.TigerEngineManager
import com.tigerime.android.bridge.TigerPreferences
import com.tigerime.android.ui.applySystemAndImeInsets
import com.tigerime.android.ui.configureEdgeToEdgeBars
import com.tigerime.android.ui.dp
import com.tigerime.android.ui.hairlinePx
import com.tigerime.android.ui.icons.TigerIcon
import com.tigerime.android.ui.icons.TigerIcons
import com.tigerime.android.ui.mediumSans
import com.tigerime.android.ui.pressableBox
import com.tigerime.android.ui.theme.KeyboardPalette
import com.tigerime.android.ui.theme.KeyboardTheme
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.ByteArrayInputStream
import java.util.Locale

class EngineSettingsActivity : AppCompatActivity() {

    private companion object {
        const val ASSET_SCHEME = "https"
        const val ASSET_HOST = "appassets.androidplatform.net"
        const val SETTINGS_URL = "https://appassets.androidplatform.net/assets/settings.html"
    }

    private lateinit var webView: WebView
    private var pendingFileCallback: ValueCallback<Array<Uri>>? = null
    private var pendingExportJson: String? = null
    private var pageFinished = false
    private var bootedWithReadyEngine = false

    private val openSyncFileLauncher = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        val cb = pendingFileCallback
        pendingFileCallback = null
        cb?.onReceiveValue(if (uri != null) arrayOf(uri) else null)
    }

    private val saveSyncFileLauncher = registerForActivityResult(ActivityResultContracts.CreateDocument("application/json")) { uri ->
        val cachedPayload = pendingExportJson
        pendingExportJson = null
        if (uri == null) return@registerForActivityResult

        lifecycleScope.launch {
            val result = withContext(Dispatchers.IO) {
                runCatching {
                    val payload = if (!cachedPayload.isNullOrBlank() && !TigerEngineManager.isErrorJson(cachedPayload)) {
                        cachedPayload
                    } else {
                        TigerEngineManager.ensureLoadedSuspend(applicationContext)
                        val exported = TigerEngineManager.bridgeRequestJson("GET", "/api/sync/export")
                        check(exported.isNotBlank() && !TigerEngineManager.isErrorJson(exported)) {
                            "引擎导出返回错误：$exported"
                        }
                        exported
                    }
                    val stream = contentResolver.openOutputStream(uri) ?: error("无法写入所选文件")
                    stream.bufferedWriter(Charsets.UTF_8).use { it.write(payload) }
                }
            }
            result
                .onSuccess { Toast.makeText(this@EngineSettingsActivity, "已导出 .tigersync 备份", Toast.LENGTH_SHORT).show() }
                .onFailure { Toast.makeText(this@EngineSettingsActivity, "导出失败：${it.message}", Toast.LENGTH_LONG).show() }
        }
    }

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val palette = KeyboardTheme.resolve(this, TigerPreferences(this).themeMode)
        configureEdgeToEdgeBars(palette.isDark)
        TigerEngineManager.ensureLoadedAsync(this)

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(palette.barBg)
            layoutParams = ViewGroup.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
            applySystemAndImeInsets()
        }

        val topBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setBackgroundColor(palette.barBg)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(52f))
            setPadding(dp(4f), 0, dp(16f), 0)
            addView(FrameLayout(this@EngineSettingsActivity).apply {
                contentDescription = "返回"
                minimumWidth = dp(48f); minimumHeight = dp(48f)
                layoutParams = LinearLayout.LayoutParams(dp(48f), dp(48f))
                background = pressableBox(Color.TRANSPARENT, palette.candidatePressedBg, dp(24f), overlayPressed = true)
                addView(ImageView(this@EngineSettingsActivity).apply {
                    setImageDrawable(TigerIcons.drawable(this@EngineSettingsActivity, TigerIcon.BACK_ARROW, palette.textPrimary, sizeDp = 21f))
                    layoutParams = FrameLayout.LayoutParams(dp(21f), dp(21f), Gravity.CENTER)
                })
                setOnClickListener { finish() }
            })
            addView(TextView(this@EngineSettingsActivity).apply {
                text = "输入与词库"
                typeface = mediumSans
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 17f)
                setTextColor(palette.textPrimary)
                setPadding(dp(4f), 0, 0, 0)
            })
        }

        val assetLoader = WebViewAssetLoader.Builder()
            .addPathHandler("/assets/", WebViewAssetLoader.AssetsPathHandler(this))
            .build()
        val themeCss = buildBridgeThemeCss(palette)

        webView = WebView(this).apply {
            setBackgroundColor(palette.keyboardBg)
            overScrollMode = View.OVER_SCROLL_IF_CONTENT_SCROLLS
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f)
            settings.apply {
                javaScriptEnabled = true
                domStorageEnabled = false
                allowFileAccess = false
                allowContentAccess = false
                blockNetworkLoads = true
            }
            addJavascriptInterface(InProcessTigerBridge(), "TigerBridge")
            webViewClient = object : WebViewClient() {
                override fun shouldOverrideUrlLoading(view: WebView, request: WebResourceRequest): Boolean =
                    !isAllowedAssetUri(request.url)

                @Deprecated("Deprecated in Java")
                override fun shouldOverrideUrlLoading(view: WebView, url: String): Boolean =
                    !isAllowedAssetUri(runCatching { Uri.parse(url) }.getOrNull())

                override fun shouldInterceptRequest(view: WebView, request: WebResourceRequest): WebResourceResponse {
                    val url = request.url
                    if (!isAllowedAssetUri(url)) return forbiddenResponse()
                    val assetResp = assetLoader.shouldInterceptRequest(url) ?: return forbiddenResponse()
                    if (url.path == "/assets/settings.html") {
                        return injectThemeStyleIntoHtml(assetResp, themeCss)
                    }
                    return assetResp
                }

                override fun onPageFinished(view: WebView, url: String?) {
                    super.onPageFinished(view, url)
                    pageFinished = true
                    view.evaluateJavascript(
                        """(function(){var p=document.getElementById('connPill');if(p)p.textContent='本地 JNI 已连接';})();""",
                        null,
                    )
                    if (!bootedWithReadyEngine && TigerEngineManager.state.value is EngineRuntimeState.Ready) {
                        bootedWithReadyEngine = true
                        view.evaluateJavascript("window.__tigerBootSettings && window.__tigerBootSettings();", null)
                    }
                }
            }
            webChromeClient = object : WebChromeClient() {
                override fun onShowFileChooser(
                    webView: WebView?, filePathCallback: ValueCallback<Array<Uri>>?, fileChooserParams: FileChooserParams?,
                ): Boolean {
                    pendingFileCallback?.onReceiveValue(null)
                    pendingFileCallback = filePathCallback
                    openSyncFileLauncher.launch(arrayOf("application/json", "*/*"))
                    return true
                }
            }
        }

        root.addView(topBar)
        root.addView(View(this).apply {
            setBackgroundColor(palette.barDivider)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, hairlinePx())
        })
        root.addView(webView)
        setContentView(root)

        bootedWithReadyEngine = TigerEngineManager.state.value is EngineRuntimeState.Ready
        webView.loadUrl(SETTINGS_URL)

        lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                TigerEngineManager.state.collectLatest { state ->
                    if (state is EngineRuntimeState.Ready && pageFinished) {
                        bootedWithReadyEngine = true
                        webView.evaluateJavascript("window.__tigerBootSettings && window.__tigerBootSettings();", null)
                    }
                }
            }
        }
    }

    private fun isAllowedAssetUri(uri: Uri?): Boolean =
        uri != null &&
            uri.scheme.equals(ASSET_SCHEME, ignoreCase = true) &&
            uri.host.equals(ASSET_HOST, ignoreCase = true)

    private fun forbiddenResponse(): WebResourceResponse =
        WebResourceResponse("text/plain", "utf-8", 403, "Forbidden", emptyMap(), ByteArrayInputStream(ByteArray(0)))

    private fun injectThemeStyleIntoHtml(base: WebResourceResponse, themeCss: String): WebResourceResponse {
        val rawHtml = runCatching {
            base.data?.bufferedReader(Charsets.UTF_8)?.use { it.readText() }
        }.getOrNull() ?: return forbiddenResponse()

        val styleTag = """<style id="tiger-bridge-theme">$themeCss</style>"""
        val patched = if (rawHtml.contains("</head>", ignoreCase = true)) {
            rawHtml.replaceFirst(Regex("</head>", RegexOption.IGNORE_CASE), "$styleTag</head>")
        } else {
            "$styleTag$rawHtml"
        }
        return WebResourceResponse(
            "text/html",
            "utf-8",
            200,
            "OK",
            base.responseHeaders ?: emptyMap(),
            ByteArrayInputStream(patched.toByteArray(Charsets.UTF_8)),
        )
    }

    private fun ensureContrast(fg: Int, bg: Int, fallbackBase: Int, minRatio: Double = 4.5): Int {
        val opaqueBg = if (Color.alpha(bg) == 255) bg else ColorUtils.compositeColors(bg, fallbackBase)
        val opaqueFg = if (Color.alpha(fg) == 255) fg else ColorUtils.compositeColors(fg, opaqueBg)
        if (ColorUtils.calculateContrast(opaqueFg, opaqueBg) >= minRatio) return opaqueFg

        val towardWhite = ColorUtils.calculateContrast(Color.WHITE, opaqueBg)
        val towardBlack = ColorUtils.calculateContrast(Color.BLACK, opaqueBg)
        val target = if (towardWhite >= towardBlack) Color.WHITE else Color.BLACK
        for (step in 1..20) {
            val candidate = ColorUtils.blendARGB(opaqueFg, target, step / 20f)
            if (ColorUtils.calculateContrast(candidate, opaqueBg) >= minRatio) return candidate
        }
        return target
    }

    private fun cssColor(c: Int): String = if (Color.alpha(c) == 255) {
        String.format(Locale.US, "#%02X%02X%02X", Color.red(c), Color.green(c), Color.blue(c))
    } else {
        "rgba(${Color.red(c)},${Color.green(c)},${Color.blue(c)},${String.format(Locale.US, "%.3f", Color.alpha(c) / 255f)})"
    }

    private fun buildBridgeThemeCss(p: KeyboardPalette): String {
        val scheme = if (p.isDark) "dark" else "light"
        val surface = p.barBg
        val accent = ensureContrast(p.accentPrimary, surface, surface)
        val accentHover = ensureContrast(p.keyAccentPressedBg, surface, surface)
        val onAccent = ensureContrast(p.keyAccentText, accent, surface)
        val okFg = ensureContrast(p.statusOkFg, p.statusOkBg, surface)
        val warnBg = Color.parseColor(if (p.isDark) "#2B2213" else "#FBF1DF")
        val warnFg = ensureContrast(Color.parseColor(if (p.isDark) "#F5BA63" else "#7A4304"), warnBg, surface)
        val dangerSoft = Color.parseColor(if (p.isDark) "#2D1817" else "#FEF2F1")
        val danger = ensureContrast(Color.parseColor(if (p.isDark) "#F97066" else "#B42318"), surface, surface)

        return ":root{" +
            "color-scheme:$scheme !important;" +
            "--bg:${cssColor(p.keyboardBg)} !important;" +
            "--surface:${cssColor(surface)} !important;" +
            "--surface-subtle:${cssColor(p.keyFuncBg)} !important;" +
            "--border:${cssColor(p.barDivider)} !important;" +
            "--text:${cssColor(ensureContrast(p.textPrimary, surface, surface))} !important;" +
            "--text-muted:${cssColor(ensureContrast(p.textSecondary, surface, surface))} !important;" +
            "--accent:${cssColor(accent)} !important;" +
            "--accent-hover:${cssColor(accentHover)} !important;" +
            "--accent-soft:${cssColor(p.accentSoft)} !important;" +
            "--on-accent:${cssColor(onAccent)} !important;" +
            "--ok-fg:${cssColor(okFg)} !important;" +
            "--ok-bg:${cssColor(p.statusOkBg)} !important;" +
            "--warn-fg:${cssColor(warnFg)} !important;" +
            "--warn-bg:${cssColor(warnBg)} !important;" +
            "--danger:${cssColor(danger)} !important;" +
            "--danger-soft:${cssColor(dangerSoft)} !important;" +
            "--radius:12px !important" +
            "}" +
            "body{padding-top:12px !important}" +
            ".shell>header,#desktopPathsCard,#activeSessionsRow{display:none !important}"
    }

    override fun onDestroy() {
        pendingFileCallback?.onReceiveValue(null)
        pendingFileCallback = null
        webView.removeJavascriptInterface("TigerBridge")
        webView.destroy()
        super.onDestroy()
    }

    private inner class InProcessTigerBridge {
        @JavascriptInterface
        fun request(method: String, path: String, bodyJson: String): String =
            TigerEngineManager.bridgeRequestJson(method, path, bodyJson)

        @JavascriptInterface
        fun saveSyncJson(filename: String, jsonPayload: String) = runOnUiThread {
            pendingExportJson = jsonPayload
            saveSyncFileLauncher.launch(filename)
        }
    }
}
