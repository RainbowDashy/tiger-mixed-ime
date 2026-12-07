package com.tigerime.android.ui.settings

import android.annotation.SuppressLint
import android.graphics.Color
import android.graphics.Typeface
import android.net.Uri
import android.os.Build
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
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.webkit.WebViewAssetLoader
import com.tigerime.android.bridge.TigerEngineManager
import com.tigerime.android.bridge.TigerPreferences
import com.tigerime.android.ui.icons.TigerIcon
import com.tigerime.android.ui.icons.TigerIcons
import com.tigerime.android.ui.theme.KeyboardPalette
import com.tigerime.android.ui.theme.KeyboardTheme
import kotlin.math.max
import kotlin.math.roundToInt

class EngineSettingsActivity : AppCompatActivity() {

    private lateinit var webView: WebView
    private var pendingFileCallback: ValueCallback<Array<Uri>>? = null
    private var pendingExportJson: String? = null

    private val openSyncFileLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri: Uri? ->
        val cb = pendingFileCallback
        pendingFileCallback = null
        if (uri != null) {
            cb?.onReceiveValue(arrayOf(uri))
        } else {
            cb?.onReceiveValue(null)
        }
    }

    private val saveSyncFileLauncher = registerForActivityResult(
        ActivityResultContracts.CreateDocument("application/json")
    ) { uri: Uri? ->
        val payload = pendingExportJson
        pendingExportJson = null
        if (uri != null && payload != null) {
            runCatching {
                contentResolver.openOutputStream(uri)?.bufferedWriter()?.use { it.write(payload) }
            }.onSuccess {
                Toast.makeText(this, "已导出 .tigersync 备份", Toast.LENGTH_SHORT).show()
            }.onFailure { err ->
                Toast.makeText(this, "导出失败：${err.message}", Toast.LENGTH_LONG).show()
            }
        }
    }

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        WindowCompat.setDecorFitsSystemWindows(window, false)

        val prefs = TigerPreferences(this)
        val palette = KeyboardTheme.resolve(this, prefs.themeMode)
        val density = resources.displayMetrics.density
        val dp = { v: Float -> (v * density + 0.5f).toInt() }
        val hairlinePx = max(1, (0.5f * density).roundToInt())

        @Suppress("DEPRECATION")
        window.statusBarColor = Color.TRANSPARENT
        @Suppress("DEPRECATION")
        window.navigationBarColor = Color.TRANSPARENT
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            window.isNavigationBarContrastEnforced = false
        }
        WindowCompat.getInsetsController(window, window.decorView).apply {
            isAppearanceLightStatusBars = !palette.isDark
            isAppearanceLightNavigationBars = !palette.isDark
        }

        TigerEngineManager.ensureLoadedAsync(this)

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(palette.barBg)
            layoutParams = ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT,
            )
        }

        val topBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setBackgroundColor(palette.barBg)
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                dp(52f),
            )
            setPadding(dp(4f), 0, dp(16f), 0)
        }

        val backBtn = FrameLayout(this).apply {
            contentDescription = "返回"
            minimumWidth = dp(48f)
            minimumHeight = dp(48f)
            layoutParams = LinearLayout.LayoutParams(dp(48f), dp(48f))
            val icon = ImageView(this@EngineSettingsActivity).apply {
                setImageDrawable(
                    TigerIcons.drawable(
                        this@EngineSettingsActivity,
                        TigerIcon.BACK_ARROW,
                        palette.textPrimary,
                        sizeDp = 21f,
                    )
                )
                layoutParams = FrameLayout.LayoutParams(dp(21f), dp(21f), Gravity.CENTER)
            }
            addView(icon)
            setOnClickListener { finish() }
        }

        val titleTv = TextView(this).apply {
            text = "输入与词库"
            typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 17f)
            setTextColor(palette.textPrimary)
            setPadding(dp(4f), 0, 0, 0)
        }
        topBar.addView(backBtn)
        topBar.addView(titleTv)

        val topDivider = View(this).apply {
            setBackgroundColor(palette.barDivider)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, hairlinePx)
        }

        val assetLoader = WebViewAssetLoader.Builder()
            .addPathHandler("/assets/", WebViewAssetLoader.AssetsPathHandler(this))
            .build()

        val injectedThemeCss = buildBridgeThemeCss(palette)

        webView = WebView(this).apply {
            setBackgroundColor(palette.keyboardBg)
            overScrollMode = View.OVER_SCROLL_IF_CONTENT_SCROLLS
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                0,
                1f,
            )
            settings.javaScriptEnabled = true
            settings.domStorageEnabled = false
            settings.allowFileAccess = false
            settings.allowContentAccess = true
            addJavascriptInterface(InProcessTigerBridge(), "TigerBridge")

            webViewClient = object : WebViewClient() {
                override fun shouldInterceptRequest(
                    view: WebView,
                    request: WebResourceRequest,
                ): WebResourceResponse? {
                    return assetLoader.shouldInterceptRequest(request.url)
                }

                override fun onPageFinished(view: WebView, url: String?) {
                    super.onPageFinished(view, url)
                    val escapedCss = injectedThemeCss
                        .replace("\\", "\\\\")
                        .replace("'", "\\'")
                        .replace("\n", " ")
                    view.evaluateJavascript(
                        """
                        (function() {
                          var styleEl = document.getElementById('tiger-android-theme');
                          if (!styleEl) {
                            styleEl = document.createElement('style');
                            styleEl.id = 'tiger-android-theme';
                            document.head.appendChild(styleEl);
                          }
                          styleEl.textContent = '$escapedCss';
                          var pill = document.getElementById('connPill');
                          if (pill) pill.textContent = '本地 JNI 已连接';
                          var exportBtn = document.getElementById('btnExportSync');
                          if (exportBtn && window.TigerBridge && window.TigerBridge.saveSyncJson && !exportBtn.dataset.safHooked) {
                            exportBtn.dataset.safHooked = '1';
                            exportBtn.addEventListener('click', function(ev) {
                              ev.stopImmediatePropagation();
                              ev.preventDefault();
                              var raw = window.TigerBridge.request('GET', '/api/sync/export', '');
                              var name = 'tiger-mixed-ime-backup-' + new Date().toISOString().slice(0, 10) + '.tigersync.json';
                              window.TigerBridge.saveSyncJson(name, raw);
                            }, true);
                          }
                        })();
                        """.trimIndent(),
                        null,
                    )
                }
            }

            webChromeClient = object : WebChromeClient() {
                override fun onShowFileChooser(
                    webView: WebView?,
                    filePathCallback: ValueCallback<Array<Uri>>?,
                    fileChooserParams: FileChooserParams?,
                ): Boolean {
                    pendingFileCallback?.onReceiveValue(null)
                    pendingFileCallback = filePathCallback
                    openSyncFileLauncher.launch(arrayOf("application/json", "*/*"))
                    return true
                }
            }
        }

        root.addView(topBar)
        root.addView(topDivider)
        root.addView(webView)

        ViewCompat.setOnApplyWindowInsetsListener(root) { view, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.ime())
            view.setPadding(bars.left, bars.top, bars.right, bars.bottom)
            insets
        }

        setContentView(root)
        webView.loadUrl("https://appassets.androidplatform.net/assets/settings.html")
    }

    private fun cssRgba(c: Int): String {
        val a = Color.alpha(c)
        val r = Color.red(c)
        val g = Color.green(c)
        val b = Color.blue(c)
        return if (a == 255) {
            String.format("#%02X%02X%02X", r, g, b)
        } else {
            val alphaFloat = String.format(java.util.Locale.US, "%.3f", a / 255f)
            "rgba($r, $g, $b, $alphaFloat)"
        }
    }

    private fun buildBridgeThemeCss(p: KeyboardPalette): String {
        val scheme = if (p.isDark) "dark" else "light"
        return """
            :root {
              color-scheme: $scheme !important;
              --bg: ${cssRgba(p.keyboardBg)} !important;
              --surface: ${cssRgba(p.barBg)} !important;
              --surface-subtle: ${cssRgba(p.keyFuncBg)} !important;
              --border: ${cssRgba(p.barDivider)} !important;
              --text: ${cssRgba(p.textPrimary)} !important;
              --text-muted: ${cssRgba(p.textSecondary)} !important;
              --accent: ${cssRgba(p.accentPrimary)} !important;
              --accent-hover: ${cssRgba(p.keyAccentPressedBg)} !important;
              --accent-soft: ${cssRgba(p.accentSoft)} !important;
              --ok-fg: ${cssRgba(p.statusOkFg)} !important;
              --ok-bg: ${cssRgba(p.statusOkBg)} !important;
              --radius: 12px !important;
            }
            html {
              -webkit-tap-highlight-color: transparent;
              overscroll-behavior-y: contain;
            }
            body {
              padding-top: 12px !important;
            }
            .shell > header,
            #desktopPathsCard,
            #activeSessionsRow {
              display: none !important;
            }
            button, a, input, select, textarea, .tab {
              touch-action: manipulation;
            }
            button, .tab {
              user-select: none;
              -webkit-user-select: none;
            }
            input:not([type="range"]):not([type="checkbox"]), select, textarea {
              font-size: 16px !important;
            }
            input[type="number"], .num, td {
              font-variant-numeric: tabular-nums;
            }
            @media (prefers-reduced-motion: reduce) {
              *, *::before, *::after {
                animation: none !important;
                transition: none !important;
              }
            }
        """.trimIndent()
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
        fun request(method: String, path: String, bodyJson: String): String {
            return TigerEngineManager.bridgeRequestJson(method, path, bodyJson)
        }

        @JavascriptInterface
        fun saveSyncJson(filename: String, jsonPayload: String) {
            runOnUiThread {
                pendingExportJson = jsonPayload
                saveSyncFileLauncher.launch(filename)
            }
        }
    }
}
