package com.tigerime.android.ui.settings

import android.annotation.SuppressLint
import android.net.Uri
import android.os.Bundle
import android.util.TypedValue
import android.view.Gravity
import android.view.ViewGroup
import android.webkit.JavascriptInterface
import android.webkit.ValueCallback
import android.webkit.WebChromeClient
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebView
import android.webkit.WebViewClient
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
import com.tigerime.android.ui.theme.KeyboardTheme

/**
 * Hosts `crates/tiger-server/static/settings.html` completely in-process via `WebViewAssetLoader`
 * and `window.TigerBridge.request(method, path, bodyJson)` — zero open TCP ports or network use,
 * with native Storage Access Framework pickers for `.tigersync` backup export and restore.
 */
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
                Toast.makeText(this, "导出失败: ${err.message}", Toast.LENGTH_LONG).show()
            }
        }
    }

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        WindowCompat.setDecorFitsSystemWindows(window, false)

        val prefs = TigerPreferences(this)
        val palette = KeyboardTheme.resolve(this, prefs.themeMode)
        val dp = { v: Float -> (v * resources.displayMetrics.density + 0.5f).toInt() }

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
            setPadding(dp(12f), dp(10f), dp(12f), dp(10f))
        }
        val backBtn = TextView(this).apply {
            text = "← 返回"
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f)
            setTextColor(palette.accentAmber)
            setPadding(dp(6f), dp(4f), dp(14f), dp(4f))
            setOnClickListener { finish() }
        }
        val titleTv = TextView(this).apply {
            text = "解码引擎与个人词库"
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 16.5f)
            setTextColor(palette.textPrimary)
        }
        topBar.addView(backBtn)
        topBar.addView(titleTv)

        val assetLoader = WebViewAssetLoader.Builder()
            .addPathHandler("/assets/", WebViewAssetLoader.AssetsPathHandler(this))
            .build()

        webView = WebView(this).apply {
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
                    // Hook `#btnExportSync` to use Android's native SAF CreateDocument file saver
                    view.evaluateJavascript(
                        """
                        (function() {
                          var pill = document.getElementById('connPill');
                          if (pill) pill.textContent = '本地 JNI 已连接';
                          var exportBtn = document.getElementById('btnExportSync');
                          if (exportBtn && window.TigerBridge && window.TigerBridge.saveSyncJson) {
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
        root.addView(webView)

        ViewCompat.setOnApplyWindowInsetsListener(root) { view, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            view.setPadding(bars.left, bars.top, bars.right, bars.bottom)
            insets
        }

        setContentView(root)
        webView.loadUrl("https://appassets.androidplatform.net/assets/settings.html")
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
