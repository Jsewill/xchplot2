package io.github.jsewill.xchplot2

import android.app.AlertDialog
import android.content.ActivityNotFoundException
import android.content.Intent
import android.graphics.Color
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.view.View
import android.webkit.WebView
import androidx.activity.SystemBarStyle
import androidx.activity.enableEdgeToEdge
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat

private const val MIN_WEBVIEW = 105 // Chromium target in vite.config.ts

class MainActivity : TauriActivity() {
    override fun onWebViewCreate(webView: WebView) {
        super.onWebViewCreate(webView)
        // Old WebViews can fail to parse the app before it can show an error.
        val major = version.substringBefore('.').toIntOrNull() ?: return
        if (major >= MIN_WEBVIEW) return

        val provider = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O)
            WebView.getCurrentWebViewPackage()?.packageName else "com.android.chrome"
        val name = when (provider) {
            "com.android.chrome" -> "Chrome"
            "com.google.android.webview" -> "Android System WebView"
            else -> "your system WebView"
        }
        val dialog = AlertDialog.Builder(this)
            .setTitle("Update WebView to open xchplot2")
            .setMessage("This device uses WebView $major. Update $name to version $MIN_WEBVIEW or later, then reopen xchplot2.")
            .setNegativeButton("Close") { _, _ -> finish() }
            .setOnCancelListener { finish() }
        if (provider == "com.android.chrome" || provider == "com.google.android.webview") {
            dialog.setPositiveButton("Open app store") { _, _ ->
                try {
                    startActivity(Intent(Intent.ACTION_VIEW, Uri.parse("market://details?id=$provider")))
                    finish()
                } catch (_: ActivityNotFoundException) {
                    AlertDialog.Builder(this)
                        .setMessage("No app store opened. Check for a system update in Android settings, then reopen xchplot2.")
                        .setPositiveButton("Close") { _, _ -> finish() }
                        .setOnCancelListener { finish() }
                        .show()
                }
            }
        }
        dialog.show()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        val surface = Color.rgb(12, 18, 36)
        enableEdgeToEdge(SystemBarStyle.dark(surface), SystemBarStyle.dark(surface))
        super.onCreate(savedInstanceState)

        // Modern Android draws under both bars. Some WebViews report zero
        // CSS safe-area insets, leaving the top menu and bottom button covered.
        val content = findViewById<View>(android.R.id.content)
        content.setBackgroundColor(surface)
        ViewCompat.setOnApplyWindowInsetsListener(content) { view, insets ->
            val safe = insets.getInsets(
                WindowInsetsCompat.Type.systemBars() or
                    WindowInsetsCompat.Type.displayCutout() or
                    WindowInsetsCompat.Type.ime()
            )
            view.setPadding(safe.left, safe.top, safe.right, safe.bottom)
            insets.inset(safe.left, safe.top, safe.right, safe.bottom)
        }
        ViewCompat.requestApplyInsets(content)
    }
}
