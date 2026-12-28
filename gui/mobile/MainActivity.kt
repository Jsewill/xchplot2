package io.github.jsewill.xchplot2

import android.app.Activity
import android.app.AlertDialog
import android.content.ActivityNotFoundException
import android.content.Intent
import android.graphics.Color
import android.net.Uri
import android.os.Bundle
import android.view.View
import androidx.activity.SystemBarStyle
import androidx.activity.enableEdgeToEdge
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.webkit.WebViewCompat

private const val MIN_WEBVIEW = 105 // Chromium target in vite.config.ts

// Check before starting the renderer. An old WebView can fail both loading
// the app and shutting down when the user closes the update prompt.
class MainActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val engine = WebViewCompat.getCurrentWebViewPackage(this)
        if (engine == null) {
            AlertDialog.Builder(this)
                .setTitle("WebView is unavailable")
                .setMessage("Enable Android System WebView or Chrome in Android settings, then reopen xchplot2.")
                .setPositiveButton("Close") { _, _ -> finish() }
                .setOnCancelListener { finish() }
                .show()
            return
        }
        val major = engine.versionName?.substringBefore('.')?.toIntOrNull()
        if (major == null || major >= MIN_WEBVIEW) {
            startActivity(Intent(this, FarmActivity::class.java))
            finish()
            return
        }
        val provider = engine.packageName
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
}

class FarmActivity : TauriActivity() {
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
