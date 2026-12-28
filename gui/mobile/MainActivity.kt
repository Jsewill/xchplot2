package io.github.jsewill.xchplot2

import android.graphics.Color
import android.os.Bundle
import android.view.View
import androidx.activity.SystemBarStyle
import androidx.activity.enableEdgeToEdge
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat

class MainActivity : TauriActivity() {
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
