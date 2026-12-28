package io.github.jsewill.xchplot2

import android.app.Activity
import android.content.ActivityNotFoundException
import android.os.Build
import app.tauri.PermissionState
import app.tauri.annotation.Command
import app.tauri.annotation.Permission
import app.tauri.annotation.PermissionCallback
import app.tauri.annotation.TauriPlugin
import app.tauri.plugin.Invoke
import app.tauri.plugin.Plugin

// The management app may launch the volunteer app, but never passes a farm
// invitation, a grant or an order to it. Lending always starts in that app.
@TauriPlugin(permissions = [
    Permission(strings = ["android.permission.ACCESS_LOCAL_NETWORK"], alias = "farm")
])
class FarmAccessPlugin(private val activity: Activity) : Plugin(activity) {
    @Command
    fun network(invoke: Invoke) {
        if (Build.VERSION.SDK_INT < 37 || getPermissionState("farm") == PermissionState.GRANTED) {
            invoke.resolve()
        } else {
            requestPermissionForAlias("farm", invoke, "networkResult")
        }
    }

    @PermissionCallback
    fun networkResult(invoke: Invoke) {
        if (getPermissionState("farm") == PermissionState.GRANTED) {
            invoke.resolve()
        } else {
            invoke.reject("Allow Local network in Android settings for xchplot2, then try again.")
        }
    }

    @Command
    fun worker(invoke: Invoke) {
        val intent = activity.packageManager.getLaunchIntentForPackage("org.xchplot2.switchboard")
        if (intent == null) {
            invoke.reject("Install the xchplot2 Android worker to lend this device. Farm access is separate.")
            return
        }
        try {
            activity.startActivity(intent)
            invoke.resolve()
        } catch (_: ActivityNotFoundException) {
            invoke.reject("Open the xchplot2 Android worker from the app menu.")
        }
    }
}
