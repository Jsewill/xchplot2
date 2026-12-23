package org.xchplot2.switchboard;

import android.app.ActivityManager;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.net.ConnectivityManager;
import android.net.Network;
import android.net.NetworkCapabilities;
import android.os.BatteryManager;
import android.os.PowerManager;

import java.net.Inet4Address;
import java.util.Locale;

final class Conditions {
    static final long MIB = 1L << 20;
    static final int SMALL = 512, LARGE = 3584;
    private final ActivityManager memory;
    private final Context context;
    private final IntentFilter battery = new IntentFilter(Intent.ACTION_BATTERY_CHANGED);
    private final ConnectivityManager network;
    private final PowerManager power;
    private final ActivityManager.MemoryInfo sample = new ActivityManager.MemoryInfo();
    Network route;
    private boolean lan, metered, vpn, batterySaver;
    boolean pluggedIn;
    int heat;
    private long reserved;
    long available;

    Conditions(Context context) {
        memory = context.getSystemService(ActivityManager.class);
        this.context = context;
        network = context.getSystemService(ConnectivityManager.class);
        power = context.getSystemService(PowerManager.class);
    }

    void read() {
        route = network.getActiveNetwork();
        NetworkCapabilities caps = network.getNetworkCapabilities(route);
        vpn = caps != null && caps.hasTransport(NetworkCapabilities.TRANSPORT_VPN);
        lan = caps != null && !vpn &&
            (caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) ||
             caps.hasTransport(NetworkCapabilities.TRANSPORT_ETHERNET));
        metered = caps == null || !caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_METERED);
        // Charge limits can pause charging while the phone still has external power.
        Intent status = context.registerReceiver(null, battery);
        pluggedIn = status != null && status.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) > 0;
        batterySaver = power.isPowerSaveMode();
        heat = power.getCurrentThermalStatus();
        memory.getMemoryInfo(sample);
        // Reserve headroom for Android and the UI outside the worker's cap.
        reserved = Math.max(Math.min(1024 * MIB, sample.totalMem / 5), sample.threshold + 384 * MIB);
        available = Math.max(0, sample.availMem - reserved);
    }

    String networkIssue(String broker) {
        if (vpn) return "VPN active. This test needs a direct connection to the computer on a trusted local network.";
        if (!lan) return "Connect to the same Wi-Fi or wired network as the computer.";
        if (broker != null && !onLink(broker))
            return "The computer’s address is outside this network. Check the broker address and Wi-Fi.";
        return null;
    }

    private boolean onLink(String broker) {
        if (broker.startsWith("127.0.0.1:")) return true;
        var properties = network.getLinkProperties(route);
        if (properties == null) return false;
        try {
            var host = Inet4Address.getByName(broker.substring(0, broker.indexOf(':')));
            return properties.getRoutes().stream().anyMatch(r -> !r.hasGateway() && r.matches(host));
        } catch (Exception ignored) {
            return false;
        }
    }

    String hold(int budget, boolean starting) {
        if (metered) return "Choose an unmetered Wi-Fi network to lend CPU time.";
        if (!pluggedIn) return "Connect a charger to lend CPU time. If it’s connected, check the cable and power source.";
        if (batterySaver) return "Wait until Battery Saver turns off to start lending.";
        if (heat >= PowerManager.THERMAL_STATUS_MODERATE)
            return "Let your phone cool down before lending again.";
        if (sample.lowMemory || (!starting && available < 128 * MIB))
            return "Android needs more memory. Close other apps before restarting.";
        if (starting && available < budget * MIB)
            return "This setting needs " + requiredRam(budget) + " free, including room for Android. " +
                (budget == LARGE ? "Close other apps or try 512 MiB." : "Close other apps and try again.");
        return null;
    }

    String thermalState() {
        if (heat == PowerManager.THERMAL_STATUS_NONE) return "Normal";
        if (heat == PowerManager.THERMAL_STATUS_LIGHT) return "Warm";
        return "Cooling";
    }

    String requiredRam(int budget) {
        double tenths = (reserved + budget * MIB) * 10.0 / (1024 * MIB);
        return String.format(Locale.US, "%.1f GiB", Math.ceil(tenths) / 10);
    }

    String freeRam() {
        double tenths = sample.availMem * 10.0 / (1024 * MIB);
        return String.format(Locale.US, "%.1f GiB", Math.floor(tenths) / 10);
    }
}
