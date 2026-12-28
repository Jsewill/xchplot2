package org.xchplot2.switchboard;

import static org.xchplot2.switchboard.RouteView.*;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.ComponentCallbacks2;
import android.content.Intent;
import android.graphics.Insets;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.net.Network;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.text.InputType;
import android.text.SpannableString;
import android.text.style.ForegroundColorSpan;
import android.view.Gravity;
import android.view.View;
import android.view.WindowInsets;
import android.view.WindowManager;
import android.view.inputmethod.InputMethodManager;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.Comparator;
import java.util.Locale;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;

public final class MainActivity extends Activity implements Worker.Listener {
    private static final int SURFACE = 0xff151e36, BORDER = 0xff303e5c, WIDTH = -1, AUTO = -2;
    private static final long SESSION_MS = 15 * 60 * 1000L;
    private final Handler ui = new Handler(Looper.getMainLooper());
    private final Runnable tick = this::refresh;
    private ScrollView scroll;
    private LinearLayout metrics, choices, connect, approval;
    private RouteView route;
    private EditText address;
    private CheckBox vpn;
    private TextView state, headline, summary, footnote, request, requestLabel, elapsed, info, poolId, hardware;
    private final TextView[] readings = new TextView[3], names = new TextView[3], health = new TextView[3];
    private Button main, watch, forget, small, large, automatic;
    private Conditions conditions;
    private ScheduledExecutorService cpuChecks;
    private Network activeNetwork;
    private String directory, broker, identity, workerName, failure;
    private String pendingLink, linkedAddress, linkedPool = "";
    private Worker worker;
    private boolean visible, corrupt;
    private int budget = Conditions.SMALL;
    private int approvedMiB = Conditions.SMALL, approvedThreads = 2;
    private boolean adaptive;
    private long expiry;
    private long failedTasks, sentAtFailure;

    @Override public void onCreate(Bundle saved) {
        super.onCreate(saved);
        conditions = new Conditions(this);
        buildScreen();
        try (InputStream file = getAssets().open("broker")) {
            address.setText(new java.io.BufferedReader(new java.io.InputStreamReader(file, StandardCharsets.US_ASCII)).readLine());
        } catch (IOException ignored) { /* A broker can always be entered manually. */ }
        idle(conditions.previousExitAdvice());
        pairingLink(getIntent());
    }

    @Override protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        pairingLink(intent);
    }

    // A scanned link can fill the form. It never replaces a membership,
    // opens a socket, requests approval or starts work.
    private void pairingLink(Intent intent) {
        pendingLink = null;
        if (corrupt || !Intent.ACTION_VIEW.equals(intent.getAction())) return;
        String link = intent.getDataString();
        if (link == null || link.length() > 128) return;
        if (worker != null) {
            // A new scan can arrive while the previous session is stopping.
            if (worker.stopReason != null) pendingLink = link;
            return;
        }
        applyPairingLink(link);
    }

    private void applyPairingLink(String link) {
        var match = java.util.regex.Pattern.compile(
            "xchplot2://pair/([0-9.]+:[0-9]{1,5})(?:\\?pool=([0-9a-f]{64}))?").matcher(link);
        if (!match.matches() || (BrokerRoute.address(match.group(1), false) == null &&
                BrokerRoute.address(match.group(1), true) == null)) {
            failure = "This link has no valid private pool. Scan the code on your computer again.";
        } else if (identity != null) {
            if (!broker.equals(match.group(1)) || (match.group(2) != null && !identity.equals(match.group(2))))
                failure = "Paired with a different pool. To switch, forget this pool first and reopen the link.";
        } else {
            linkedAddress = match.group(1);
            linkedPool = match.group(2) == null ? "" : match.group(2);
            address.setText(linkedAddress);
            failure = linkedPool.isEmpty() ? "Check the broker address on the computer before pairing." :
                "Check pool " + linkedPool.substring(0, 12) + " on the computer before pairing.";
        }
        if (visible) refresh();
    }

    @Override protected void onResume() {
        super.onResume();
        visible = true;
        // Read the kernel's quota and affinity on a thread with the same
        // priority as lending. Android can give the UI more CPUs.
        conditions.cores = -1;
        var checks = Executors.newSingleThreadScheduledExecutor();
        cpuChecks = checks;
        checks.scheduleWithFixedDelay(() -> {
            android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_BACKGROUND);
            int cores = Worker.usableCpus();
            ui.post(() -> {
                if (cpuChecks != checks || conditions.cores == cores) return;
                conditions.cores = cores;
                refresh();
            });
        }, 0, 2, TimeUnit.SECONDS);
        refresh();
    }

    @Override protected void onPause() {
        visible = false;
        cpuChecks.shutdownNow();
        cpuChecks = null;
        pendingLink = null;
        ui.removeCallbacks(tick);
        if (worker == null) select(Conditions.SMALL, 2, false);
        stop("Stopped when you left the app. Start again when you're ready.");
        super.onPause();
    }

    @Override public void onTrimMemory(int level) {
        super.onTrimMemory(level);
        if (worker != null && worker.mode == Worker.Mode.LEND &&
            level >= ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW)
            stop("Android needs more memory. Close other apps before trying again.");
    }

    private int dp(int value) { return Math.round(getResources().getDisplayMetrics().density * value); }

    private GradientDrawable surface(int color, int border, int radius) {
        GradientDrawable shape = new GradientDrawable();
        shape.setColor(color);
        if (border != 0) shape.setStroke(dp(1), border);
        shape.setCornerRadius(dp(radius));
        return shape;
    }

    private <T extends View> T add(LinearLayout parent, T child, int height, int margin) {
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(WIDTH, height);
        if (parent.getOrientation() == LinearLayout.HORIZONTAL) {
            lp.width = 0; lp.weight = 1;
            if (parent.getChildCount() > 0) lp.leftMargin = dp(margin);
        } else lp.topMargin = dp(margin);
        parent.addView(child, lp);
        return child;
    }

    private LinearLayout row(LinearLayout parent, boolean horizontal, int gap) {
        LinearLayout view = new LinearLayout(this);
        view.setOrientation(horizontal ? LinearLayout.HORIZONTAL : LinearLayout.VERTICAL);
        if (horizontal) view.setGravity(Gravity.CENTER_VERTICAL);
        return add(parent, view, AUTO, gap);
    }

    private TextView text(LinearLayout parent, String value, int size, int color, boolean bold, int gap) {
        TextView v = add(parent, new TextView(this), AUTO, gap);
        v.setTextColor(color);
        v.setTextSize(size);
        v.setTypeface(Typeface.create(bold ? "sans-serif-black" : "sans-serif", Typeface.NORMAL));
        v.setText(value);
        v.setIncludeFontPadding(false);
        if (size <= 12) {
            v.setTypeface(Typeface.MONOSPACE);
            v.setLetterSpacing(0.045f);
        }
        return v;
    }

    private Button button(LinearLayout parent, String value, int gap, Runnable action) {
        Button b = add(parent, new Button(this), AUTO, gap);
        b.setAllCaps(false);
        b.setText(value);
        b.setTextSize(15);
        b.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        b.setMinHeight(dp(50));
        b.setMinimumHeight(dp(50));
        b.setPadding(dp(8), dp(11), dp(8), dp(11));
        b.setOnClickListener(v -> action.run());
        style(b, SURFACE, TEXT);
        return b;
    }

    private void style(Button b, int fill, int color) {
        b.setTextColor(color);
        var normal = surface(fill, fill == SURFACE ? BORDER : 0, 13);
        b.setBackground(new android.graphics.drawable.RippleDrawable(
            android.content.res.ColorStateList.valueOf(0x407a8daa), normal, null));
    }

    private void buildScreen() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(INK);
        root.setOnApplyWindowInsetsListener((v, w) -> {
            Insets in = w.getInsets(WindowInsets.Type.systemBars() | WindowInsets.Type.displayCutout() | WindowInsets.Type.ime());
            int horizontal = Math.max(dp(20), (getResources().getDisplayMetrics().widthPixels - dp(560))/2);
            v.setPadding(horizontal + in.left, in.top, horizontal + in.right, in.bottom);
            return WindowInsets.CONSUMED;
        });
        scroll = new ScrollView(this);
        root.addView(scroll, new LinearLayout.LayoutParams(WIDTH, 0, 1));
        LinearLayout body = new LinearLayout(this);
        body.setOrientation(LinearLayout.VERTICAL);
        body.setPadding(0, dp(18), 0, dp(10));
        scroll.addView(body, new ScrollView.LayoutParams(WIDTH, AUTO));

        LinearLayout brand = row(body, true, 0);
        TextView title = text(brand, "", 23, TEXT, true, 0);
        title.setCompoundDrawablesRelativeWithIntrinsicBounds(R.drawable.icon, 0, 0, 0);
        var mark = title.getCompoundDrawablesRelative()[0];
        mark.setBounds(0, 0, dp(32), dp(32));
        title.setCompoundDrawablesRelative(mark, null, null, null);
        title.setCompoundDrawablePadding(dp(5));
        SpannableString logo = new SpannableString("xchplot2");
        logo.setSpan(new ForegroundColorSpan(ORANGE), 7, 8, 0);
        title.setText(logo);
        text(brand, "SWITCHBOARD", 11, MUTED, false, 0).setGravity(Gravity.END);
        LinearLayout panel = row(body, false, 16);
        panel.setBackground(surface(SURFACE, BORDER, 20));
        panel.setPadding(dp(18), dp(18), dp(18), dp(17));
        LinearLayout top = row(panel, true, 0);
        state = text(top, "", 11, MINT, false, 0);
        elapsed = text(top, "", 11, MUTED, false, 4);
        elapsed.setGravity(Gravity.END);
        headline = text(panel, "", 30, TEXT, true, 7);
        headline.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        route = add(panel, new RouteView(this), dp(92), 10);
        summary = text(panel, "", 15, TEXT, false, 11);
        summary.setLineSpacing(dp(2), 1);
        approval = row(panel, false, 13);
        requestLabel = text(approval, "", 11, MUTED, false, 0);
        request = text(approval, "", 21, AMBER, true, 5);
        request.setTypeface(Typeface.create("monospace", Typeface.BOLD));
        metrics = row(panel, true, 17);
        for (int i = 0; i < 3; i++) {
            LinearLayout column = row(metrics, false, 4);
            readings[i] = text(column, "—", 19, TEXT, true, 0);
            names[i] = text(column, "", 11, MUTED, false, 4);
        }

        connect = row(body, false, 22);
        TextView field = text(connect, "BROKER ADDRESS", 12, MINT, false, 0);
        address = add(connect, new EditText(this), AUTO, 8);
        address.setId(View.generateViewId());
        field.setLabelFor(address.getId());
        address.setTextColor(TEXT);
        address.setHintTextColor(MUTED);
        address.setTextSize(17);
        address.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI |
            InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS);
        address.setSingleLine(true);
        address.setTypeface(Typeface.MONOSPACE);
        address.setHint("192.168.1.20:18444");
        address.setPadding(dp(14), dp(14), dp(14), dp(14));
        address.setBackground(surface(SURFACE, BORDER, 12));
        address.setImportantForAutofill(View.IMPORTANT_FOR_AUTOFILL_NO);
        vpn = add(connect, new CheckBox(this), AUTO, 7);
        vpn.setText("Use private VPN");
        vpn.setTextColor(TEXT);
        vpn.setMinHeight(dp(48));
        TextView guidance = text(connect, "Use the computer’s LAN address and broker port.", 14, MUTED, false, 0);
        vpn.setOnCheckedChangeListener((button, checked) -> {
            address.setError(null);
            address.setHint(checked ? "100.100.10.20:18444" : "192.168.1.20:18444");
            guidance.setText(checked ? "Use the broker’s address on your trusted VPN over unmetered Wi-Fi. This pairing will require the VPN." :
                "Use the computer’s LAN address and broker port.");
            if (worker == null && identity == null && visible) refresh();
        });
        poolId = text(body, "", 11, MUTED, false, 15);

        choices = row(body, false, 20);
        text(choices, "WORKER RAM", 12, MINT, false, 0);
        LinearLayout limits = row(choices, true, 8);
        small = button(limits, "512 MiB", 0, () -> select(Conditions.SMALL, 2, false));
        large = button(limits, "3.5 GiB", 7, () -> confirmLarge(false));
        automatic = button(limits, "Auto k28", 7, () -> confirmLarge(true));
        footnote = text(choices, "", 14, MUTED, false, 8);

        text(body, "THIS PHONE", 12, MINT, false, 21);
        LinearLayout devices = row(body, true, 10);
        String[] fields = {"POWER", "HEAT", "FREE RAM"};
        for (int i = 0; i < 3; i++) {
            LinearLayout column = row(devices, false, 5);
            health[i] = text(column, "—", 16, TEXT, true, 0);
            text(column, fields[i], 11, MUTED, false, 4);
        }
        hardware = text(body, "", 14, MUTED, false, 12);
        info = text(body, "", 14, MUTED, false, 10);
        info.setLineSpacing(dp(2), 1);
        forget = button(body, "Forget this pool", 17, this::confirmForget);
        style(forget, INK, MUTED);
        LinearLayout actions = row(root, true, 0);
        actions.setPadding(0, dp(9), 0, dp(14));
        watch = button(actions, "Watch pool", 0, () -> begin(Worker.Mode.WATCH));
        main = button(actions, "Pair phone", 10, () -> {
            if (worker != null) stop("");
            else if (corrupt) confirmForget();
            else begin(identity == null ? Worker.Mode.PAIR : Worker.Mode.LEND);
        });
        setContentView(root);
    }

    private static String team(int threads) {
        return threads + (threads == 1 ? " CPU thread" : " CPU threads");
    }

    private static String memory(int mib) {
        return mib == Conditions.LARGE ? "3.5 GiB" : mib + " MiB";
    }

    private static String passes(Worker.Plan plan) {
        return plan.passes == 1 ? "one pass" : plan.passes + " passes to save RAM";
    }

    private void select(int value, int threads, boolean auto) {
        approvedMiB = budget = value;
        approvedThreads = threads;
        adaptive = auto;
        for (Button button : new Button[]{small, large, automatic}) {
            boolean selected = button == (auto ? automatic : value == Conditions.SMALL ? small : large);
            button.setSelected(selected);
            style(button, selected ? (button == small ? MINT : AMBER) : SURFACE, selected ? INK : TEXT);
        }
        if (visible) refresh();
    }

    private void confirmLarge(boolean auto) {
        if (worker != null || identity == null || !visible) return;
        conditions.read();
        int threads = conditions.threads(auto);
        try {
            Worker.Plan plan = Worker.forecast(broker, threads, auto ? conditions.automaticLimit() : Conditions.LARGE);
            int cap = auto ? plan.grantMiB : Conditions.LARGE;
            String allowance = memory(cap) + " for the worker and up to " + team(threads);
            new AlertDialog.Builder(this).setTitle("Allow a full k28 member?")
                .setMessage(allowance + ". At strength 2 this uses " + passes(plan) + ". " +
                    "Start with " + conditions.requiredRam(conditions.startBudget(cap, auto)) +
                    " free, including room for Android. Each member sends over 1 GB. " +
                    "Android can stop memory-heavy apps. Try 512 MiB first.")
                .setNegativeButton("Cancel", null)
                .setPositiveButton("Allow this session", (d, w) -> {
                    if (visible && worker == null) select(cap, threads, auto);
                }).show();
        } catch (IOException ex) {
            failure = ex.getMessage();
            refresh();
        }
    }

    private int threadLimit() {
        return Math.min(approvedThreads, conditions.threads(adaptive));
    }

    private String lendingHold() {
        if (approvedMiB == Conditions.SMALL) {
            footnote.setText(team(threadLimit()) + ". Small test members and encoding work. No plot files saved here.");
        } else {
            try {
                int limit = adaptive ? Math.min(approvedMiB, conditions.automaticLimit()) : approvedMiB;
                Worker.Plan plan = Worker.forecast(broker, threadLimit(), limit);
                if (plan.minimumMiB > approvedMiB) return "Choose Auto k28 again to review the updated memory requirement.";
                budget = adaptive ? plan.grantMiB : approvedMiB;
                footnote.setText(memory(budget) + " cap · " + team(plan.threads) +
                    ". At k28 strength 2, expect " + passes(plan) + ". Each member sends over 1 GB.");
            } catch (IOException ex) {
                return ex.getMessage();
            }
        }
        return conditions.hold(conditions.startBudget(budget, adaptive), true);
    }

    private void confirmForget() {
        new AlertDialog.Builder(this).setTitle("Forget this pool?")
            .setMessage("Remove this app’s local pairing. You’ll need approval to join again. The computer keeps its plots and member list.")
            .setNegativeButton("Cancel", null).setPositiveButton("Forget", (d, w) -> {
                if (worker != null) return;
                var folder = new File(directory).toPath().getParent();
                try {
                    if (Files.exists(folder)) {
                        try (var entries = Files.walk(folder)) {
                            for (var file : entries.sorted(Comparator.reverseOrder()).toArray(java.nio.file.Path[]::new))
                                Files.delete(file);
                        }
                    }
                    // A new pool can reuse the same address after a lab restart.
                    linkedAddress = null;
                    linkedPool = "";
                    vpn.setChecked(false);
                    idle(null);
                } catch (IOException e) { idle("Couldn’t clear the pairing. Clear this app’s storage in Android settings."); }
            }).show();
    }

    private void status(String label, String title, String description, int color) {
        state.setText(label);
        state.setTextColor(color);
        if (!headline.getText().toString().equals(title)) headline.setText(title);
        summary.setText(description);
    }

    // Keep the route with the membership. Existing LAN pairings retain
    // their original directory. Forget removes both within session/.
    private String poolDirectory(boolean privateVpn) {
        return new File(getNoBackupFilesDir(), privateVpn ? "session/vpn" : "session/pool").getPath();
    }

    private void idle(String message) {
        getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON | WindowManager.LayoutParams.FLAG_SECURE);
        identity = null;
        corrupt = false;
        try {
            directory = poolDirectory(false);
            String saved = Worker.saved(directory);
            boolean privateVpn = saved == null;
            if (privateVpn) {
                directory = poolDirectory(true);
                saved = Worker.saved(directory);
            }
            if (saved != null) {
                String[] parts = saved.split(" ", 3);
                broker = parts[0];
                identity = parts[1];
                workerName = parts[2];
                vpn.setChecked(privateVpn);
                address.setText(broker);
            }
        } catch (IOException ex) { corrupt = true; }
        boolean paired = identity != null;
        failure = message;
        state.setTextColor(MINT);
        elapsed.setText("");
        route.update(false, false);
        poolId.setText(paired ? "POOL " + identity.substring(0, 12) + "   ·   " +
            (vpn.isChecked() ? "VPN " : "") + broker : "");
        poolId.setVisibility(paired ? View.VISIBLE : View.GONE);
        connect.setVisibility(!paired && !corrupt ? View.VISIBLE : View.GONE);
        forget.setVisibility(paired ? View.VISIBLE : View.GONE);
        approval.setVisibility(View.GONE);
        request.setText("");
        choices.setVisibility(paired ? View.VISIBLE : View.GONE);
        metrics.setVisibility(View.GONE);
        watch.setVisibility(paired ? View.VISIBLE : View.GONE);
        main.setText(corrupt ? "Reset pairing" : paired ? "Start lending" : "Pair phone");
        main.setEnabled(true);
        style(main, MINT, INK);
        showIdleStatus();
        select(Conditions.SMALL, 2, false);
        scroll.scrollTo(0, 0);
    }

    private void showIdleStatus() {
        if (corrupt) status("CHECK SETUP", "Pairing unreadable", "Reset the local pairing and ask your computer for a new one.", AMBER);
        else if (identity != null) status("PAIRED", "Ready when you are", "Watch the pool or lend this phone’s CPU while the app is open.", MINT);
        else status("GET STARTED", "Join your farm", "Pair with the computer running xchplot2. You decide when this phone works.", MINT);
    }

    private void begin(Worker.Mode mode) {
        if (worker != null || !visible) return;
        boolean privateVpn = vpn.isChecked();
        if (mode == Worker.Mode.PAIR) {
            directory = poolDirectory(privateVpn);
            broker = BrokerRoute.address(address.getText().toString().trim(), privateVpn);
            if (broker == null) {
                address.setError(privateVpn ? "Enter the broker’s private VPN IPv4 address and port." :
                    "Enter a LAN IPv4 address and port. For Tailscale, choose Use private VPN.");
                return;
            }
        }
        conditions.read();
        String problem = conditions.networkIssue(broker, privateVpn);
        if (problem != null) {
            if (mode == Worker.Mode.PAIR && conditions.networkIssue(null, privateVpn) == null)
                address.setError(problem);
            refresh();
            return;
        }
        if (mode == Worker.Mode.LEND && lendingHold() != null) { refresh(); return; }
        getSystemService(InputMethodManager.class).hideSoftInputFromWindow(address.getWindowToken(), 0);
        address.clearFocus();
        failure = null;
        activeNetwork = conditions.route;
        String expectedPool = broker.equals(linkedAddress) ? linkedPool : "";
        worker = new Worker(this, mode, conditions.session(broker, privateVpn), directory, broker,
            expectedPool, threadLimit(), budget, conditions.available);
        expiry = worker.started + SESSION_MS;
        failedTasks = sentAtFailure = 0;
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        for (View v : new View[]{choices, connect, watch, forget, approval}) v.setVisibility(View.GONE);
        boolean pairing = mode == Worker.Mode.PAIR;
        metrics.setVisibility(pairing ? View.GONE : View.VISIBLE);
        for (int i = 0; i < 3; i++) {
            readings[i].setText("—");
            names[i].setText("");
        }
        main.setText(pairing ? "Cancel pairing" : mode == Worker.Mode.LEND ? "Stop lending" : "Stop watching");
        main.setEnabled(true);
        main.setAlpha(1f);
        style(main, pairing ? SURFACE : ORANGE, pairing ? TEXT : INK);
        status("CONNECTING", pairing ? "Finding your pool" : "Checking the link", "Connecting to " + broker + "…", AMBER);
        poolId.setVisibility(View.VISIBLE);
        if (pairing) poolId.setText("BROKER   " + broker);
        else if (mode == Worker.Mode.LEND) poolId.setText("WORKER " + workerName + "   ·   POOL " + identity.substring(0, 12));
        scroll.scrollTo(0, 0);
        refresh();
        new Thread(worker, "xchplot2 session").start();
    }

    private void stop(String reason) {
        if (worker == null || worker.stopReason != null) return;
        worker.stopReason = reason;
        main.setText("Stopping…");
        main.setEnabled(false);
        getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        info.setText(reason.isEmpty() ? "Finishing the current operation…" : reason);
    }

    private void refresh() {
        ui.removeCallbacks(tick);
        if (!visible) return;
        conditions.read();
        health[0].setText(conditions.pluggedIn ? "Plugged in" : "Battery");
        health[1].setText(conditions.thermalState());
        health[2].setText(conditions.freeRam());
        hardware.setText(conditions.hardware());
        String hint = "Use a trusted network. Your farm keys and drives stay on the computer.";
        boolean warn = false;
        if (worker != null) {
            long left = Math.max(0, (expiry - SystemClock.elapsedRealtime() + 999) / 1000);
            elapsed.setText(String.format(Locale.US, "%02d:%02d LEFT", left / 60, left % 60));
            if (left == 0) stop("Session ended. Start again when convenient.");
            String problem = conditions.networkIssue(broker, vpn.isChecked());
            if (problem != null) stop(problem);
            else if (!conditions.route.equals(activeNetwork))
                stop("The network changed. Check the computer’s address and try again.");
            if (worker.mode == Worker.Mode.LEND) {
                String hold = conditions.hold(budget, false);
                if (hold != null) stop(hold);
                worker.freeBytes = conditions.available;
                worker.liveThreads = Math.min(worker.threads, threadLimit());
                hint = team(worker.liveThreads) + " offered · " + memory(worker.budget) +
                    " cap\nLeaving the app or unplugging stops lending.";
            } else if (worker.mode == Worker.Mode.WATCH) {
                hint = "Pool totals since broker startup. A delivery counts when the controller accepts it. Check the computer for file verification.";
            } else hint = "Approve only the request that matches this screen. Keep the app open.";
            if (worker.stopReason != null) hint = worker.stopReason.isEmpty() ?
                "Finishing the current operation…" : worker.stopReason;
        } else {
            String problem = corrupt ? null : conditions.networkIssue(identity == null ? null : broker, vpn.isChecked());
            String hold = identity == null ? null : lendingHold();
            large.setEnabled(conditions.cores > 0);
            automatic.setEnabled(conditions.cores > 0);
            watch.setEnabled(problem == null);
            watch.setAlpha(problem == null ? 1f : 0.55f);
            main.setEnabled(problem == null && hold == null);
            main.setAlpha(main.isEnabled() ? 1f : 0.55f);
            if (problem != null) {
                status("CHECK NETWORK", vpn.isChecked() ? "Check your VPN" : "Local link needed", problem, AMBER);
                hint = "This screen updates when the connection changes.";
                if (problem.equals(failure)) failure = null;
            } else if (hold != null) {
                status("LENDING PAUSED", "Before you lend", hold, AMBER);
                hint = "You can still watch the pool without lending.";
                if (hold.equals(failure)) failure = null;
            } else {
                showIdleStatus();
                if (identity != null) hint = "One foreground session lasts up to 15 minutes. You can stop at any time.";
            }
            if (failure != null) { hint = failure; warn = true; }
        }
        info.setTextColor(warn ? AMBER : MUTED);
        info.setText(hint);
        ui.postDelayed(tick, worker != null ? 650 : 2000);
    }

    @Override public void onApproval(String pool, String challenge, boolean code, long seconds) {
        expiry = SystemClock.elapsedRealtime() + seconds * 1000;
        poolId.setText("POOL " + pool.substring(0, 12) + "   ·   " + broker);
        approval.setVisibility(View.VISIBLE);
        if (code) getWindow().addFlags(WindowManager.LayoutParams.FLAG_SECURE);
        requestLabel.setText(code ? "ONE-TIME CODE" : "REQUEST ID");
        request.setText(challenge);
        status("PAIRING", "Check the computer", code ?
            "Enter this code in the broker’s approval screen." :
            "Match the request ID on the computer and choose Approve.", AMBER);
        refresh();
    }

    private String volume(long bytes) {
        if (bytes < 0) return "—";
        if (bytes < 1024 * 1024) return String.format(Locale.US, "%.0f KiB", bytes / 1024.0);
        if (bytes >= 1000 * 1024 * 1024) return String.format(Locale.US, "%.2f GiB", bytes / (1024.0 * 1024 * 1024));
        return String.format(Locale.US, "%.1f MiB", bytes / (1024.0 * 1024));
    }

    private void metric(int i, String label, String value) {
        readings[i].setText(value);
        names[i].setText(label);
    }

    @Override public void onProgress(boolean connected, boolean accepting, long active, long encoding,
                                     long members, long chunks, long bytes, long failed) {
        boolean busy = active + encoding > 0;
        // Worker counters are cumulative. Keep a failure visible until a later delivery.
        long sent = members + chunks;
        if (failed != failedTasks) {
            failedTasks = failed;
            sentAtFailure = sent;
        }
        route.update(connected, busy);
        if (!connected) status("CONNECTING", "Waiting for the broker", "Keep this screen open while the phone registers.", AMBER);
        else if (busy) status("WORKING", active > 0 ? "Making a member" : "Encoding chunks",
            budget > Conditions.SMALL && active > 0 ?
                "A full member can take several minutes. Sent totals update after the transfer finishes." :
                "This phone is helping the plotter. It sends results directly to the computer.", MINT);
        else if (!accepting) status("WAITING", "On hold", "The pool is connected. Work is paused until resources return.", AMBER);
        else if (failed != 0 && sent == sentAtFailure) status("CHECK JOB", "A task stopped", "Check the computer for the retry or error. This worker is still connected.", AMBER);
        else if (sent > 0) status("CONNECTED", "Work delivered", "More work may arrive. For a test, keep lending until the computer verifies the file.", MINT);
        else status("CONNECTED", "Ready for work", "Keep the app open. Choose Run k18 check on the test computer or wait for your running fill to assign work.", MINT);
        metric(0, members == 1 ? "MEMBER" : "MEMBERS", Long.toString(members));
        metric(1, chunks == 1 ? "CHUNK" : "CHUNKS", Long.toString(chunks));
        metric(2, "SENT", volume(bytes));
    }

    @Override public void onPool(long workers, long active, long queued, long members, long chunks, long bytes) {
        route.update(true, active > 0);
        String delivery = members < 0 ? "Delivery totals unavailable." :
            members + (members == 1 ? " member and " : " members and ") +
            chunks + (chunks == 1 ? " chunk accepted, " : " chunks accepted, ") + volume(bytes) + " received.";
        status("WATCHING", active > 0 ? "Pool at work" : queued > 0 ? "Work queued" : "Pool is idle",
            delivery + " This phone is watching only.", MINT);
        metric(0, workers == 1 ? "WORKER" : "WORKERS", Long.toString(workers));
        metric(1, "ACTIVE", Long.toString(active));
        metric(2, "QUEUED", Long.toString(queued));
    }

    @Override public void onFinish(Worker finished, String error) {
        if (worker != finished) return;
        worker = null;
        if (isDestroyed()) return;
        String message = finished.stopReason;
        if (message == null && error != null) {
            String lower = error.toLowerCase(Locale.ROOT);
            if (lower.contains("network") || lower.contains("connect") || lower.contains("timed out"))
                message = "Couldn’t reach " + broker + ". Check the broker, Wi-Fi and the computer’s firewall. " + error;
            else if (lower.contains("invitation")) message = "This pool requires an invitation file. This phone supports approval and code pairing.";
            else if (lower.contains("certificate") || lower.contains("revoked"))
                message = "Membership unavailable. Check the pool on the computer before pairing again. " + error;
            else message = error;
        }
        idle(message != null && !message.isEmpty() ? message : null);
        String link = pendingLink;
        pendingLink = null;
        if (link != null && !corrupt) applyPairingLink(link);
    }
}
