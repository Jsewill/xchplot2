package org.xchplot2.switchboard;

import android.os.Handler;
import android.os.Looper;
import android.os.Process;
import android.os.SystemClock;

import java.io.IOException;

// A session owns exactly one background call. Its UI can withdraw admission
// without blocking the main thread on socket or CPU cleanup.
final class Worker implements Runnable {
    static { System.loadLibrary("switchboard"); }

    enum Mode { PAIR, WATCH, LEND }

    interface Listener {
        void onApproval(String pool, String challenge, boolean code, long seconds);
        void onProgress(boolean connected, boolean accepting, long active, long encoding,
                        long members, long chunks, long bytes, long failed);
        void onPool(long workers, long active, long queued, long members, long chunks, long bytes);
        void onFinish(Worker worker, String error);
    }

    static final class Plan {
        final int minimumMiB, grantMiB, threads, passes;

        Plan(int minimumMiB, int grantMiB, int threads, int passes) {
            this.minimumMiB = minimumMiB;
            this.grantMiB = grantMiB;
            this.threads = threads;
            this.passes = passes;
        }
    }

    static native int usableCpus();
    static native Plan forecast(String address, int threads, int budgetMiB) throws IOException;
    static native String saved(String directory) throws IOException;
    private native void pair(String directory, String address, String expectedPool) throws IOException;
    private native void watch(String directory) throws IOException;
    private native void lend(String directory, int threads, int budgetMiB) throws IOException;

    private final Handler ui = new Handler(Looper.getMainLooper());
    // Process binding also covers the native worker's service threads.
    // A recreated activity must wait for its predecessor to release it.
    private static final Object binding = new Object();
    private final PoolNetwork network;
    private final Listener listener;
    private final String directory, address, expectedPool;
    final int threads, budget;
    volatile int liveThreads;
    final Mode mode;
    final long started = SystemClock.elapsedRealtime();
    volatile long freeBytes;
    volatile String stopReason;

    Worker(Listener listener, Mode mode, PoolNetwork network, String directory, String address, String expectedPool,
           int threads, int budget, long freeBytes) {
        this.listener = listener;
        this.mode = mode;
        this.network = network;
        this.directory = directory;
        this.address = address;
        this.expectedPool = expectedPool;
        this.threads = threads;
        this.budget = budget;
        this.liveThreads = threads;
        this.freeBytes = freeBytes;
    }

    @Override public void run() {
        Process.setThreadPriority(Process.THREAD_PRIORITY_BACKGROUND);
        synchronized (binding) {
            try (network) {
                if (stopReason == null) {
                    network.open();
                    switch (mode) {
                        case PAIR: pair(directory, address, expectedPool); break;
                        case LEND: lend(directory, threads, budget); break;
                        case WATCH: watch(directory); break;
                    }
                }
                ui.post(() -> listener.onFinish(this, network.failure));
            } catch (IOException | SecurityException e) {
                ui.post(() -> listener.onFinish(this, network.failure != null ? network.failure : e.getMessage()));
            }
        }
    }

    // The following callbacks are invoked by native/worker.cpp.
    private boolean accepts(String source) { return stopReason == null && network.accepts(source); }

    private int cpuLimit() { return liveThreads; }

    private long headroom() {
        if (stopReason != null || network.failure != null) return 0;
        return mode == Mode.LEND ? freeBytes : 1;
    }

    private void approval(String pool, String challenge, boolean code, long seconds) {
        ui.post(() -> {
            if (stopReason == null) listener.onApproval(pool, challenge, code, seconds);
        });
    }

    private void progress(boolean connected, boolean accepting, long active, long encoding,
                          long members, long chunks, long bytes, long failed) {
        ui.post(() -> {
            if (stopReason == null)
                listener.onProgress(connected, accepting, active, encoding, members, chunks, bytes, failed);
        });
    }

    private void pool(long workers, long active, long queued, long members, long chunks, long bytes) {
        ui.post(() -> {
            if (stopReason == null) listener.onPool(workers, active, queued, members, chunks, bytes);
        });
    }
}
