// Cancel.hpp — SIGINT/SIGTERM/SIGHUP handling for long-running batches.
//
// install_cancel_signal_handlers() installs handlers that set an
// async-signal-safe flag on first receipt and restore the default
// disposition on second receipt (so double-Ctrl-C kills hard).
//
// SIGHUP is included so SSH disconnect doesn't kill the process
// mid-CUDA-kernel — the cancel flag lets the batch drain cleanly.
//
// cancel_requested() is cheap enough to call from tight loops.

#pragma once
#include <stdexcept>

namespace pos2gpu {

// Install SIGINT + SIGTERM + SIGHUP handlers. Idempotent — safe to
// call more than once. First signal sets the cancel flag and prints
// a one-line notice via write(2) (async-signal-safe). Second signal
// of the same type re-raises with the default disposition,
// terminating the process.
void install_cancel_signal_handlers();

// True if a cancelling signal has been received since program start
// (or since reset_cancel_for_tests()).
bool cancel_requested() noexcept;

struct PlotInterrupted : std::runtime_error {
    PlotInterrupted() : std::runtime_error("plotting interrupted") {}
};

inline void check_plot_cancelled()
{
    if (cancel_requested()) throw PlotInterrupted{};
}

// Programmatic cancel — sets the same flag the signal handler does,
// without the user-facing "Press Ctrl-C again" message. Intended for
// in-process triggers like a worker hitting ENOSPC and wanting its
// peers to drain and stop instead of writing more plots that will
// also fail.
void request_cancel() noexcept;

// Testing hook — clear the flag. Not intended for production code.
void reset_cancel_for_tests() noexcept;

} // namespace pos2gpu
