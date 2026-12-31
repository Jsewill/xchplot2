// One engine serves all spilled tables in a pipeline. Two shared 32 MiB
// windows let device copies overlap file I/O without pinning more memory
// for each table. A table owns its TempFile and tracks its written ranges.
// The engine owns both windows, their tickets and the worker threads.

#pragma once

#include "host/PlotRuntimeOptions.hpp"
#include "gpu/SpillTileReader.hpp"
#include "host/SpillCoverage.hpp"
#include "host/TempFile.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace pos2gpu {

// CUDA and SYCL provide pinned staging and synchronous transfers. A copy
// must finish before the caller hands the window to a worker or consumer.
struct SpillHostOps {
    virtual ~SpillHostOps() = default;

    // Host-visible staging window, `bytes` long. Pinned in the real
    // implementation; the name is for the allocation-tracking stats.
    virtual void* alloc_staging(std::size_t bytes, char const* what) = 0;
    virtual void  free_staging(void* p, bool partial) noexcept = 0;

    // Blocking copy between a device allocation and a staging window, either
    // direction. Both pointers are readable/writable by the implementation.
    virtual void  copy_blocking(void* dst, void const* src, std::size_t bytes) = 0;
};

struct SpillEngine {
    static constexpr uint64_t kStageBytes = 32ULL << 20;
    // The streaming partition can need a u64 tile and a u32 tile together.
    // Split each I/O across workers instead of pinning more windows.
    static constexpr int      kNumWindows = 2;

    // A full window at the default two workers uses two 16 MiB slices.
    // Avoid splitting small tails just to wake more threads.
    static constexpr size_t   kPartBytes = 4ull << 20;

    SpillHostOps*     ops = nullptr;
    uint8_t*          win[kNumWindows] = {};   // byte windows; typed by SpillBuffer

    enum class Op { Write, Read };
    // Disjoint slices of the same window and file share a completion ticket.
    struct Part { Op op; int slot; pos2gpu::TempFile* file;
                  uint64_t file_off; size_t win_off; size_t bytes; };

    std::vector<std::thread> io_threads;
    std::mutex              mtx;
    std::condition_variable cv_work;                 // workers wait for parts
    std::condition_variable cv_done;                 // producers wait for completion
    // One operation owns each staging window until all its parts finish.
    // Reserve the whole FIFO up front: running out of memory between parts
    // must never strand a ticket or leave a worker holding a closed file.
    static constexpr size_t kQueueSize = kNumWindows * ((kStageBytes + kPartBytes - 1) / kPartBytes);
    Part                    parts[kQueueSize];
    size_t                  head = 0, queued = 0;
    bool                    stopping = false;
    // Wall time with at least one scratch operation running, counting overlap once.
    unsigned                active_io = 0;
    std::chrono::steady_clock::time_point busy_since{};
    double                  busy_seconds = 0;
    unsigned                parts_left[kNumWindows] = {};
    uint64_t                next_ticket = 0;
    // Assignment invalidates the previous contents immediately. A new read
    // may already be overwriting the window before its last part finishes.
    uint64_t                slot_ticket[kNumWindows] = {};
    uint64_t                pending_ticket[kNumWindows]  = {};
    int                     write_slot = 0;          // ping-pong cursor for writes (SHARED across tables)
    std::exception_ptr      io_error;                // first worker error, re-raised on wait/drain
    bool                    overlap = true;          // the fixture can exercise synchronous I/O
    // Tests can serialize and round-trip writes or stretch I/O to expose races.
    bool                    verify  = false;
    uint64_t                verified_chunks = 0;
    unsigned                io_delay_us = 0;
    uint64_t                blocked_ns = 0;          // wall the main thread spent stalled on disk I/O (this plot)
    // Count completed I/O, including rewrites by the in-place sorts.
    std::atomic<uint64_t>   bytes_written{0};
    std::atomic<uint64_t>   bytes_read{0};
    bool                    quiet   = false;
    int                     num_io_threads;

    SpillEngine(SpillHostOps& ops_, bool quiet_)
        : ops(&ops_), quiet(quiet_), num_io_threads(pos2gpu::plot_runtime_options().spill_io_threads)
    {
        if (num_io_threads < 1) throw std::invalid_argument("SpillEngine needs at least one I/O thread");
        io_threads.reserve(num_io_threads);
        try {
            for (auto& window : win)
                window = static_cast<uint8_t*>(
                    ops->alloc_staging(kStageBytes, "h_spill_stage_window"));
            for (int i = 0; i < num_io_threads; ++i)
                io_threads.emplace_back([this] { worker_loop(); });
        } catch (...) {
            stop(true);
            throw;
        }
    }

    ~SpillEngine() {
        try { drain(); } catch (...) { /* destructor: swallow late I/O errors */ }
        stop(false);
        if (!quiet) {
            double const gib = 1.0 / (1024.0 * 1024.0 * 1024.0);
            uint64_t const w = bytes_written.load(std::memory_order_relaxed);
            uint64_t const r = bytes_read.load(std::memory_order_relaxed);
            std::fprintf(stderr,
                "[spill] this plot: %.2f GiB temp-dir traffic (%.2f W / %.2f R), "
                "pipeline stalled %.2f s on disk I/O (overlap=%s)\n",
                double(w + r) * gib, double(w) * gib, double(r) * gib,
                blocked_ns / 1e9, overlap ? "on" : "off");
        }
        if (verify)
            std::fprintf(stderr,
                "[spill] verify: %llu chunks round-tripped clean\n",
                (unsigned long long)verified_chunks);
    }

    SpillEngine(SpillEngine const&)            = delete;
    SpillEngine& operator=(SpillEngine const&) = delete;

private:
    void stop(bool partial) {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stopping = true;
        }
        cv_work.notify_all();
        for (auto& t : io_threads) t.join();
        for (auto* window : win)
            if (window) ops->free_staging(window, partial);
    }

public:
    // ---- completion bookkeeping (call with `mtx` held) ----

    bool is_done_locked(uint64_t ticket) const {
        for (int i = 0; i < kNumWindows; ++i)
            if (slot_ticket[i] == ticket && parts_left[i]) return false;
        return ticket <= next_ticket;
    }

    // A later ticket can finish first. The earliest outstanding ticket
    // determines whether every job through the requested barrier landed.
    bool drained_locked(uint64_t target) const {
        for (int i = 0; i < kNumWindows; ++i)
            if (slot_ticket[i] <= target && parts_left[i]) return false;
        return true;
    }

    // ---- background workers ----
    void worker_loop() {
        for (;;) {
            Part p;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_work.wait(lk, [this] { return stopping || queued; });
                if (!queued) return;
                p = parts[head];
                head = (head + 1) % kQueueSize;
                --queued;
                if (!active_io++) busy_since = std::chrono::steady_clock::now();
            }
            if (io_delay_us)   // debug race amplification; see io_delay_us
                std::this_thread::sleep_for(std::chrono::microseconds(io_delay_us));
            try {
                if (p.op == Op::Write) {
                    p.file->pwrite_at(p.file_off, win[p.slot] + p.win_off, p.bytes);
                    bytes_written.fetch_add(p.bytes, std::memory_order_relaxed);
                } else {
                    p.file->pread_at (p.file_off, win[p.slot] + p.win_off, p.bytes);
                    bytes_read.fetch_add(p.bytes, std::memory_order_relaxed);
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(mtx);
                if (!io_error) io_error = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lk(mtx);
                if (!--active_io)
                    busy_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - busy_since).count();
                // Even a failed part must release the window.
                if (!--parts_left[p.slot]) cv_done.notify_all();
            }
        }
    }

    // The caller must have finished copying to or from this window.
    // All parts must land before the ticket completes, including on error.
    uint64_t enqueue(Op op, int slot, pos2gpu::TempFile* file,
                     uint64_t off_bytes, size_t bytes) {
        if (slot < 0 || slot >= kNumWindows || bytes > kStageBytes || off_bytes > INT64_MAX - bytes)
            throw std::out_of_range("SpillEngine operation exceeds its staging window or file offset");
        std::unique_lock<std::mutex> lk(mtx);
        cv_done.wait(lk, [&] { return !parts_left[slot]; });
        rethrow_locked();
        size_t const per = std::max<size_t>(kPartBytes, (bytes + num_io_threads - 1) / num_io_threads);
        // Keep a zero-byte job observable as one completed operation.
        size_t off = 0;
        do {
            parts[(head + queued) % kQueueSize] =
                {op, slot, file, off_bytes + off, off, std::min(per, bytes - off)};
            ++queued;
            ++parts_left[slot];
            off += per;
        } while (off < bytes);
        slot_ticket[slot] = ++next_ticket;
        if (parts_left[slot] == 1) cv_work.notify_one();
        else cv_work.notify_all();
        return next_ticket;
    }

    void rethrow_locked() {
        if (!io_error) return;
        try { std::rethrow_exception(io_error); }
        catch (std::exception const& error) {
            throw std::runtime_error(std::string("SpillEngine I/O error: ") + error.what());
        }
    }

    // Direct copies can change the bytes even if the copy fails before
    // enqueue. Retire the previous read before handing the window out.
    void wait_slot(int slot, bool overwrite = false) {
        auto const t0 = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> lk(mtx);
        cv_done.wait(lk, [&] { return !parts_left[slot]; });
        blocked_ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                          std::chrono::steady_clock::now() - t0).count();
        rethrow_locked();
        if (overwrite) slot_ticket[slot] = 0;
    }

    // Block until the SPECIFIC job `ticket` has completed, and verify that
    // window `slot` still holds ITS bytes rather than a later job's. Use
    // this, not wait_slot, whenever the point of the wait is to consume
    // what a particular read produced.
    void wait_ticket(int slot, uint64_t ticket, char const* what) {
        auto const t0 = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> lk(mtx);
        if (!ticket || ticket > next_ticket)
            throw std::logic_error("SpillEngine read has no matching request");
        cv_done.wait(lk, [this, ticket] { return is_done_locked(ticket); });
        blocked_ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                          std::chrono::steady_clock::now() - t0).count();
        rethrow_locked();
        if (slot_ticket[slot] == ticket) return;
        if (!slot_ticket[slot])
            throw std::runtime_error(std::string("SpillEngine::") + what +
                ": a staging copy replaced the requested read");
        throw std::runtime_error(
            std::string("SpillEngine::") + what + ": staging window " +
            std::to_string(slot) + " was refilled before its contents were "
            "consumed — waited for job " + std::to_string(ticket) +
            " but the window now holds job " + std::to_string(slot_ticket[slot]) +
            ". Reading it would substitute one chunk's bytes for another's and "
            "silently corrupt the plot; failing loudly instead.");
    }

    // Block until every operation enqueued through this point has completed.
    void drain(bool overwrite_first = false) {
        auto const t0 = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> lk(mtx);
        uint64_t const target = next_ticket;
        cv_done.wait(lk, [this, target] { return drained_locked(target); });
        blocked_ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                          std::chrono::steady_clock::now() - t0).count();
        rethrow_locked();
        if (overwrite_first) slot_ticket[0] = 0;
    }

    // File mappings stay CPU-only. Registering their pages for a device copy
    // can stall in filesystem writeback (Level Zero on Btrfs). Reuse an idle
    // staging window, so mapped tables add no pinned allocation of their own.
    void copy_to_mapped(void* mapped, void const* device, size_t bytes) {
        drain(/*overwrite_first=*/bytes != 0);
        auto* dst = static_cast<uint8_t*>(mapped);
        auto const* src = static_cast<uint8_t const*>(device);
        for (size_t done = 0; done < bytes; ) {
            size_t const n = std::min<size_t>(kStageBytes, bytes - done);
            ops->copy_blocking(win[0], src + done, n);
            std::memcpy(dst + done, win[0], n);
            done += n;
        }
    }

    void copy_from_mapped(void* device, void const* mapped, size_t bytes) {
        drain(/*overwrite_first=*/bytes != 0);
        auto* dst = static_cast<uint8_t*>(device);
        auto const* src = static_cast<uint8_t const*>(mapped);
        for (size_t done = 0; done < bytes; ) {
            size_t const n = std::min<size_t>(kStageBytes, bytes - done);
            std::memcpy(win[0], src + done, n);
            ops->copy_blocking(dst + done, win[0], n);
            done += n;
        }
    }
};

// Each buffer borrows the engine, which must outlive it.
struct SpillBuffer {
    SpillEngine*      eng  = nullptr;
    pos2gpu::TempFile file;                          // mkstemp+unlink; honors --temp-dir
    size_t const      elem;                           // element width in bytes
    uint64_t const    capacity;                       // reserved entries

    // `max_entries` is the table's full capacity, not the count it will end
    // up holding — the file is reserved for the worst case so a disk that
    // cannot hold this table says so HERE, at setup, rather than on a pwrite
    // somewhere inside T2 with the batch already running. See
    // TempFile::preallocate.
    SpillBuffer(SpillEngine& e, size_t elem_bytes, uint64_t max_entries)
        : eng(&e), elem(elem_bytes), capacity(max_entries)
    {
        if (!elem || elem > SpillEngine::kStageBytes)
            throw std::invalid_argument("Spill entry must fit in a staging window");
        if (capacity > uint64_t(INT64_MAX) / elem)
            throw std::overflow_error("Spill table exceeds the file offset range");
        file.preallocate(capacity * elem);
    }
    SpillBuffer(SpillBuffer const&)            = delete;
    SpillBuffer& operator=(SpillBuffer const&) = delete;

    // Queued operations hold a pointer to file. Wait for deferred writes
    // before destroying it, including when unwinding a failed plot.
    ~SpillBuffer() {
        if (!eng) return;
        try { eng->drain(); } catch (...) { /* dtor: late I/O errors are lost */ }
    }

    // Which byte ranges of `file` have been written. See SpillCoverage.hpp for
    // why a read of an unwritten range is the dangerous case (sparse hole ->
    // zeros -> silently short plot, not an error).
    pos2gpu::SpillCoverage coverage;

    void note_written(uint64_t off, uint64_t len) { coverage.note_written(off, len); }

    // Throws unless [off, off+len) is fully covered by prior writes.
    void require_written(uint64_t off, uint64_t len, char const* what) const {
        if (off > capacity * elem || len > capacity * elem - off)
            throw std::out_of_range("Spill read exceeds the reserved table size");
        if (coverage.covered(off, len)) return;
        throw std::runtime_error(
            std::string("SpillBuffer::") + what + ": read of NEVER-WRITTEN range in " +
            file.path() + " — want [" + std::to_string(off) + ", " +
            std::to_string(off + len) + "), covered only to " +
            std::to_string(coverage.covered_to(off)) +
            ". A sparse-hole read returns zeros and would silently corrupt the "
            "plot; failing loudly instead.");
    }

    // Entries that fit one window, and the tile count for the streaming-
    // partition read so each tile fits a window (see SpillTileReader).
    uint64_t win_entries() const { return SpillEngine::kStageBytes / elem; }
    uint64_t tile_count_for(uint64_t count) const {
        uint64_t const we = win_entries();
        return count / we + (count % we != 0);
    }
    void drain() { eng->drain(); }

    // ---- WRITE: stage each chunk before the source can be reused ----
    void write_from_device(void const* d_src, uint64_t entry_off, uint64_t n) {
        write_staged(d_src, entry_off, n, [this](void* dst, void const* src, size_t bytes) {
            eng->ops->copy_blocking(dst, src, bytes);
        });
    }

    void write_from_host(void const* src, uint64_t entry_off, uint64_t n) {
        write_staged(src, entry_off, n, std::memcpy);
    }

private:
    // Validate in entries before either offset or length is converted to bytes.
    void check_range(uint64_t off, uint64_t count) const {
        if (off > capacity || count > capacity - off)
            throw std::out_of_range("Spill operation exceeds the reserved table size");
    }

    template<class Copy>
    void write_staged(void const* source, uint64_t entry_off, uint64_t n, Copy copy) {
        if (n == 0) return;
        check_range(entry_off, n);
        auto const* src = static_cast<uint8_t const*>(source);
        uint64_t const nb  = n * elem;
        uint64_t const base = entry_off * elem;
        for (uint64_t done = 0; done < nb; ) {
            uint64_t const c    = std::min<uint64_t>(SpillEngine::kStageBytes, nb - done);
            int const      slot = eng->write_slot;
            eng->wait_slot(slot, /*overwrite=*/true);
            copy(eng->win[slot], src + done, c);
            eng->enqueue(SpillEngine::Op::Write, slot, &file, base + done, c);  // async pwrite
            note_written(base + done, c);
            if (!eng->overlap) eng->wait_slot(slot);                    // A/B measure: block on the pwrite
            if (eng->verify) verify_chunk(slot, base + done, c);        // debug: round-trip check
            eng->write_slot ^= 1;
            done += c;
        }
    }

public:
    // In verification tests, confirm the chunk just written to
    // `off_bytes` reads back byte-identical. win[slot] still holds the source
    // bytes, so pread the range into the other window and memcmp the two.
    // Serialising by construction — the point is a verdict, not throughput.
    void verify_chunk(int slot, uint64_t off_bytes, size_t bytes) {
        int const vslot = slot ^ 1;
        eng->wait_slot(slot);                       // the pwrite has landed
        eng->wait_slot(vslot);                      // the other window is idle
        eng->enqueue(SpillEngine::Op::Read, vslot, &file, off_bytes, bytes);
        eng->wait_slot(vslot);
        if (std::memcmp(eng->win[slot], eng->win[vslot], bytes) != 0) {
            auto const mismatch = std::mismatch(eng->win[slot], eng->win[slot] + bytes,
                                                eng->win[vslot]);
            auto const bad_offset = off_bytes + (mismatch.first - eng->win[slot]);
            uint8_t reread = 0;
            file.pread_at(bad_offset, &reread, 1);
            throw std::runtime_error(
                "SpillBuffer verify: readback mismatch in " + file.path() +
                " at byte offset " + std::to_string(bad_offset) +
                ": staging " + std::to_string(*mismatch.first) +
                ", readback " + std::to_string(*mismatch.second) +
                ", direct reread " + std::to_string(reread) +
                " (" + std::to_string(bytes) + " B) after " +
                std::to_string(eng->verified_chunks) + " good chunks");
        }
        ++eng->verified_chunks;
    }

    // ---- READ: disk -> device buffer, double-buffered ----
    void read_to_device(void* d_dst, uint64_t entry_off, uint64_t n) {
        if (n == 0) return;
        check_range(entry_off, n);
        uint8_t*       dst  = static_cast<uint8_t*>(d_dst);
        uint64_t const nb   = n * elem;
        uint64_t const base = entry_off * elem;
        eng->drain();                                                   // pending writes must land first
        require_written(base, nb, "read_to_device");
        if (!eng->overlap) {                                           // A/B measure: serial pread -> H2D
            for (uint64_t done = 0; done < nb; ) {
                uint64_t const c = std::min<uint64_t>(SpillEngine::kStageBytes, nb - done);
                uint64_t const t =
                    eng->enqueue(SpillEngine::Op::Read, 0, &file, base + done, c);
                eng->wait_ticket(0, t, "read_to_device");
                eng->ops->copy_blocking(dst + done, eng->win[0], c);
                done += c;
            }
            return;
        }
        // tk[slot] = the read whose bytes that window is holding for us.
        // Waiting on the ticket rather than the window is what makes a
        // double-submit an error instead of a wrong chunk (see wait_ticket).
        uint64_t tk[SpillEngine::kNumWindows] = {0, 0};
        int slot = 0;
        uint64_t const c0 = std::min<uint64_t>(SpillEngine::kStageBytes, nb);
        tk[slot] = eng->enqueue(SpillEngine::Op::Read, slot, &file, base, c0);
        for (uint64_t done = 0; done < nb; ) {
            uint64_t const c         = std::min<uint64_t>(SpillEngine::kStageBytes, nb - done);
            uint64_t const next_done = done + c;
            int const      next_slot = slot ^ 1;
            if (next_done < nb) {                                       // prefetch next chunk
                uint64_t const nc = std::min<uint64_t>(SpillEngine::kStageBytes, nb - next_done);
                tk[next_slot] = eng->enqueue(SpillEngine::Op::Read, next_slot, &file,
                                             base + next_done, nc);
            }
            eng->wait_ticket(slot, tk[slot], "read_to_device");         // this chunk's pread done
            eng->ops->copy_blocking(dst + done, eng->win[slot], c);     // H2D
            done = next_done;
            slot = next_slot;
        }
    }

    // C-callback view onto the shared engine for the streaming-partition
    // primitive (different TU). Only the u64 h_t1_meta table uses this,
    // so the windows are reinterpreted as u64. See gpu/SpillTileReader.hpp.
    static void thunk_submit(void* ctx, int slot, uint64_t off_bytes, uint64_t bytes) {
        auto* b = static_cast<SpillBuffer*>(ctx);
        b->require_written(off_bytes, bytes, "tile_reader");
        // Remember which job owns this window so thunk_wait can confirm the
        // partition consumes THAT tile and not a later prefetch.
        b->eng->pending_ticket[slot] =
            b->eng->enqueue(SpillEngine::Op::Read, slot, &b->file, off_bytes,
                            static_cast<size_t>(bytes));
    }
    static void thunk_wait(void* ctx, int slot) {
        auto* e = static_cast<SpillBuffer*>(ctx)->eng;
        e->wait_ticket(slot, e->pending_ticket[slot], "tile_reader");
    }
    SpillTileReader tile_reader() {
        // The partition is about to stream the table we just finished writing,
        // and thunk_submit (unlike read_to_device) has no drain of its own.
        // Land every deferred pwrite here so the contract belongs to the type
        // rather than to a drain the one call site remembers to make.
        eng->drain();
        SpillTileReader r;
        r.ctx         = this;
        r.win[0]      = reinterpret_cast<uint64_t*>(eng->win[0]);
        r.win[1]      = reinterpret_cast<uint64_t*>(eng->win[1]);
        r.win_entries = SpillEngine::kStageBytes / sizeof(uint64_t);
        r.overlap     = eng->overlap;
        r.submit      = &thunk_submit;
        r.wait        = &thunk_wait;
        return r;
    }
};

}  // namespace pos2gpu
