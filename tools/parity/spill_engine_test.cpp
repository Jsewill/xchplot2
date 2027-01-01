// spill_engine_test — the host-RAM disk-offload I/O engine.
//
// SpillEngine is the code in this tree most able to produce a plot that is
// wrong but looks right. Everything it does is invisible: a wait that returns
// one job early hands back another chunk's bytes over a range SpillCoverage
// considers legitimately written, so there is no error, no short file, and no
// hash to compare against — just a farmable-looking .plot2 built on the wrong
// data. End-to-end parity cannot attribute that, and it only reproduces under
// a thread interleaving nobody controls.
//
// It shipped with no test at all because it lived in an anonymous namespace
// inside a 5000-line SYCL translation unit. The two allocations and one copy
// it needed from SYCL are now injected (SpillHostOps), so the protocol is
// reachable here with no GPU, no AdaptiveCpp and no driver.
//
#include "host/SpillEngine.hpp"
#include <utility>
#include "host/TempFile.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <fcntl.h>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

namespace {

int failures = 0;

void check(bool ok, char const* what)
{
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

// Stand-in for the SYCL side: staging windows are plain malloc, and the
// "device<->host" copy is memcpy. The engine cannot tell the difference —
// which is the point of the interface.
struct MemOps final : pos2gpu::SpillHostOps
{
    int live = 0, fail_after = -1;
    bool fail_copy = false;
    unsigned device_copies = 0;
    std::vector<void*> staging;

    void* alloc_staging(std::size_t bytes, char const*) override
    {
        if (live == fail_after) throw std::bad_alloc();
        void* p = std::malloc(bytes);
        if (!p) throw std::bad_alloc();
        ++live;
        staging.push_back(p);
        return p;
    }
    void free_staging(void* p, bool) noexcept override
    {
        if (!p) return;
        staging.erase(std::remove(staging.begin(), staging.end(), p), staging.end());
        std::free(p);
        --live;
    }
    void copy_blocking(void* dst, void const* src, std::size_t bytes) override
    {
        ++device_copies;
        if ((std::find(staging.begin(), staging.end(), dst) == staging.end() &&
             std::find(staging.begin(), staging.end(), src) == staging.end()) ||
            bytes > pos2gpu::SpillEngine::kStageBytes)
            throw std::runtime_error("device copy bypassed the staging window");
        std::memcpy(dst, src, bytes);
        if (fail_copy) throw std::runtime_error("simulated device copy failure");
    }
};

// Build an engine with a specific worker count. The count is read from the
// environment at construction, so it has to be set before the object exists.
struct EngineWithThreads
{
    MemOps ops;
    std::unique_ptr<pos2gpu::SpillEngine> eng;

    explicit EngineWithThreads(int threads)
    {
        auto& count = pos2gpu::plot_runtime_options().spill_io_threads;
        auto previous = std::exchange(count, unsigned(threads));
        eng = std::make_unique<pos2gpu::SpillEngine>(ops, true);
        count = previous;
    }
    pos2gpu::SpillEngine& operator*() { return *eng; }
};

std::vector<std::uint64_t> ramp(std::uint64_t n, std::uint64_t seed)
{
    std::vector<std::uint64_t> v(n);
    for (std::uint64_t i = 0; i < n; ++i) v[i] = (i * 0x9E3779B97F4A7C15ull) ^ seed;
    return v;
}

constexpr std::uint64_t kWin = pos2gpu::SpillEngine::kStageBytes;   // 32 MiB

}  // namespace

int main()
{
    using pos2gpu::SpillBuffer;
    using pos2gpu::SpillEngine;

    // ---------------------------------------------------------------
    // 1. Window 1 has already finished jobs 2 and 3 while window 0
    //    is still completing the last part of job 1.
    // ---------------------------------------------------------------
    {
        EngineWithThreads e(2);
        auto& eng = *e;
        std::lock_guard<std::mutex> lk(eng.mtx);   // the bookkeeping wants it held

        eng.slot_ticket[0] = 1;
        eng.parts_left[0] = 1;
        eng.slot_ticket[1] = eng.next_ticket = 3;
        check(!eng.is_done_locked(1),
              "a later ticket completing does NOT complete an earlier one");
        check(eng.is_done_locked(2), "ticket 2 reads done once it lands");
        check(eng.is_done_locked(3), "ticket 3 reads done once it lands");
        check(!eng.drained_locked(3), "a drain waits for the oldest unfinished operation");

        eng.parts_left[0] = 0;
        check(eng.drained_locked(3), "all three tickets have passed the barrier");
        check(eng.is_done_locked(1) && eng.is_done_locked(2) && eng.is_done_locked(3),
              "all three read done afterwards");
        check(!eng.is_done_locked(4), "an unissued ticket is not done");
        eng.slot_ticket[0] = ++eng.next_ticket;
        eng.parts_left[0] = 1;
        check(eng.drained_locked(3) && !eng.drained_locked(4), "a later submit does not extend a drain");
        eng.parts_left[0] = 0;
    }

    // ---------------------------------------------------------------
    // 2. Round-trip through disk, across worker counts.
    //
    // 1 is the old serial arm, 2 the shipping default, 8 forces the part
    // splitter to cut a 32 MiB chunk into eight 4 MiB pieces (kPartBytes),
    // which is the arithmetic the pool refactor introduced: each part carries
    // its own file offset AND its own window offset, and swapping the two
    // would still write the right number of bytes to the right file.
    // ---------------------------------------------------------------
    for (int threads : {1, 2, 8}) {
        EngineWithThreads e(threads);
        // 2.5 windows: two full chunks plus a partial tail, so the chunk loop,
        // the tail path and the part splitter all run.
        std::uint64_t const n   = (kWin * 5 / 2) / sizeof(std::uint64_t);
        auto const          src = ramp(n, 0xABCDEFull);
        std::vector<std::uint64_t> dst(n, 0);

        SpillBuffer buf(*e, sizeof(std::uint64_t), n);
        buf.write_from_device(src.data(), 0, n);
        buf.read_to_device(dst.data(), 0, n);

        std::string const label = "round-trip through disk (" +
                                  std::to_string(threads) + " io threads)";
        check(dst == src, label.c_str());

        // Read the file directly rather than through the same windows the
        // write used: if file_off and win_off were confused, a window-mediated
        // read would make the same mistake twice and still compare equal.
        std::vector<std::uint64_t> raw(n, 0);
        buf.drain();
        check(e.eng->bytes_read == n * sizeof(std::uint64_t) && e.eng->bytes_written == n * sizeof(std::uint64_t),
              "spill counters include all parts and the partial tail exactly once");
        buf.file.pread_at(0, raw.data(), n * sizeof(std::uint64_t));
        std::string const rlabel = "bytes on disk are in file order (" +
                                   std::to_string(threads) + " io threads)";
        check(raw == src, rlabel.c_str());
    }

    // ---------------------------------------------------------------
    // 3. Sub-range reads, and two tables sharing one engine.
    //
    // The shared ping-pong cursor and the shared ticket space are what make
    // "one engine, 64 MiB of staging, any number of spilled tables" work; a
    // window handed to table B while table A's pwrite is still reading it is
    // cross-table corruption.
    // ---------------------------------------------------------------
    {
        EngineWithThreads e(4);
        std::uint64_t const n = (kWin * 3 / 2) / sizeof(std::uint64_t);
        auto const a_src = ramp(n, 0x1111ull);
        auto const b_src = ramp(n, 0x2222ull);

        SpillBuffer a(*e, sizeof(std::uint64_t), n);
        SpillBuffer b(*e, sizeof(std::uint64_t), n);

        // Interleave so both tables have deferred writes in flight together.
        std::uint64_t const half = n / 2;
        auto const tail = n - 1024;
        a.write_from_device(a_src.data(), 0, half);
        auto const copies = e.ops.device_copies;
        b.write_from_host(b_src.data(), 0, tail);
        check(e.ops.device_copies == copies, "a multi-window host spill issued no device transfer");
        a.write_from_device(a_src.data() + half, half, n - half);
        b.write_from_host(b_src.data() + tail, tail, n - tail);

        std::vector<std::uint64_t> a_dst(n, 0), b_dst(n, 0);
        a.read_to_device(a_dst.data(), 0, n);
        b.read_to_device(b_dst.data(), 0, n);
        check(a_dst == a_src, "two tables on one engine: table A survives interleaving");
        check(b_dst == b_src, "two tables on one engine: table B survives interleaving");

        // Sub-range read: entry_off scales by elem, so an off-by-elem here
        // reads the right byte count from the wrong place.
        std::vector<std::uint64_t> mid(1024, 0);
        a.read_to_device(mid.data(), half, 1024);
        check(std::equal(mid.begin(), mid.end(), a_src.begin() + half),
              "a sub-range read lands at entry_off * elem");
    }

    // Mapped tables share the same windows, including a partial final chunk.
    // CPU edits must survive H2D, and an earlier deferred file write must
    // finish before a mapped transfer reuses its window.
    {
        EngineWithThreads e(2);
        std::size_t const bytes = kWin * 5 / 2 + 17;
        std::vector<std::uint8_t> src(bytes), dst(bytes, 0);
        for (std::size_t i = 0; i < bytes; ++i)
            src[i] = static_cast<std::uint8_t>((i * 37) ^ (i >> 12));
        pos2gpu::TempFile file;
        auto* mapped = static_cast<std::uint8_t*>(file.map(bytes));

        auto const pending = ramp(1024, 0x9876ull);
        SpillBuffer other(*e, sizeof(std::uint64_t), pending.size());
        e.eng->io_delay_us = 20000;
        other.write_from_device(pending.data(), 0, pending.size());
        e.eng->copy_to_mapped(mapped, src.data(), bytes);
        check(std::memcmp(mapped, src.data(), bytes) == 0,
              "device-to-mapped copy uses staging across full and partial windows");
        for (std::size_t i = 0; i < bytes; ++i) mapped[i] ^= 0x5a;
        e.eng->copy_from_mapped(dst.data(), mapped, bytes);
        for (auto& value : src) value ^= 0x5a;
        check(dst == src, "mapped CPU edits survive the staged device copy");

        std::vector<std::uint64_t> reread(pending.size());
        other.file.pread_at(0, reread.data(), reread.size() * sizeof(std::uint64_t));
        check(reread == pending, "mapped transfers preserve pending writes on shared windows");
        check(e.ops.live == SpillEngine::kNumWindows,
              "mapped transfers reuse the existing pinned windows");
    }

    // ---------------------------------------------------------------
    // 4. The read guard: a never-written range must throw, not return zeros.
    // ---------------------------------------------------------------
    {
        EngineWithThreads e(2);
        std::uint64_t const n = 4096;
        auto const src = ramp(n, 0x33ull);
        SpillBuffer buf(*e, sizeof(std::uint64_t), n * 2);
        buf.write_from_device(src.data(), 0, n);

        std::vector<std::uint64_t> dst(n, 0);
        bool threw = false;
        try { buf.read_to_device(dst.data(), n, n); }   // past the written range
        catch (std::exception const&) { threw = true; }
        check(threw, "reading a never-written range throws instead of returning zeros");

        constexpr std::uint64_t wrapped = UINT64_MAX / sizeof(std::uint64_t) + 1;
        bool invalid = false;
        try { buf.read_to_device(dst.data(), wrapped, 1); }
        catch (std::out_of_range const&) { invalid = true; }
        check(invalid, "a wrapped read offset cannot alias the first entry");
        invalid = false;
        try { buf.write_from_host(src.data(), n * 2, 1); }
        catch (std::out_of_range const&) { invalid = true; }
        check(invalid, "writes stop at the reserved entry count");
        invalid = false;
        try { SpillBuffer huge(*e, sizeof(std::uint64_t), wrapped); }
        catch (std::overflow_error const&) { invalid = true; }
        check(invalid, "a wrapped table reservation cannot become an empty file");
        for (std::uint64_t width : {std::uint64_t{0}, SpillEngine::kStageBytes + 1}) {
            invalid = false;
            try { SpillBuffer bad(*e, width, 1); }
            catch (std::invalid_argument const&) { invalid = true; }
            check(invalid, "entry width must allow progress in a staging window");
        }
        buf.read_to_device(nullptr, wrapped, 0);
        buf.write_from_host(nullptr, wrapped, 0);
        check(buf.tile_count_for(UINT64_MAX) == UINT64_MAX / buf.win_entries() + 1,
              "tile count rounds up without overflowing");
    }

    // ---------------------------------------------------------------
    // 5. wait_ticket catches a window refilled before it was consumed.
    //
    // A previous ticket must become unreadable the moment the second read
    // is submitted, even if its first I/O is still in flight.
    // ---------------------------------------------------------------
    {
        EngineWithThreads e(2);
        auto& eng = *e;
        std::uint64_t const n = (kWin * 2) / sizeof(std::uint64_t);
        auto const src = ramp(n, 0x44ull);
        SpillBuffer buf(*e, sizeof(std::uint64_t), n);
        buf.write_from_device(src.data(), 0, n);
        buf.drain();

        // Delay the refill to exercise the interval before its completion.
        std::uint64_t const t1 =
            eng.enqueue(SpillEngine::Op::Read, 0, &buf.file, 0, kWin);
        eng.wait_ticket(0, t1, "test");
        eng.io_delay_us = 20000;
        std::uint64_t const t2 =
            eng.enqueue(SpillEngine::Op::Read, 0, &buf.file, kWin, kWin);

        bool threw = false;
        try { eng.wait_ticket(0, t1, "test"); }
        catch (std::exception const&) { threw = true; }
        check(threw, "wait_ticket rejects a window refilled before it was consumed");

        bool ok_for_latest = true;
        try { eng.wait_ticket(0, t2, "test"); }
        catch (std::exception const&) { ok_for_latest = false; }
        check(ok_for_latest, "wait_ticket accepts the job the window actually holds");
        check(!std::memcmp(eng.win[0], src.data() + n / 2, kWin), "the latest read owns all window bytes");

        eng.enqueue(SpillEngine::Op::Read, 0, &buf.file, kWin, kWin);
        auto const last = eng.enqueue(SpillEngine::Op::Read, 0, &buf.file, 0, kWin);
        eng.wait_ticket(0, last, "test");
        check(!std::memcmp(eng.win[0], src.data(), kWin), "back-to-back reads serialize on one window");
        bool rejected = false;
        try { eng.wait_ticket(1, 0, "test"); }
        catch (std::logic_error const&) { rejected = true; }
        check(rejected, "waiting without submitting a read cannot return stale bytes");

        auto stale_after = [&](int slot, auto overwrite) {
            auto ticket = eng.enqueue(SpillEngine::Op::Read, slot, &buf.file, 0, sizeof(uint64_t));
            eng.wait_ticket(slot, ticket, "test");
            eng.copy_to_mapped(nullptr, nullptr, 0);
            eng.wait_ticket(slot, ticket, "empty mapped copy");
            overwrite();
            try { eng.wait_ticket(slot, ticket, "overwritten window"); }
            catch (std::runtime_error const&) { return true; }
            return false;
        };
        std::uint64_t mapped = 0, device = 1;
        check(stale_after(0, [&] { eng.copy_to_mapped(&mapped, &device, sizeof(device)); }),
              "a device-to-mapped copy retires the previous read ticket");
        check(stale_after(0, [&] { eng.copy_from_mapped(&device, &mapped, sizeof(device)); }),
              "a mapped-to-device copy retires the previous read ticket");
        check(stale_after(eng.write_slot, [&] {
            e.ops.fail_copy = true;
            try { buf.write_from_device(&device, 0, 1); }
            catch (std::runtime_error const&) { e.ops.fail_copy = false; }
            check(!e.ops.fail_copy, "device copy failed before the write was queued");
        }), "a failed copy cannot leave the previous read ticket valid");
    }

    // ---------------------------------------------------------------
    // 6. drain() is a barrier over EVERY ticket, not just the newest.
    // ---------------------------------------------------------------
    {
        EngineWithThreads e(4);
        auto& eng = *e;
        std::uint64_t const n = kWin / sizeof(std::uint64_t);
        auto const src = ramp(n, 0x55ull);
        SpillBuffer buf(*e, sizeof(std::uint64_t), n * 4);
        for (int i = 0; i < 4; ++i)
            buf.write_from_device(src.data(), std::uint64_t(i) * n, n);
        eng.drain();
        std::lock_guard<std::mutex> lk(eng.mtx);
        check(eng.drained_locked(eng.next_ticket), "after drain every ticket is complete");
        check(!eng.queued && !eng.active_io, "after drain no job has parts outstanding");
    }

    // ---------------------------------------------------------------
    // 7. A failing part must surface as an error, not a hang.
    //
    // The decrement of parts_left has to happen on the exception path too;
    // without it the ticket never completes and every waiter blocks forever,
    // which in a batch reads as a wedged plotter rather than a disk problem.
    // /dev/full makes pwrite fail with ENOSPC deterministically.
    // ---------------------------------------------------------------
    {
        EngineWithThreads e(2);
        auto& eng = *e;
        std::uint64_t const n = 4096;
        auto const src = ramp(n, 0x66ull);
        SpillBuffer buf(*e, sizeof(std::uint64_t), n);

#ifdef _WIN32
        int const full = ::_open("NUL", _O_RDONLY | _O_BINARY);
#else
        int const full = ::open("/dev/full", O_WRONLY);
#endif
        bool threw = false;
        if (full < 0) {
            std::printf("SKIP  (no /dev/full) a failing part surfaces as an error\n");
        } else {
#ifdef _WIN32
            ::_dup2(full, buf.file.fd()); // writes fail on this read-only handle
            ::_close(full);
#else
            ::dup2(full, buf.file.fd());   // every pwrite now fails
            ::close(full);
#endif
            try {
                buf.write_from_device(src.data(), 0, n);
                eng.drain();
            } catch (std::exception const&) { threw = true; }
            check(threw, "a failing part surfaces as an error rather than hanging");
        }
    }

    // ---------------------------------------------------------------
    // 8. Destruction order: a buffer torn down with a deferred write still
    //    queued must drain, not hand the pool a dangling TempFile.
    //    The engine outliving the buffer is what makes that legal.
    // ---------------------------------------------------------------
    {
        EngineWithThreads e(2);
        std::uint64_t const n = kWin / sizeof(std::uint64_t);
        auto const src = ramp(n, 0x77ull);
        {
            SpillBuffer buf(*e, sizeof(std::uint64_t), n);
            buf.write_from_device(src.data(), 0, n);
            // Leave completion to ~SpillBuffer.
        }
        std::lock_guard<std::mutex> lock(e.eng->mtx);
        check(e.eng->drained_locked(e.eng->next_ticket) && !e.eng->io_error && e.eng->bytes_written == kWin,
              "destroying a buffer completes its deferred write before the file closes");
    }

    // ---------------------------------------------------------------
    // 9. Windows are all returned. A leak here is 32 MiB of pinned host RAM
    //    per plot on the tier that exists because host RAM ran out.
    // ---------------------------------------------------------------
    {
        MemOps ops;
        {
            pos2gpu::SpillEngine eng(ops, /*quiet=*/true);
            check(ops.live == pos2gpu::SpillEngine::kNumWindows,
                  "the engine holds exactly kNumWindows staging windows");
        }
        check(ops.live == 0, "every staging window is returned on destruction");
        ops.fail_after = 1;
        bool refused = false;
        try { SpillEngine eng(ops, true); }
        catch (std::bad_alloc const&) { refused = true; }
        check(refused && ops.live == 0,
              "second staging allocation failure returns the first window and propagates");
    }

    // The optional readback check must report the exact differing byte.
    {
        EngineWithThreads e(1);
        SpillBuffer buf(*e, 1, 8);
        unsigned char const src[8] = {10, 11, 12, 13, 14, 15, 16, 17};
        buf.write_from_device(src, 0, sizeof(src));
        buf.drain();
        int const slot = (*e).write_slot ^ 1;
        (*e).win[slot][3] = 15;
        bool detected = false;
        try { buf.verify_chunk(slot, 0, sizeof(src)); }
        catch (std::runtime_error const& error) {
            detected = std::string(error.what()).find("at byte offset 3: staging 15, readback 13") != std::string::npos;
        }
        check(detected, "readback mismatch reports its byte offset and values");
    }

    std::printf(failures ? "\n%d FAILURE(S)\n" : "\nall good\n", failures);
    return failures ? 1 : 0;
}
