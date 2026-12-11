#pragma once
#include "gpu/SyclAllocation.hpp"
#include "host/GpuCleanup.hpp"

#include <sycl/sycl.hpp>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace pos2gpu::sycl_backend {

// ---- Two-phase match candidate-scratch budget --------------------------
//
// The T2/T3 two-phase match trades VRAM for speed: it stages {l, r}
// candidate index pairs in a device buffer before running the pairing AES
// over them. That buffer is sized from the plot's capacity, not from the
// tier's memory budget — in
//
//     cand_cap = (out_capacity / num_buckets_in_range) * (1.5 * num_match_keys) + guard
//
// out_capacity and num_buckets_in_range scale with the tier's slicing
// factor N, so N cancels and the scratch lands at the same size in every
// tier. It was allocated with a raw sycl::malloc_device, so it never appeared
// in the streaming-stats trace that the tier peak models were calibrated
// against (see the anchor
// comments in GpuBufferPool.cpp, which say so outright). The models
// therefore under-predicted the true peak by ~3.1 GB at k=28, and the tier
// picker handed memory-constrained cards a tier that could not fit: a
// 7.6 GB Tesla P4 OOM'd on every tier except tiny, having been told
// minimal needed 3.67 GiB when it really needed 7.74.
//
// The budget makes the trade explicit. The pipeline declares how many
// bytes of candidate scratch this queue may hold — free VRAM minus the
// tier's modelled peak minus the safety margin — and the match falls back
// to the single-kernel path when the scratch will not fit. That path is
// correct for any input and allocates nothing, so the worst case is
// slower, never wrong and never OOM. A budget of 0 disables two-phase.
//
// Because the grant is (free - peak - margin), the arithmetic is safe by
// construction: peak + scratch + margin <= free, for any tier and any k.
// ONE scratch buffer, shared by the T2 and T3 two-phase match.
//
// T2 and T3 are never live at the same time — T2 match, T2 sort, then T3
// match, strictly in that order on one queue — but each used to keep its own
// per-queue cache, so both sat resident for the whole plot and the peak
// carried their SUM (2080 + 1040 = 3120 MiB at k=28 before right-sizing).
// Sharing one buffer, grown to whichever phase asks for more, makes the peak
// the MAX instead: it halves the scratch at zero cost, because the loser of
// the max simply reuses a buffer that is already big enough.
//
// Growing frees the old buffer before allocating the new one, so there is no
// moment where both are held. That is safe because run_t{2,3}_match_twophase
// ends with q.wait(): nothing in flight still references the old pointer.
struct TwoPhaseScratch {
    uint32_t* d_cand_l     = nullptr;
    uint32_t* d_cand_r     = nullptr;
    uint64_t* d_cand_count = nullptr;
    uint32_t* d_overflow   = nullptr;  // sticky flag: a bucket blew cand_cap
    uint64_t  cap          = 0;
    uint64_t  bytes        = 0;        // device bytes currently held
};

struct TwoPhaseState {
    uint64_t        limit = 0;   // bytes the pipeline permits on this queue
    TwoPhaseScratch scratch;
};

inline std::mutex& twophase_mutex()
{
    static std::mutex mu;
    return mu;
}

inline std::unordered_map<sycl::queue*, TwoPhaseState>& twophase_map()
{
    static std::unordered_map<sycl::queue*, TwoPhaseState> m;
    return m;
}

inline void free_twophase_scratch(TwoPhaseScratch& s, sycl::queue& q, bool partial = false)
{
    s.bytes = 0; // A partial release cannot serve a subsequent match.
    auto release = [&](auto*& ptr, uint64_t bytes) {
        if (auto* owned = std::exchange(ptr, nullptr))
            checked_gpu_free(bytes, &GpuCleanupCharges::device, [&] { sycl::free(owned, q); }, partial);
    };
    release(s.d_cand_l, s.cap * sizeof(uint32_t));
    release(s.d_cand_r, s.cap * sizeof(uint32_t));
    release(s.d_cand_count, sizeof(uint64_t));
    release(s.d_overflow, sizeof(uint32_t));
    s.cap = 0;
}

// Lowering a grant releases oversized cached buffers before the next plot.
inline void set_twophase_budget(sycl::queue& q, uint64_t bytes)
{
    std::lock_guard<std::mutex> lk(twophase_mutex());
    auto& st = twophase_map()[&q];
    if (st.scratch.bytes > bytes) {
        q.wait();
        free_twophase_scratch(st.scratch, q);
    }
    st.limit = bytes;
}

inline void release_twophase_scratch(sycl::queue& q)
{
    std::lock_guard<std::mutex> lk(twophase_mutex());
    auto const it = twophase_map().find(&q);
    if (it == twophase_map().end()) return;
    q.wait();
    free_twophase_scratch(it->second.scratch, q);
    twophase_map().erase(it);
}

// Detach the old queue's cache before freeing individual allocations. Its
// thread-local queue owner may also run cleanup when the worker eventually exits.
inline void retire_worker_twophase_scratch(sycl::queue& q) noexcept
{
    std::unique_lock lock(twophase_mutex());
    auto entry = twophase_map().extract(&q);
    lock.unlock(); // Other devices can keep using their queues while this driver retires.
    if (!entry) return;
    auto& s = entry.mapped().scratch;
    try { q.wait(); } catch (...) { /* Attempt each owned allocation independently. */ }
    auto release = [&](auto* p, uint64_t bytes) {
        if (p) release_gpu_memory("two-phase GPU scratch", bytes, &GpuCleanupCharges::device, [&] { sycl::free(p, q); });
    };
    uint64_t const array_bytes = s.cap * sizeof(uint32_t);
    release(s.d_cand_l, array_bytes);
    release(s.d_cand_r, array_bytes);
    release(s.d_cand_count, sizeof(uint64_t));
    release(s.d_overflow, sizeof(uint32_t));
}

// A streaming plot can use the grant for one exact index instead of two
// candidate columns and their counters. Both bindings are exclusive. Switch
// only between completed matches, just as when growing the candidate arrays.
enum class MatchScratch { candidates, targets };

// Returns nullptr when the scratch will not fit this queue's grant, or when
// the allocation fails outright. Neither is fatal: the caller rewinds the
// output counter and runs the single-kernel path, which allocates nothing and
// is correct for any input. The old code threw on a failed malloc, which is
// how a Tesla P4 with a perfectly valid plot configuration died with
// "T3 two-phase: candidate buffer alloc failed" instead of quietly taking the
// slower path.
inline TwoPhaseScratch* acquire_match_scratch(sycl::queue& q, uint64_t count, MatchScratch kind)
{
    std::lock_guard<std::mutex> lk(twophase_mutex());
    auto& st = twophase_map()[&q];
    auto& s  = st.scratch;
    bool const pairs = kind == MatchScratch::candidates;
    uint64_t const fixed = pairs ? sizeof(uint64_t) + sizeof(uint32_t) : 0;
    uint64_t const stride = sizeof(uint32_t) * (pairs ? 2 : 1);
    if (count == 0 || st.limit < fixed || count > (st.limit - fixed) / stride) return nullptr;
    uint64_t const want = count * stride + fixed;
    if (s.bytes && s.cap >= count && s.bytes <= st.limit && pairs == (s.d_cand_r != nullptr)) return &s;

    free_twophase_scratch(s, q);
    s.cap = count; // Also sizes partial allocations if the driver fails during cleanup.
    try {
        if (try_allocation(q, sycl::usm::alloc::device, [&] {
            s.d_cand_l = allocate_device<uint32_t>(count, q);
            if (!s.d_cand_l) return false;
            if (!pairs) return true;
            s.d_cand_r = allocate_device<uint32_t>(count, q);
            if (!s.d_cand_r) return false;
            s.d_cand_count = allocate_device<uint64_t>(1, q);
            if (!s.d_cand_count) return false;
            s.d_overflow = allocate_device<uint32_t>(1, q);
            return s.d_overflow != nullptr;
        })) {
            s.bytes = want;
            return &s;
        }
    } catch (...) {
        try { free_twophase_scratch(s, q, true); }
        catch (std::exception const& e) { record_async_error(e.what()); }
        throw;
    }
    free_twophase_scratch(s, q, true);
    // A failed native free can also report asynchronously. The fused path
    // can proceed only if the partial allocations were released cleanly.
    deliver_async_errors(q);
    check_gpu_output();
    return nullptr;
}

inline TwoPhaseScratch* acquire_twophase_scratch(sycl::queue& q, uint64_t cand_cap)
{
    return acquire_match_scratch(q, cand_cap, MatchScratch::candidates);
}

inline uint32_t* acquire_match_targets(sycl::queue& q, uint64_t count)
{
    auto* s = acquire_match_scratch(q, count, MatchScratch::targets);
    return s ? s->d_cand_l : nullptr;
}

// Fail on errors from the preceding kernels before submitting a counter copy.
// A failed copy can leave a plausible saved count or overflow flag.
template<class T>
inline void copy_twophase_counter(sycl::queue& q, T* destination, T const* source, char const* operation)
{
    deliver_async_errors(q);
    check_gpu_output(operation);
    auto copy = q.memcpy(destination, source, sizeof(T));
    finish_copy(q, copy);
    check_gpu_output(operation);
}

// A partial pass may already have appended rows before a bucket overflowed.
inline bool finish_twophase_match(sycl::queue& q, uint32_t const* overflow,
                                  uint64_t* output_count, uint64_t saved_count)
{
    uint32_t overflowed = 0;
    copy_twophase_counter(q, &overflowed, overflow, "two-phase candidate overflow readback");
    if (overflowed) copy_twophase_counter(q, output_count, &saved_count, "two-phase output count rewind");
    return overflowed == 0;
}

// Bytes the two-phase scratch currently holds on this queue. The bench VRAM
// watchdog uses this to separate the tier's modelled footprint from the
// optional scratch sitting on top of it — so it can tell "this tier is over
// budget" (a bug) apart from "we deliberately spent spare VRAM on the fast
// path" (working as intended).
inline uint64_t twophase_bytes_held(sycl::queue& q)
{
    std::lock_guard<std::mutex> lk(twophase_mutex());
    auto const it = twophase_map().find(&q);
    return it == twophase_map().end() ? 0 : it->second.scratch.bytes;
}


} // namespace pos2gpu::sycl_backend
