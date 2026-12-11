#pragma once

#include "gpu/MatchDispatch.hpp"
#include "gpu/MatchKernelCommon.cuh"
#include "host/PoolSizing.hpp"
#include <type_traits>
#include <sycl/sycl.hpp>
#include <cstdint>

namespace pos2gpu {

inline uint64_t reserve_match_slot(uint64_t* count, [[maybe_unused]] uint64_t capacity)
{
#ifdef SYCL_EXT_ACPP_BACKEND_METAL
    // The SSCP translator resolves this query for each backend. Metal's
    // emulated atomic64 acquires a global spinlock for every matching lane.
    __acpp_if_target_sscp(
        namespace jit = sycl::AdaptiveCpp_jit;
        if (jit::reflect<jit::reflection_query::compiler_backend>() == jit::compiler_backend::metal &&
            capacity <= UINT32_MAX) {
            // Apple GPUs are little-endian. The 8-byte USM counter is zeroed
            // or copied as a whole between ranges and read after the last event.
            using Atomic = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>;
            auto* words = reinterpret_cast<uint32_t*>(count);
            return reserve_narrow_match_slot(Atomic{words[0]}, Atomic{words[1]}, [] {
                // Metal's 32-bit RMW builtins emit relaxed operations. Explicit
                // device fences order the two limbs around the low-word RMW.
                sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::device);
            });
        }
    );
#endif
    sycl::atomic_ref<unsigned long long, sycl::memory_order::relaxed, sycl::memory_scope::device>
        wide{*reinterpret_cast<unsigned long long*>(count)};
    return wide.fetch_add(1);
}

inline constexpr unsigned match_threads = 256;
inline constexpr uint32_t match_pair_capacity = 2 * match_threads;

struct MatchGroupReservation {
    uint64_t base;
    uint32_t used;
};

// At strength two, enough lanes pass the pairing test to amortize the
// extra workgroup barriers on CUDA. Sparser tests keep the backend atomic.
inline bool batch_match_slots(sycl::queue const& q, int num_test_bits)
{
    return num_test_bits == 2 && q.get_device().get_backend() == sycl::backend::cuda;
}

// All lanes enter, including the tail with zero matches. The caller clears
// used before the AES-table barrier. Very long duplicate runs reserve their
// own range so the sum of the remaining lanes always fits the local counter.
inline uint64_t reserve_group_match_slots(sycl::nd_item<1> it, MatchGroupReservation& group,
                                         uint64_t* count, uint64_t n)
{
    sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device> global{*count};
    constexpr uint64_t max_run = UINT32_MAX / match_threads;
    uint64_t direct = 0;
    uint32_t offset = 0;
    if (n > max_run) {
        direct = global.fetch_add(n);
    } else if (n) {
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
            sycl::access::address_space::local_space> local{group.used};
        offset = local.fetch_add(static_cast<uint32_t>(n));
    }
    it.barrier(sycl::access::fence_space::local_space);
    if (it.get_local_id(0) == 0)
        group.base = group.used ? global.fetch_add(group.used) : 0;
    it.barrier(sycl::access::fence_space::local_space);
    return n > max_run ? direct : group.base + offset;
}

inline uint64_t reserve_tested_match(sycl::nd_item<1> it, MatchGroupReservation& group, bool batch,
                                     bool keep, uint64_t* count, uint64_t capacity)
{
    if (!batch) return keep ? reserve_match_slot(count, capacity) : capacity;
    auto const slot = reserve_group_match_slots(it, group, count, keep);
    return keep ? slot : capacity;
}

inline void store_match_candidates(sycl::nd_item<1> it, MatchGroupReservation& group, bool batch,
                                   uint64_t l, uint64_t lo, uint64_t end, uint32_t const* mi,
                                   uint32_t mask, uint32_t target, uint32_t* left, uint32_t* right,
                                   uint64_t* count, uint64_t capacity, uint32_t* overflow)
{
    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device> failed{*overflow};
    if (batch) {
        uint64_t r = lo;
        while (r < end && (mi[r] & mask) == target) ++r;
        auto const n = r - lo;
        auto const base = reserve_group_match_slots(it, group, count, n);
        auto const fit = base < capacity ? sycl::min(n, capacity - base) : 0;
        if (fit < n) failed.store(1);
        for (uint64_t i = 0; i < fit; ++i) {
            left[base + i] = static_cast<uint32_t>(l);
            right[base + i] = static_cast<uint32_t>(lo + i);
        }
    } else {
        for (uint64_t r = lo; r < end && (mi[r] & mask) == target; ++r) {
            auto const i = reserve_match_slot(count, capacity);
            if (i >= capacity) {
                failed.store(1);
                return;
            }
            left[i] = static_cast<uint32_t>(l);
            right[i] = static_cast<uint32_t>(r);
        }
    }
}

template<class Word>
struct MatchPair { Word left, right; };

template<class Word>
bool local_match_pairs_fit(sycl::device const& device)
{
    auto const backend = device.get_backend();
    return (backend == sycl::backend::cuda || backend == sycl::backend::hip || backend == sycl::backend::level_zero) &&
        device.get_info<sycl::info::device::local_mem_size>() >=
            4 * 256 * sizeof(uint32_t) + match_pair_capacity * sizeof(MatchPair<Word>) + sizeof(uint32_t);
}

inline bool supports_match_targets(sycl::device const& device, int k)
{
    auto const backend = device.get_backend();
    return k == 28 && (backend == sycl::backend::cuda || backend == sycl::backend::hip) &&
        device.get_info<sycl::info::device::local_mem_size>() >=
            16 * 256 * sizeof(uint32_t) + match_pair_capacity * sizeof(MatchPair<uint64_t>) + sizeof(uint32_t);
}

// Keep the normal prefix table for the adaptive two-phase comparison.
// The pooled matcher uses the unused tail of radix scratch.
inline uint32_t* pooled_match_targets(sycl::queue& q, int k, uint64_t rows, MatchLayout const& layout,
                                      void* storage, size_t available)
{
    if (!supports_match_targets(q.get_device(), k) || rows > UINT32_MAX || available < layout.temp_needed ||
        available - layout.temp_needed < match_target_bytes(k)) return nullptr;
    return reinterpret_cast<uint32_t*>(static_cast<char*>(storage) + layout.temp_needed);
}

template<class Row>
inline uint32_t match_key_at(Row const* rows, uint64_t i)
{
    if constexpr (std::is_same_v<Row, uint32_t>) return rows[i];
    else return rows[i].match_info;
}

// Exact batches stay within one section so the right-side buckets are
// contiguous. A row owns all targets after its predecessor through its
// own key. Equal adjacent keys leave the first offset intact. The extra
// row writes the trailing gap and sentinel, including for empty ranges.
template<class Row, class Submit>
void submit_match_buckets(sycl::queue& q, uint32_t begin, uint32_t end, uint32_t left_groups,
                          Row const* rows, uint64_t row_start, uint64_t const* coarse, uint64_t const* fine,
                          uint32_t* targets, uint32_t keys, int section_bits, int target_bits, Submit submit)
{
    auto const limits = match_dispatch_limits(left_groups, 0,
        q.get_device().get_backend() == sycl::backend::level_zero);
    if (!targets) {
        for_match_buckets(begin, end, limits.buckets, [&](uint32_t first, uint32_t count) {
            q.submit([&](sycl::handler& h) { submit(h, first, count, fine); }).wait();
        });
        return;
    }

    while (begin < end) {
        auto const bucket = matching_section_r(begin / keys, section_bits) * keys + begin % keys;
        uint32_t const count = std::min({end - begin, keys / 4, keys - begin % keys, limits.buckets});
        uint32_t const base = bucket << target_bits;
        uint32_t const size = count << target_bits;
        auto built = q.parallel_for(sycl::range<1>{size}, [=](sycl::id<1> tid) {
            auto const lo = coarse[bucket], hi = coarse[bucket + count];
            for (uint64_t j = lo + tid[0]; j <= hi; j += size) {
                // Coarse offsets belong to the full table. The keys, metadata
                // and exact offsets all use the start of this right slice.
                auto const row = j - row_start;
                auto const first = j == lo ? 0 : match_key_at(rows, row - 1) - base + 1;
                auto const last = j == hi ? size : match_key_at(rows, row) - base;
                for (uint32_t i = first; i <= last; ++i) targets[i] = static_cast<uint32_t>(row);
            }
        });
        q.submit([&](sycl::handler& h) {
            h.depends_on(built);
            submit(h, begin, count, targets);
        }).wait();
        begin += count;
    }
}

template<class Offset, class Row, class Visit>
inline void visit_matching_rows(Offset const* index, Row const* rows, uint64_t row_start,
                                uint32_t bucket, uint32_t batch_row, int target_bits,
                                int fine_bits, uint32_t target, Visit visit)
{
    if constexpr (std::is_same_v<Offset, uint32_t>) {
        uint32_t const i = (batch_row << target_bits) | target;
        uint32_t const end = index[i + 1];
        for (uint32_t r = index[i]; r < end; ++r) visit(r);
    } else {
        uint32_t const i = (bucket << fine_bits) | (target >> (target_bits - fine_bits));
        uint64_t lo = index[i] - row_start;
        uint64_t const end = index[i + 1] - row_start;
        uint64_t hi = end;
        uint32_t const key = (bucket << target_bits) | target;
        while (lo < hi) {
            auto const mid = lo + ((hi - lo) >> 1);
            if (match_key_at(rows, mid) < key) lo = mid + 1;
            else hi = mid;
        }
        for (uint64_t r = lo; r < end && match_key_at(rows, r) == key; ++r) visit(r);
    }
}

// The search visits zero or more exact pairs per lane. Redistributing them
// lets whole warps perform pairing AES together without device-wide scratch.
template<class Word, bool Replicated, class Find, class Emit>
void submit_match_candidates(sycl::handler& h, sycl::nd_range<2> grid, bool compact,
                             uint32_t const* d_aes_tables, Find find_candidates, Emit emit)
{
    using Pair = MatchPair<Word>;
    constexpr unsigned words = (Replicated ? 16 : 4) * 256;
    sycl::local_accessor<uint32_t, 1> tables{sycl::range<1>{words}, h};
    auto load_tables = [=](sycl::nd_item<2> it) {
        for (size_t i = it.get_local_id(1); i < words; i += match_threads)
            tables[i] = d_aes_tables[Replicated ? i / 16 : i];
        it.barrier(sycl::access::fence_space::local_space);
        return &tables[Replicated ? it.get_local_id(1) & 15 : 0];
    };
    if (compact) {
        sycl::local_accessor<Pair, 1> pairs{sycl::range<1>{match_pair_capacity}, h};
        sycl::local_accessor<uint32_t, 1> used{sycl::range<1>{1}, h};
        h.parallel_for(grid, [=](sycl::nd_item<2> it) {
            auto const lane = it.get_local_id(1);
            if (lane == 0) used[0] = 0;
            auto const* aes = load_tables(it);
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                sycl::access::address_space::local_space> count{used[0]};
            bool full = false;
            find_candidates(it, aes, [&](Pair pair) {
                if (!full) {
                    auto const slot = count.fetch_add(1);
                    if (slot < match_pair_capacity) {
                        pairs[slot] = pair;
                        return;
                    }
                    full = true;
                }
                // Each lane misses at most one reservation. Even a skewed
                // bucket cannot wrap the counter or drop a matching pair.
                emit(pair, aes);
            });
            // Padding lanes also drain pairs found by their neighbors.
            it.barrier(sycl::access::fence_space::local_space);
            auto const n = sycl::min(used[0], match_pair_capacity);
            for (size_t i = lane; i < n; i += match_threads) emit(pairs[i], aes);
        });
    } else {
        h.parallel_for(grid, [=](sycl::nd_item<2> it) {
            auto const* aes = load_tables(it);
            find_candidates(it, aes, [&](Pair pair) { emit(pair, aes); });
        });
    }
}

} // namespace pos2gpu
