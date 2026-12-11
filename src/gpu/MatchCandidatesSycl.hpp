#pragma once

#include "gpu/MatchDispatch.hpp"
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

// The search visits zero or more exact pairs per lane. Redistributing them
// lets whole warps perform pairing AES together without device-wide scratch.
template<class Word, class Find, class Emit>
void submit_match_candidates(sycl::handler& h, sycl::nd_range<2> grid, bool compact,
                             uint32_t const* d_aes_tables, Find find_candidates, Emit emit)
{
    using Pair = MatchPair<Word>;
    sycl::local_accessor<uint32_t, 1> tables{sycl::range<1>{4 * 256}, h};
    auto load_tables = [=](sycl::nd_item<2> it) {
        for (size_t i = it.get_local_id(1); i < 4 * 256; i += match_threads)
            tables[i] = d_aes_tables[i];
        it.barrier(sycl::access::fence_space::local_space);
    };
    if (compact) {
        sycl::local_accessor<Pair, 1> pairs{sycl::range<1>{match_pair_capacity}, h};
        sycl::local_accessor<uint32_t, 1> used{sycl::range<1>{1}, h};
        h.parallel_for(grid, [=](sycl::nd_item<2> it) {
            auto const lane = it.get_local_id(1);
            if (lane == 0) used[0] = 0;
            load_tables(it);
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                sycl::access::address_space::local_space> count{used[0]};
            bool full = false;
            find_candidates(it, &tables[0], [&](Pair pair) {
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
                emit(pair, &tables[0]);
            });
            // Padding lanes also drain pairs found by their neighbors.
            it.barrier(sycl::access::fence_space::local_space);
            auto const n = sycl::min(used[0], match_pair_capacity);
            for (size_t i = lane; i < n; i += match_threads) emit(pairs[i], &tables[0]);
        });
    } else {
        h.parallel_for(grid, [=](sycl::nd_item<2> it) {
            load_tables(it);
            find_candidates(it, &tables[0], [&](Pair pair) { emit(pair, &tables[0]); });
        });
    }
}

} // namespace pos2gpu
