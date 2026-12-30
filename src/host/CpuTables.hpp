// Native C++20 CPU producer using pos2-chip's AES rounds, parameters and fragment codec.
// Keep the implementation with the callers that already include those headers.
#pragma once

#include "host/CpuTableStorage.hpp"
#include "host/JoiningThread.hpp"
#include "host/SortedBin.hpp"
#include "pos/ProofCore.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <ranges>
#include <span>
#include <stdexcept>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

#if HAVE_AES && defined(__x86_64__) && defined(__GNUC__) && !defined(__CUDACC__)
#include <cpuid.h>
#include <immintrin.h>
#ifdef bit_VAES
#define XCHPLOT2_CPU_VAES 1
#endif
#endif

namespace pos2gpu::cpu {
namespace detail {

static_assert(std::endian::native == std::endian::little);

class Work {
public:
    Work(unsigned lanes, std::function<void()> const& check) : lanes_(lanes), check_(check) {}

    unsigned lanes() const { return lanes_; }

    ~Work()
    {
        {
            std::lock_guard lock(mutex_);
            closing_ = true;
        }
        ready_.notify_all();
        // The joining threads are destroyed before the synchronization state.
    }

    void poll()
    {
        if (!check_) return;
        std::lock_guard lock(mutex_);
        check_();
    }

    template<class F>
    void parallel(size_t count, F&& task)
    {
        poll();
        if (!count) return;
        auto active = unsigned(std::min<size_t>(lanes_, count));
        // Grow lazily after CPU placement. A narrow phase can leave surplus
        // lanes asleep. If the host refuses a helper, the caller and the
        // helpers already running can still drain every task in each phase.
        threads_.reserve(active - 1);
        try {
            while (threads_.size() < active - 1)
                threads_.emplace_back([this, lane = unsigned(threads_.size() + 1)] { worker(lane); });
        } catch (std::system_error const& error) {
            if (error.code() != std::errc::resource_unavailable_try_again) throw;
            lanes_ = unsigned(threads_.size()) + 1;
            active = lanes_;
        }
        if (active == 1) {
            for (size_t i = 0; i < count; ++i) task(0, i);
            return;
        }
        std::atomic<size_t> next{0};
        std::atomic<bool> stopped{false};
        std::exception_ptr failure;
        auto run = [&](unsigned lane) {
            try {
                while (!stopped.load(std::memory_order_relaxed)) {
                    const auto i = next.fetch_add(1, std::memory_order_relaxed);
                    if (i >= count) break;
                    task(lane, i);
                }
            } catch (...) {
                std::lock_guard lock(mutex_);
                if (!failure) failure = std::current_exception();
                stopped.store(true, std::memory_order_relaxed);
            }
        };
        {
            std::lock_guard lock(mutex_);
            run_ = std::ref(run);
            active_ = active;
            remaining_ = active - 1;
            ++phase_;
        }
        ready_.notify_all();
        run(0);
        // Drain every helper before releasing the borrowed task, including
        // when a check or a task failed in the middle of the phase.
        std::unique_lock lock(mutex_);
        done_.wait(lock, [&] { return !remaining_; });
        run_ = {};
        if (failure) std::rethrow_exception(failure);
    }
private:
    void worker(unsigned lane)
    {
        uint64_t phase = 0;
        std::unique_lock lock(mutex_);
        for (;;) {
            ready_.wait(lock, [&] { return closing_ || (phase != phase_ && lane < active_); });
            if (closing_) return;
            phase = phase_;
            lock.unlock();
            run_(lane);
            lock.lock();
            if (!--remaining_) done_.notify_one();
        }
    }

    unsigned lanes_;
    std::function<void()> const& check_;
    std::mutex mutex_;
    std::condition_variable ready_, done_;
    std::function<void(unsigned)> run_;
    uint64_t phase_ = 0;
    unsigned active_ = 0, remaining_ = 0;
    bool closing_ = false;
    std::vector<JoiningThread> threads_;
};

struct Xs { uint32_t info, x; };
struct First { uint32_t info, lo, hi; };
struct Second { uint32_t info, lo, hi, xbits; };
static_assert(sizeof(Xs) == 8 && sizeof(First) == 12 && sizeof(Second) == 16);

inline uint64_t meta(Xs row) { return row.x; }
inline uint64_t meta(First row) { return row.lo | (uint64_t(row.hi) << 32); }
inline uint64_t meta(Second row) { return row.lo | (uint64_t(row.hi) << 32); }

// Read the metadata directly from the stored row when hashing a left
// key. Expand a row only if it passes the target bitmap, or if we need
// it to build the right index. Each stored row is exactly 9 or 13 bytes.
template<class Row>
struct PackedMatch {
    std::array<unsigned char, std::is_same_v<Row, First> ? 9 : 13> bytes;

    static PackedMatch pack(Row row)
    {
        PackedMatch data;
        const uint16_t low = uint16_t(row.info);
        data.bytes[0] = uint8_t(low);
        const uint64_t rest = (meta(row) << 8) | (low >> 8);
        std::memcpy(data.bytes.data() + 1, &rest, 8);
        if constexpr (std::is_same_v<Row, Second>) std::memcpy(data.bytes.data() + 9, &row.xbits, 4);
        return data;
    }

    friend uint64_t meta(PackedMatch const& data)
    {
        uint64_t rest;
        std::memcpy(&rest, data.bytes.data() + 1, 8);
        return rest >> 8;
    }

    uint32_t match_value(uint32_t high) const
    {
        uint16_t low;
        std::memcpy(&low, bytes.data(), 2);
        return high | low;
    }

    Row unpack(uint32_t info) const
    {
        const uint64_t bits = meta(*this);
        Row row;
        row.info = info;
        row.lo = uint32_t(bits);
        row.hi = uint32_t(bits >> 32);
        if constexpr (std::is_same_v<Row, Second>) std::memcpy(&row.xbits, bytes.data() + 9, 4);
        return row;
    }
};
static_assert(sizeof(PackedMatch<First>) == 9 && sizeof(PackedMatch<Second>) == 13);

// Keep eight independent instructions in flight. VAES applies the same
// round to two or four 128-bit states. Dispatch once per member.
template<unsigned Width>
class HashBatch {
public:
    static constexpr unsigned width = Width;
    static_assert(width <= 32);
    using States = rx_vec_i128[width];

    explicit HashBatch(PlotId const& id) : first_(key(id.bytes())), second_(key(id.bytes() + 16)) {}

    void hash(States& states, unsigned rounds) const
    {
#ifdef XCHPLOT2_CPU_VAES
        if constexpr (width == 32) return hash_quads(states, rounds);
        if constexpr (width == 16) { hash_pairs<false>(states, rounds, 0); return; }
#endif
        hash(states, rounds, std::make_index_sequence<width>{});
    }

    uint32_t matches(States& states, unsigned rounds, uint32_t filter, unsigned count) const
    {
#ifdef XCHPLOT2_CPU_VAES
        // The last batch may have unused states left by earlier pairs.
        if constexpr (width == 16)
            return hash_pairs<true>(states, rounds, filter) & ((1u << count) - 1);
#endif
        hash(states, rounds);
        uint32_t passing = 0;
        for (unsigned i = 0; i < count; ++i)
            passing |= uint32_t((uint32_t(rx_vec_i128_w(states[i])) & filter) == 0) << i;
        return passing;
    }

    template<unsigned Stage, class Row, class F>
    void targets(std::span<const Row> rows, ProofCore& proof, unsigned match_key,
                 unsigned rounds, uint32_t mask, std::span<const uint64_t> present, F&& emit) const
    {
        auto contains = [&](uint32_t target) {
            return (present[target / 64] >> (target % 64)) & 1;
        };
        auto consume = [&](uint32_t const* targets) {
            if (present.empty()) {
                for (unsigned i = 0; i < width; ++i)
                    emit(rows[i], targets[i]);
            } else {
                // Check independent bitmap words together, then append just
                // the matching queries in their original order.
                uint32_t passing = 0;
                static_assert(width % 4 == 0);
                for (unsigned i = 0; i < width; i += 4) {
                    const auto a = uint32_t(contains(targets[i]));
                    const auto b = uint32_t(contains(targets[i + 1])) << 1;
                    const auto c = uint32_t(contains(targets[i + 2])) << 2;
                    const auto d = uint32_t(contains(targets[i + 3])) << 3;
                    passing |= (a | b | c | d) << i;
                }
                for (; passing; passing &= passing - 1) {
                    const unsigned i = std::countr_zero(passing);
                    emit(rows[i], targets[i]);
                }
            }
            rows = rows.subspan(width);
        };
        while (rows.size() >= width) {
#ifdef XCHPLOT2_CPU_VAES
            if constexpr (width == 16) {
                // Amortize the VAES call across four independent batches. Finish
                // their lookups in row order before consuming the scalar tail.
                constexpr unsigned batch = 4 * width;
                alignas(64) uint32_t targets[batch];
                const auto count = std::min<size_t>(batch, rows.size() / width * width);
                target_pairs<Stage>(rows.first(count), match_key, rounds, mask, targets);
                for (size_t i = 0; i < count; i += width) consume(targets + i);
            } else
#endif
            {
                uint32_t targets[width];
                States states;
                for (unsigned i = 0; i < width; ++i) {
                    const uint64_t value = meta(rows[i]);
                    states[i] = rx_set_int_vec_i128(int32_t(value >> 32), int32_t(value), int32_t(match_key), Stage);
                }
                hash(states, rounds);
                for (unsigned i = 0; i < width; ++i)
                    targets[i] = uint32_t(rx_vec_i128_x(states[i])) & mask;
                consume(targets);
            }
        }
        for (auto row : rows) {
            const auto target = proof.matching_target(Stage, meta(row), match_key);
            if (present.empty() || contains(target)) emit(row, target);
        }
    }

private:
#ifdef XCHPLOT2_CPU_VAES
    __attribute__((target("avx512f,vaes")))
    void hash_quads(States& states, unsigned rounds) const
    {
        const auto first = _mm512_broadcast_i32x4(first_);
        const auto second = _mm512_broadcast_i32x4(second_);
        __m512i quads[width / 4];
        for (unsigned i = 0; i < width / 4; ++i)
            quads[i] = _mm512_loadu_si512(states + 4 * i);
        for (unsigned round = 0; round < rounds; ++round) {
            for (auto& quad : quads) quad = _mm512_aesenc_epi128(quad, first);
            for (auto& quad : quads) quad = _mm512_aesenc_epi128(quad, second);
        }
        for (unsigned i = 0; i < width / 4; ++i)
            _mm512_storeu_si512(states + 4 * i, quads[i]);
    }

    using Pairs = __m256i[width / 2];

    __attribute__((target("avx2,vaes")))
    void hash_lanes(Pairs& pairs, unsigned rounds) const
    {
        const auto first = _mm256_broadcastsi128_si256(first_);
        const auto second = _mm256_broadcastsi128_si256(second_);
        for (unsigned round = 0; round < rounds; ++round) {
            for (auto& pair : pairs) pair = _mm256_aesenc_epi128(pair, first);
            for (auto& pair : pairs) pair = _mm256_aesenc_epi128(pair, second);
        }
    }

    // Unpacking works independently in each half. Interleave the even
    // and odd lanes again before indexing the original rows.
    template<bool High>
    __attribute__((target("avx2,vaes")))
    static __m256i words(__m256i const* pairs)
    {
        const auto a = High ? _mm256_unpackhi_epi32(pairs[0], pairs[1]) : _mm256_unpacklo_epi32(pairs[0], pairs[1]);
        const auto b = High ? _mm256_unpackhi_epi32(pairs[2], pairs[3]) : _mm256_unpacklo_epi32(pairs[2], pairs[3]);
        const auto w = High ? _mm256_unpackhi_epi64(a, b) : _mm256_unpacklo_epi64(a, b);
        return _mm256_permutevar8x32_epi32(w, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    }

    // The target check needs only the first word. Build pairs directly
    // from the packed metadata and leave the other three words in registers.
    template<unsigned Stage, class Row>
    __attribute__((target("avx2,vaes")))
    void target_pairs(std::span<const Row> rows, unsigned key, unsigned rounds, uint32_t mask, uint32_t* out) const
    {
        const uint64_t fixed = (uint64_t(key) << 32) | Stage;
        while (!rows.empty()) {
            Pairs pairs;
            for (unsigned i = 0; i < width / 2; ++i)
                pairs[i] = _mm256_set_epi64x(meta(rows[2 * i + 1]), fixed, meta(rows[2 * i]), fixed);
            hash_lanes(pairs, rounds);
            for (unsigned i = 0; i < width / 2; i += 4) {
                const auto targets = _mm256_and_si256(words<false>(pairs + i), _mm256_set1_epi32(mask));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 2 * i), targets);
            }
            rows = rows.subspan(width);
            out += width;
        }
    }

    template<bool Filter>
    __attribute__((target("avx2,vaes")))
    uint32_t hash_pairs(States& states, unsigned rounds, uint32_t filter) const
    {
        Pairs pairs;
        for (unsigned i = 0; i < width / 2; ++i)
            pairs[i] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(states + 2 * i));
        hash_lanes(pairs, rounds);
        for (unsigned i = 0; i < width / 2; ++i)
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(states + 2 * i), pairs[i]);
        if constexpr (!Filter) return 0;
        const auto mask = _mm256_set1_epi32(filter);
        uint32_t result = 0;
        // The fourth word of each state supplies the pair filter.
        for (unsigned i = 0; i < width / 2; i += 4) {
            const auto v = words<true>(pairs + i);
            const auto ok = _mm256_cmpeq_epi32(_mm256_and_si256(v, mask), _mm256_setzero_si256());
            result |= uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(ok))) << (2 * i);
        }
        return result;
    }
#endif

    // Expand the eight independent states at compile time. Release builds
    // using -O2 otherwise reload the states from memory between AES rounds.
    template<size_t... I>
    void hash(States& states, unsigned rounds, std::index_sequence<I...>) const
    {
        const auto first = first_, second = second_;
        for (unsigned round = 0; round < rounds; ++round) {
            ((states[I] = aesenc<!HAVE_AES>(states[I], first)), ...);
            ((states[I] = aesenc<!HAVE_AES>(states[I], second)), ...);
        }
    }

    static rx_vec_i128 key(const uint8_t* bytes)
    {
        return rx_set_int_vec_i128(int32_t(load32(bytes + 12)), int32_t(load32(bytes + 8)),
                                   int32_t(load32(bytes + 4)), int32_t(load32(bytes)));
    }
    rx_vec_i128 first_, second_;
};

// Each lane owns its pending pairs. Only a full batch or the final partial
// batch performs the rounds, and only passing pairs create an output row.
template<unsigned Stage, class Row, class Hash>
struct alignas(64) PairBatch {
    typename Hash::States states{};
    uint64_t xbits[Hash::width];
    unsigned count = 0;

    // Pack the hash input while both rows are hot. Only the x bits are
    // needed after the rounds overwrite the input states.
    void add(Row left, Row right, unsigned k)
    {
        const uint64_t l = meta(left), r = meta(right);
        states[count] = rx_set_int_vec_i128(int32_t(r >> 32), int32_t(r), int32_t(l >> 32), int32_t(l));
        if constexpr (Stage == 1) {
            xbits[count] = (l << k) | r;
        } else if constexpr (Stage == 2) {
            const unsigned half = k / 2;
            xbits[count] = (uint32_t(l >> (k + half)) << half) | uint32_t(r >> (k + half));
        } else {
            xbits[count] = (uint64_t(left.xbits) << k) | right.xbits;
        }
        ++count;
    }

    template<class F>
    void flush(Hash const& hashes, unsigned k, uint32_t filter,
               unsigned rounds, F&& emit)
    {
        uint32_t passing = hashes.matches(states, rounds, filter, count);
        for (; passing; passing &= passing - 1) {
            const unsigned i = std::countr_zero(passing);
            const auto state = states[i];
            if constexpr (Stage == 3) {
                emit(xbits[i]);
            } else {
                const uint32_t info = uint32_t(rx_vec_i128_x(state)) & ((uint32_t{1} << k) - 1);
                if constexpr (Stage == 1) {
                    emit(First{info, uint32_t(xbits[i]), uint32_t(xbits[i] >> 32)});
                } else {
                    const uint32_t hi_mask = (uint32_t{1} << (2 * k - 32)) - 1;
                    emit(Second{info, uint32_t(rx_vec_i128_y(state)), uint32_t(rx_vec_i128_z(state)) & hi_mask, uint32_t(xbits[i])});
                }
            }
        }
        count = 0;
    }
};

// A storage bucket supplies the high bits of the match value. Store its
// low 16 bits, 56 metadata bits and (only at T2) the retained Xs.
// Only the right index needs the original match value.
template<class Row>
class MatchTable {
    using Stored = PackedMatch<Row>;
    unsigned split_, shift_;
    Table<Stored> rows_;

public:
    using RowType = Row;
    using Block = std::span<const Stored>;
    static_assert(sizeof(Block) <= 16);

    // Queries carry a target in place of the original match slot.
    // Keep both in the same packed format, including when one cache
    // tile spans two 16-bit storage bins.
    explicit MatchTable(Layout const& layout, unsigned query_bins = 0, unsigned query_regions = 1)
        : split_(layout.storage_bins / layout.buckets), shift_(layout.k - std::countr_zero(layout.storage_bins)),
          rows_(layout, query_bins ? layout.query_rows : layout.bound,
                query_bins ? query_bins * split_ : layout.storage_bins, query_bins ? query_regions : Layout::regions) {}

    template<bool Query = false>
    void append(RowPool& pool, unsigned lane, Row row)
    {
        rows_.template append<Query>(pool, lane, row.info >> shift_, Stored::pack(row));
    }

    uint32_t size() const { return rows_.size(); }
    void reset(RowPool& pool) { rows_.reset(pool); }
    uint64_t available_rows(uint64_t bytes) const { return rows_.available_rows(bytes); }
    void release(RowPool& pool, unsigned first, unsigned end) { rows_.release(pool, first, end); }

    template<class F>
    void blocks(unsigned bin, F&& f) const
    {
        for (unsigned i = bin * split_; i < (bin + 1) * split_; ++i)
            rows_.visit(i, f);
    }

    // A left query will replace its match value with the target.
    static Row decode(Stored const& stored) { return stored.unpack(0); }

    template<class F>
    void visit(unsigned bin, F&& f) const
    {
        for (unsigned i = bin * split_; i < (bin + 1) * split_; ++i)
            rows_.visit(i, [&](auto block) {
                // The presence scan and prefetch need only the match value.
                // Decode on access instead of materializing a second block.
                f(std::views::transform(block, [high = i << shift_](Stored const& data) {
                    return data.unpack(data.match_value(high));
                }));
            });
    }
};

// For a smaller k28 grant, group the second table by the upper 12 bits
// of each 16-bit slot. Each run of up to 32768 rows shares a histogram.
// The remaining four bits fit beside the 28 X bits, so the left side
// still reads metadata directly and only the right side expands runs.
class DenseSecondTable {
    struct Stored {
        std::array<uint8_t, 11> bytes;

        static Stored pack(PackedMatch<Second> const& row)
        {
            // Drop the two match bytes. The seven metadata bytes and
            // four X bytes already have the desired order. Keep the
            // last four slot bits above the 28 retained X bits.
            Stored data;
            std::memcpy(data.bytes.data(), row.bytes.data() + 2, data.bytes.size());
            data.bytes.back() |= uint8_t(row.bytes.front() << 4);
            return data;
        }

        friend uint64_t meta(Stored const& data)
        {
            uint64_t bits;
            std::memcpy(&bits, data.bytes.data(), 8);
            return bits & ((uint64_t{1} << 56) - 1);
        }

        Second unpack(uint32_t prefix) const
        {
            const uint64_t value = meta(*this);
            uint32_t x;
            std::memcpy(&x, bytes.data() + 7, 4);
            return {prefix | (x >> 28), uint32_t(value), uint32_t(value >> 32), x & 0x0fffffff};
        }
    };
    static_assert(sizeof(Stored) == 11);

    struct Scratch {
        std::array<PackedMatch<Second>, Layout::run_rows> input;
        std::array<Stored, Layout::run_rows> output;
        std::array<uint32_t, Layout::run_groups> offsets;
    };

    const Layout& layout_;
    Table<PackedMatch<Second>> pending_;
    Table<Stored> rows_;
    // A single allocation can be returned after matching. Thousands
    // of small allocations would leave a table in each thread's arena.
    struct Chain { uint32_t first = 0, last = 0; };
    uint32_t word_limit_;
    std::unique_ptr<uint32_t[]> runs_;
    std::atomic<uint32_t> next_word_{0};
    std::vector<Chain> bins_;

    void scatter(RowPool& pool, unsigned lane, unsigned bin, Scratch& temp, unsigned size)
    {
        auto& offsets = temp.offsets;
        offsets.fill(0);
        for (unsigned i = 0; i < size; ++i) ++offsets[temp.input[i].match_value(0) >> 4];
        const auto words = Layout::run_words(size);
        const auto id = next_word_.fetch_add(words, std::memory_order_relaxed);
        if (id > word_limit_ || words > word_limit_ - id)
            throw std::length_error("CPU match table exceeds admitted run index memory");
        auto* next = runs_.get() + id + 1;
        uint32_t end = 0, word = 0, bits = 0;
        auto digit = [&](uint32_t value) {
            word |= value << bits;
            bits += 4;
            if (bits == 32) { *next++ = word; bits = word = 0; }
        };
        for (auto& count : offsets) {
            end += count;
            while (count >= Layout::continuation) {
                digit(Layout::continuation);
                count -= Layout::continuation;
            }
            digit(count);
            count = end;
        }
        if (bits) *next = word;
        // As with slab lists, zero ends a chain and IDs start at one.
        auto& chain = bins_[bin];
        runs_[id] = 0;
        if (chain.last) runs_[chain.last - 1] = id + 1;
        else chain.first = id + 1;
        chain.last = id + 1;
        for (unsigned i = 0; i < size; ++i) {
            const auto& row = temp.input[i];
            temp.output[--offsets[row.match_value(0) >> 4]] = Stored::pack(row);
        }
        rows_.append(pool, lane, bin, std::span<const Stored>(temp.output.data(), size));
    }

protected:
    DenseSecondTable(Layout const& layout, unsigned indexed_bins)
        : layout_(layout), pending_(layout.pending_layout(), layout.bound, layout.storage_bins, Layout::regions),
          rows_(layout, layout.bound, layout.storage_bins, Layout::regions),
          word_limit_(layout.run_word_limit(indexed_bins)), runs_(std::make_unique_for_overwrite<uint32_t[]>(word_limit_)),
          bins_(layout.storage_bins) {}

public:
    using RowType = Second;
    using Block = std::span<const Stored>;

    explicit DenseSecondTable(Layout const& layout) : DenseSecondTable(layout, layout.storage_bins) {}

    void append(RowPool& pool, unsigned lane, Second row)
    {
        pending_.append(pool, lane, row.info >> 16, PackedMatch<Second>::pack(row));
    }

    void pack(RowPool& pool, Work& work)
    {
        const auto bins = layout_.storage_bins / Layout::regions;
        auto scratch = std::make_unique_for_overwrite<Scratch[]>(layout_.lanes);
        for (unsigned region = 0; region < Layout::regions; ++region) {
            // Give each bin the same logical lane on every pass. Its run
            // counts must follow the row stream even if helpers change.
            work.parallel(layout_.lanes, [&](unsigned thread, size_t lane) {
                auto& temp = scratch[thread];
                for (unsigned j = unsigned(lane); j < bins; j += layout_.lanes) {
                    work.poll();
                    const auto bin = region * bins + j;
                    unsigned size = 0;
                    pending_.visit(bin, [&](auto block) {
                        while (!block.empty()) {
                            const auto count = std::min<unsigned>(unsigned(block.size()), Layout::run_rows - size);
                            std::copy_n(block.begin(), count, temp.input.begin() + size);
                            block = block.subspan(count);
                            size += count;
                            if (size == Layout::run_rows) {
                                scatter(pool, unsigned(lane), bin, temp, size);
                                size = 0;
                                work.poll();
                            }
                        }
                    });
                    if (size) scatter(pool, unsigned(lane), bin, temp, size);
                }
            });
            pending_.release(pool, region, region + 1);
        }
        pending_.reset(pool);
        rows_.size();
    }

    uint32_t size() const { return rows_.size(); }
    void release(RowPool& pool, unsigned first, unsigned end) { rows_.release(pool, first, end); }
    template<class F>
    void blocks(unsigned bin, F&& f) const { rows_.visit(bin, f); }
    static Second decode(Stored const& row) { return row.unpack(0); }

    template<class F>
    void visit(unsigned bin, F&& f) const
    {
        unsigned run = bins_[bin].first, group = Layout::run_groups, left = 0;
        const uint32_t* counts = nullptr;
        uint32_t word = 0, bits = 0;
        rows_.visit(bin, [&](auto block) {
            std::array<Second, Layout::max_block> rows;
            unsigned size = 0;
            for (auto const& row : block) {
                while (!left) {
                    if (group == Layout::run_groups) {
                        if (!run) throw std::logic_error("missing CPU match run");
                        counts = runs_.get() + run;
                        run = runs_[run - 1];
                        group = bits = 0;
                    }
                    uint32_t digit;
                    do {
                        if (!bits) { word = *counts++; bits = 32; }
                        digit = word & 15;
                        left += digit;
                        word >>= 4;
                        bits -= 4;
                    } while (digit == Layout::continuation);
                    ++group;
                }
                --left;
                rows[size++] = row.unpack((bin << 16) | ((group - 1) << 4));
            }
            f(std::span<const Second>(rows.data(), size));
        });
    }
};

// The initial table is gone before the memory peak. Keep its aligned
// eight-byte rows so every match key can read them directly.
template<>
class MatchTable<Xs> : public Table<Xs> {
    unsigned shift_;
public:
    using RowType = Xs;
    using Block = std::span<const Xs>;
    explicit MatchTable(Layout const& layout, unsigned query_bins = 0, unsigned query_regions = 1)
        : Table<Xs>(layout, query_bins ? layout.query_rows : layout.n,
                    query_bins ? query_bins : layout.buckets, query_bins ? query_regions : Layout::regions),
          shift_(layout.k - layout.bucket_bits) {}

    template<bool Query = false>
    void append(RowPool& pool, unsigned lane, Xs row)
    {
        Table<Xs>::append<Query>(pool, lane, row.info >> shift_, row);
    }

    template<class F>
    void blocks(unsigned bin, F&& f) const { visit(bin, f); }

    static Xs decode(Xs row) { return row; }
};

// The containing sort bucket supplies the high bits. At most 45 bits vary.
class Fragments {
    using Stored = std::array<unsigned char, 6>;
    Table<Stored> rows_;
    unsigned shift_;
public:
    explicit Fragments(Layout const& layout)
        : rows_(layout, layout.bound, layout.buckets, layout.fragment_regions()),
          shift_(2 * layout.k - layout.bucket_bits) {}

    void append(RowPool& pool, unsigned lane, uint64_t value)
    {
        Stored data;
        std::memcpy(data.data(), &value, 6);
        rows_.append(pool, lane, unsigned(value >> shift_), data);
    }

    uint32_t size() const { return rows_.size(); }
    uint32_t size(unsigned bin) const { return rows_.size(bin); }
    void reset(RowPool& pool) { rows_.reset(pool); }
    void discard(unsigned first, unsigned end) { rows_.discard(first, end); }

    template<class F>
    void visit(unsigned bin, F&& f) const
    {
        const auto high = uint64_t(bin) << shift_;
        rows_.visit(bin, [&](auto block) {
            uint64_t values[Layout::max_block];
            unsigned count = 0;
            for (auto const& data : block) {
                uint32_t low;
                uint16_t mid;
                std::memcpy(&low, data.data(), 4);
                std::memcpy(&mid, data.data() + 4, 2);
                values[count++] = high | (uint64_t(mid) << 32) | low;
            }
            f(std::span<const uint64_t>(values, count));
        });
    }
};

// Encode consecutive successful T3 pairs together before scattering the
// resulting fragments to their sort buckets.
struct alignas(64) FragmentBatch {
    static constexpr unsigned width = 16;
    uint64_t values[width];
    unsigned count = 0;

    void flush(ProofFragmentCodec const& codec, Fragments& output, RowPool& pool, unsigned lane)
    {
        for (unsigned i = 0; i < count; ++i) values[i] = codec.encode(values[i]);
        for (unsigned i = 0; i < count; ++i) output.append(pool, lane, values[i]);
        count = 0;
    }
};

template<class Row>
class RightIndex {
public:
    RightIndex(uint32_t heads, uint32_t capacity)
        : heads_(std::make_unique_for_overwrite<uint32_t[]>(heads)),
          nodes_(std::make_unique_for_overwrite<Row[]>(capacity)), head_count_(heads), capacity_(capacity) {}

    // A query admitted by the exact bitmap has a match in this bin. Put
    // that first row at the target itself, avoiding a dependent load for
    // every query. Only duplicates need links into the rest of the tile.
    template<class Input>
    bool build_direct(Input const& input, unsigned bin, Work& work)
    {
        if (capacity_ <= head_count_) return false;
        // Reuse the ordinary index as an occupancy bitmap during the build.
        std::fill_n(heads_.get(), (head_count_ + 31) / 32, 0);
        uint32_t filled = head_count_;
        unsigned blocks_seen = 0;
        bool overflow = false;
        input.visit(bin, [&](auto block) {
            if (overflow) return;
            if (!(blocks_seen++ % 16)) work.poll();
            for (auto row : block) {
                const auto slot = row.info & (head_count_ - 1);
                auto& word = heads_[slot / 32];
                const auto bit = uint32_t{1} << (slot % 32);
                row.info = 0;
                if (word & bit) {
                    if (filled == capacity_) { overflow = true; return; }
                    nodes_[filled++] = nodes_[slot];
                    row.info = filled;
                }
                word |= bit;
                nodes_[slot] = row;
            }
        });
        // Nothing has been emitted yet. A skewed bin can be replayed in tiles.
        return !overflow;
    }

    // Each tile retains all rows with the same target, including duplicates.
    template<class Input, class F>
    void tiles(Input const& input, unsigned bin, uint32_t base, uint32_t target_mask,
               Work& work, F&& consume)
    {
        std::fill_n(heads_.get(), head_count_, 0);
        uint32_t filled = 0;
        unsigned blocks_seen = 0;
        input.visit(bin, [&](auto block) {
            if (!(blocks_seen++ % 16)) work.poll();
            for (auto row : block) {
                if ((row.info & ~target_mask) != base) continue;
                if (filled == capacity_) {
                    consume();
                    std::fill_n(heads_.get(), head_count_, 0);
                    filled = 0;
                }
                auto& head = heads_[row.info & (head_count_ - 1)];
                row.info = head;
                nodes_[filled++] = row;
                head = filled;
            }
        });
        if (filled) consume();
    }

    // Probe independent targets together. Walk one link per query per
    // pass, retaining only queries with more matches in this tile.
    template<class F>
    void probe(auto rows, bool direct, F&& emit) const
    {
        struct Match { unsigned left; uint32_t right; };
        constexpr unsigned width = 128;
        Match pending[width];
        const auto mask = head_count_ - 1;
        for (size_t offset = 0; offset < rows.size(); offset += width) {
            const auto count = std::min<size_t>(width, rows.size() - offset);
            unsigned live = 0;
            if (direct) {
                for (unsigned i = 0; i < count; ++i) {
#if defined(__GNUC__) || defined(__clang__)
                    if (i + 8 < count) __builtin_prefetch(&nodes_[rows[offset + i + 8].info & mask]);
#endif
                    const auto& row = nodes_[rows[offset + i].info & mask];
                    pending[live] = {i, row.info};
                    live += row.info != 0;
                    emit(rows[offset + i], row);
                }
            } else {
                for (unsigned i = 0; i < count; ++i) {
                    const auto id = heads_[rows[offset + i].info & mask];
                    pending[live] = {i, id};
                    live += id != 0;
                }
            }
            while (live) {
                unsigned next = 0;
                for (unsigned i = 0; i < live; ++i) {
                    const auto entry = pending[i];
                    const auto& row = nodes_[entry.right - 1];
                    pending[next] = {entry.left, row.info};
                    next += row.info != 0;
                    emit(rows[offset + entry.left], row);
                }
                live = next;
            }
        }
    }

    template<class F>
    void visit(uint32_t target, F&& emit) const
    {
        for (auto id = heads_[target & (head_count_ - 1)]; id; ) {
            const auto& row = nodes_[id - 1];
            emit(row);
            id = row.info;
        }
    }
private:
    std::unique_ptr<uint32_t[]> heads_;
    std::unique_ptr<Row[]> nodes_;
    uint32_t head_count_, capacity_;
};

// The first section probed on the right is the last one hashed on the
// left. Its 16-bit slot is only used on the right. Keep just the 56
// metadata bits until the final left pass, saving about 128 MiB at k28.
struct LeftKey {
    std::array<uint8_t, 7> bytes;

    friend uint64_t meta(LeftKey const& key)
    {
        uint32_t low, high;
        std::memcpy(&low, key.bytes.data(), 4);
        std::memcpy(&high, key.bytes.data() + 3, 4);
        return low | (uint64_t(high) << 24);
    }

    First decode() const
    {
        const auto value = meta(*this);
        return {0, uint32_t(value), uint32_t(value >> 32)};
    }
};

inline std::unique_ptr<Table<LeftKey>> keep_left_keys(Layout const& layout, Work& work, RowPool& pool,
                                                       MatchTable<First>& input, unsigned section)
{
    const auto bins = layout.buckets / 4;
    const auto quarter = bins / 4;
    auto keys = std::make_unique<Table<LeftKey>>(layout, layout.bound, bins, 4);
    // Return each source region before copying the next. There is no
    // overlap with right readers at this barrier.
    for (unsigned region = 0; region < 4; ++region) {
        work.parallel(quarter, [&](unsigned lane, size_t i) {
            const auto bin = region * quarter + unsigned(i);
            unsigned blocks_seen = 0;
            input.blocks(section * bins + bin, [&](auto block) {
                if (!(blocks_seen++ % 64)) work.poll();
                std::array<LeftKey, Layout::max_block> data;
                size_t count = 0;
                for (auto const& row : block) {
                    const uint64_t value = meta(row);
                    std::memcpy(data[count++].bytes.data(), &value, 7);
                }
                keys->append(pool, lane, bin, std::span<const LeftKey>(data.data(), count));
            });
        });
        input.release(pool, section * 4 + region, section * 4 + region + 1);
    }
    return keys;
}

// A partial final match walks a contiguous path through the same cycle.
// The first right section is never needed as a left section on that path.
struct MatchRange { unsigned first = 0, end = 4; };

template<unsigned Stage, class Input, class Output, class Hash>
void match(Layout& layout, PlotProofParams const& params, Hash const& hashes,
           ProofCore& proof, Work& work, RowPool& pool, Input& input, Output& output,
           MatchRange steps = {})
{
    if (steps.first >= steps.end || steps.end > 4 || (Stage != 3 && (steps.first || steps.end != 4)))
        throw std::logic_error("invalid CPU matching section range");
    using Row = typename Input::RowType;
    const unsigned shift = layout.k - layout.bucket_bits;
    const unsigned section_bins = layout.buckets / params.get_num_sections();
    const unsigned keys = unsigned(params.get_num_match_keys(Stage));
    const unsigned target_bits = unsigned(params.get_num_match_target_bits(Stage));
    const uint32_t mask = (uint32_t{1} << target_bits) - 1;
    const unsigned query_bins = std::max(1u, section_bins / keys);
    const unsigned head_count = std::min(layout.heads, mask + 1);
    const unsigned extra = Stage == 1 ? params.get_strength() - 2 : 0;
    const unsigned target_rounds = AES_MATCHING_TARGET_ROUNDS << extra;
    const unsigned pair_rounds = AES_PAIRING_ROUNDS << extra;
    // Allocate on the caller, before starting the probes. A lane only
    // touches its own pages, without growing a heap arena on each thread.
    const auto indexes = std::min(layout.lanes, query_bins);
    std::vector<RightIndex<Row>> scratch;
    scratch.reserve(indexes);
    for (unsigned i = 0; i < indexes; ++i)
        scratch.emplace_back(head_count, query_bins == 1 ? 2 * head_count : layout.right_tile);
    std::vector<PairBatch<Stage, Row, Hash>> pairs(layout.lanes);
    std::vector<FragmentBatch> fragments;
    if constexpr (Stage == 3) fragments.resize(layout.lanes);
    auto flush = [&](unsigned lane) {
        pairs[lane].flush(hashes, layout.k, keys - 1, pair_rounds, [&](auto result) {
            if constexpr (Stage == 3) {
                auto& packed = fragments[lane];
                packed.values[packed.count++] = result;
                if (packed.count == FragmentBatch::width)
                    packed.flush(proof.fragment_codec, output, pool, lane);
            } else {
                output.append(pool, lane, result);
            }
        });
    };
    auto add_pair = [&](unsigned lane, Row left, Row right) {
        auto& batch = pairs[lane];
        batch.add(left, right, layout.k);
        if (batch.count == Hash::width) flush(lane);
    };

    constexpr bool pack_second = std::is_base_of_v<DenseSecondTable, Output>;
    constexpr bool rebuild = requires { input.prepare_right(pool, work, 0u, 0u); };
    constexpr bool save_keys = pack_second && !rebuild;
    // New T2 output can open a partial block in every destination bin.
    // Return query slabs during the probe so that burst doesn't have to
    // fit alongside a full wave. Keep enough bins to occupy all lanes.
    const unsigned query_regions = pack_second && query_bins >= 4 * layout.lanes ? 4 : 1;
    const unsigned region_bins = query_bins / query_regions;
    std::unique_ptr<MatchTable<Row>> queries;
    std::vector<uint64_t> present;
    if (query_bins > 1) {
        queries = std::make_unique<MatchTable<Row>>(layout, query_bins, query_regions);
        present.resize(size_t(mask) / 64 + 1);
    }
    // Traverse the four-section cycle backwards, using a section on
    // the left before retiring its right-hand keys. The first right
    // section is also the final left section and must live until then.
    if (params.get_num_sections() != 4) throw std::logic_error("unexpected CPU matching section count");
    std::unique_ptr<Table<LeftKey>> saved;
    unsigned section = 0;
    for (unsigned step = 0; step < steps.first; ++step) section = proof.inverse_matching_section(section);
    for (unsigned step = steps.first; step < steps.end; ++step) {
        const bool last_keys = save_keys && step == 3;
        std::vector<typename Input::Block> left;
        std::vector<std::span<const LeftKey>> keys_only;
        auto block_rows = layout.block;
        if (last_keys) keys_only.reserve(layout.blocks(layout.bound, section_bins));
        else {
            // The compact left section spans all X bins, using the
            // smaller pending blocks. Size both the directory and each
            // wave of queries for the rows we will actually visit.
            bool compact = false;
            if constexpr (requires { input.compact_left(section); }) compact = input.compact_left(section);
            auto const source = compact ? layout.pending_layout() : layout;
            block_rows = source.block;
            left.reserve(source.blocks(layout.bound / plot_format::sections,
                compact ? layout.storage_bins : layout.storage_bins / plot_format::sections));
        }
        std::array<size_t, 4> region_ends{};
        for (unsigned i = 0; i < section_bins; ++i) {
            if (last_keys) saved->visit(i, [&](auto block) { keys_only.push_back(block); });
            else input.blocks(section * section_bins + i, [&](auto block) { left.push_back(block); });
            region_ends[i * 4 / section_bins] = left.size() + keys_only.size();
        }
        const auto blocks = region_ends.back();
        unsigned retired = 0;
        auto targets = [&](size_t first, size_t count, unsigned key, auto&& emit) {
            // Smaller blocks otherwise require several times as many queue
            // claims and cancellation checks for the same number of rows.
            // Keep the original row bound and enough tasks for short waves.
            const auto blocks_per_task = std::clamp<size_t>(count / (8 * layout.lanes), 8,
                std::min(32u, 8 * Layout::max_block / block_rows));
            work.parallel((count + blocks_per_task - 1) / blocks_per_task, [&](unsigned lane, size_t task) {
                const auto start = task * blocks_per_task;
                for (size_t i = start; i < std::min(count, start + blocks_per_task); ++i) {
                    if (i == start || (Stage == 1 && params.get_strength() > 8)) work.poll();
                    if constexpr (save_keys) {
                        if (last_keys) {
                            hashes.template targets<Stage>(keys_only[first + i], proof, key, target_rounds, mask, present,
                                [&](LeftKey const& row, uint32_t target) { emit(lane, row.decode(), target); });
                            continue;
                        }
                    }
                    auto probe = [&](auto block, auto decode) {
                        hashes.template targets<Stage>(block, proof, key, target_rounds, mask, present,
                            [&](auto const& row, uint32_t target) { emit(lane, decode(row), target); });
                    };
                    const auto block = left[first + i];
                    if constexpr (rebuild) input.expand(block, [&](auto keys) { probe(keys, Input::decode); });
                    else if constexpr (requires { block.visit(probe); }) block.visit(probe);
                    else probe(block, Input::decode);
                }
            });
        };
        const unsigned right_section = proof.matching_section(section);
        for (unsigned key = 0; key < keys; ++key) {
            // During the final section the last left rows still coexist
            // with most of T2. Pack halfway through it as well.
            if constexpr (pack_second)
                if (step == 3 && key == keys / 2) output.pack(pool, work);
            const uint32_t base = (right_section * keys + key) << target_bits;
            const unsigned first_bin = base >> shift;
            const unsigned region = right_section * 4 + key * 4 / keys;
            const bool release = step || steps.end < 4;
            if constexpr (rebuild) {
                // Above strength 2, several keys share one region. Rebuild
                // once using the same pairing rounds as T1, retire the
                // source and keep the index through the region's last key.
                if (key * 4 % keys == 0) {
                    input.prepare_right(pool, work, first_bin, AES_PAIRING_ROUNDS << (params.get_strength() - 2));
                    if (release) input.release(pool, region, region + 1);
                }
            }
            auto retire = [&] {
                if constexpr (rebuild) input.retire_right(pool, region, key, keys);
                else if (release && (key + 1) * 4 % keys == 0) input.release(pool, region, region + 1);
            };
            // A single index can be shared read-only. Larger buckets
            // use successive tiles without allocating a query table.
            auto probe_shared = [&](size_t first) {
                auto& index = scratch.front();
                for (unsigned bin = 0; bin < query_bins; ++bin) {
                    index.tiles(input, first_bin + bin, base, mask, work, [&] {
                        targets(first, blocks - first, key, [&](unsigned lane, Row row, uint32_t target) {
                            if ((target >> shift) == bin)
                                index.visit(target, [&](Row right) { add_pair(lane, row, right); });
                        });
                    });
                }
            };
            if (!queries) {
                probe_shared(0);
                retire();
                continue;
            }
            // Mark every target across the right index's tiles before storing
            // left queries. Each right bin owns disjoint bitmap words.
            std::fill(present.begin(), present.end(), uint64_t{0});
            work.parallel(query_bins, [&](unsigned, size_t bin) {
                unsigned blocks_seen = 0;
                input.visit(first_bin + unsigned(bin), [&](auto block) {
                    if (!(blocks_seen++ % 16)) work.poll();
                    for (auto const& row : block) {
                        const auto target = row.info & mask;
                        present[target / 64] |= uint64_t{1} << (target % 64);
                    }
                });
            });
            // Each wave accepts at most one query per left row. After
            // filtering, fill remaining space before rebuilding the index.
            for (size_t first = 0; first < blocks;) {
                const auto capacity = queries->available_rows(pool.available());
                // Leave room for matched output. T2 expands nine-byte
                // queries into thirteen-byte rows before packing. Narrow
                // waves have to retain every query until the probe ends.
                uint64_t rows;
                if constexpr (pack_second) rows = query_regions > 1 ? capacity / 2 : capacity * 2 / 5;
                else if constexpr (Stage == 2) rows = capacity * 3 / 5;
                else if constexpr (Stage == 3) rows = capacity * 3 / 4;
                else rows = capacity * 2 / 3;
                // Under extreme skew, rebuilding every right index for
                // one left block at a time can take longer than scanning
                // the remaining left blocks once per bin.
                if (rows < block_rows * query_bins) {
                    probe_shared(first);
                    break;
                }
                const size_t limit = std::min<uint64_t>(rows, layout.query_rows);
                const size_t start = first;
                while (first < blocks) {
                    const size_t remaining = (limit - queries->size()) / block_rows;
                    if (!remaining || (first != start && remaining < layout.lanes && remaining < blocks - first))
                        break;
                    const auto count = std::min(remaining, blocks - first);
                    targets(first, count, key, [&](unsigned lane, Row row, uint32_t target) {
                        row.info = target;
                        queries->template append<true>(pool, lane, row);
                    });
                    first += count;
                }
                // No later key will read these blocks. Retire each quarter
                // as soon as its targets have been copied into the queries.
                if (step + 1 == steps.end && key + 1 == keys) {
                    while (retired < 4 && first >= region_ends[retired]) {
                        if (last_keys) saved->release(pool, retired, retired + 1);
                        else input.release(pool, section * 4 + retired, section * 4 + retired + 1);
                        ++retired;
                    }
                }
                auto probe_bin = [&](unsigned lane, unsigned bin) {
                    auto& index = scratch[lane];
                    const auto right_bin = first_bin + bin;
                    const bool direct = index.build_direct(input, right_bin, work);
                    auto probe = [&] {
                        unsigned blocks_seen = 0;
                        queries->visit(bin, [&](auto block) {
                            if (!(blocks_seen++ % 16)) work.poll();
                            index.probe(block, direct, [&](Row row, Row right) { add_pair(lane, row, right); });
                        });
                    };
                    if (direct) probe();
                    else index.tiles(input, right_bin, base, mask, work, probe);
                };
                for (unsigned region = 0; region < query_regions; ++region) {
                    work.parallel(region_bins, [&](unsigned lane, size_t bin) {
                        probe_bin(lane, region * region_bins + unsigned(bin));
                    });
                    if (region + 1 < query_regions) queries->release(pool, region, region + 1);
                }
                queries->reset(pool);
            }
            retire();
        }
        if (step + 1 == steps.end && retired < 4) {
            if (last_keys) saved->release(pool, retired, 4);
            else input.release(pool, section * 4 + retired, section * 4 + 4);
        }
        if constexpr (pack_second)
            if (step != 3) output.pack(pool, work);
        if constexpr (save_keys)
            if (!step) saved = keep_left_keys(layout, work, pool, input, right_section);
        section = proof.inverse_matching_section(section);
    }
    for (unsigned lane = 0; lane < layout.lanes; ++lane) {
        if (pairs[lane].count) flush(lane);
        if constexpr (Stage == 3) fragments[lane].flush(proof.fragment_codec, output, pool, lane);
    }
    if constexpr (pack_second) output.pack(pool, work);
    output.size();
}

inline void sort_fragments(Fragments const& table, unsigned bin, std::span<uint64_t> values,
                           uint64_t* temp, unsigned bits, Work& work)
{
    if (values.empty()) return;
    if (values.size() == 1) {
        table.visit(bin, [&](auto block) { values[0] = block.front(); });
        return;
    }
    // Keep pathological buckets inside the same grant as ordinary
    // buckets. The usual radix pass needs a second equally sized span.
    if (!temp) {
        size_t next = 0;
        table.visit(bin, [&](auto block) {
            std::copy(block.begin(), block.end(), values.begin() + next);
            next += block.size();
        });
        work.poll();
        std::sort(values.begin(), values.end());
        return;
    }
    // Bucket selection leaves at most 45 varying bits at k28. Count every
    // digit in one pass over the blocks, then scatter straight from them.
    constexpr unsigned width = 9, radix = 1u << width, passes = 5;
    if (bits > width * passes) throw std::length_error("CPU fragment bucket exceeds radix sort width");
    std::array<std::array<uint32_t, radix>, passes> counts{};
    unsigned seen = 0;
    table.visit(bin, [&](auto block) {
        if (!(seen++ % 256)) work.poll();
        for (auto word : block) {
            for (auto& offsets : counts) {
                ++offsets[word & (radix - 1)];
                word >>= width;
            }
        }
    });
    // Place the last pass in the consumer's buffer for either pass count.
    uint64_t* from = values.data();
    uint64_t* to = temp;
    if (((bits + width - 1) / width) % 2) std::swap(from, to);
    unsigned shift = 0;
    for (auto& offsets : counts) {
        if (shift >= bits) break;
        work.poll();
        uint32_t sum = 0;
        for (auto& n : offsets) { const auto count = n; n = sum; sum += count; }
        if (!shift) {
            table.visit(bin, [&](auto block) {
                if (!(seen++ % 256)) work.poll();
                for (auto word : block) to[offsets[word & (radix - 1)]++] = word;
            });
        } else {
            for (size_t i = 0; i < values.size(); ++i)
                to[offsets[(from[i] >> shift) & (radix - 1)]++] = from[i];
        }
        std::swap(from, to);
        shift += width;
    }
}

template<unsigned Width, class Output>
void generate_xs(Layout const& layout, HashBatch<Width> const& hashes, Work& work, RowPool& pool, Output& xs)
{
    constexpr unsigned tile = 8192;
    static_assert(tile % Width == 0);
    work.parallel(layout.n / tile, [&](unsigned lane, size_t part) {
        work.poll();
        for (uint32_t x = uint32_t(part) * tile; x < (part + 1) * tile; x += Width) {
            typename HashBatch<Width>::States states;
            for (unsigned i = 0; i < Width; ++i)
                states[i] = rx_set_int_vec_i128(0, 0, 0, int32_t(x + i));
            hashes.hash(states, AES_G_ROUNDS);
            for (unsigned i = 0; i < Width; ++i) {
                const uint32_t info = uint32_t(rx_vec_i128_x(states[i])) & (layout.n - 1);
                xs.append(pool, lane, Xs{info, x + i});
            }
        }
    });
}

template<unsigned Width>
std::unique_ptr<Fragments> generate_tables(Layout& layout, PlotProofParams const& params, Work& work)
{
    ProofCore proof(params);
    const HashBatch<Width> hashes(params.get_plot_id());
    RowPool pool(layout);
    auto xs = std::make_unique<MatchTable<Xs>>(layout);
    generate_xs(layout, hashes, work, pool, *xs);
    auto t1 = std::make_unique<MatchTable<First>>(layout);
    match<1>(layout, params, hashes, proof, work, pool, *xs, *t1);
    xs.reset();
    std::unique_ptr<Fragments> fragments;
    auto finish = [&](auto&& t2) {
        match<2>(layout, params, hashes, proof, work, pool, *t1, t2);
        t1.reset();
        fragments = std::make_unique<Fragments>(layout);
        match<3>(layout, params, hashes, proof, work, pool, t2, *fragments);
    };
    if (layout.dense) finish(DenseSecondTable(layout));
    else finish(MatchTable<Second>(layout));
    if (pool.fallback()) layout.pages = TablePages::system;
    return fragments;
}

template<class F>
auto with_hash_width(F&& produce)
{
#ifdef XCHPLOT2_CPU_VAES
    // The compiler checks OS support for the corresponding register file.
    unsigned eax, ebx, ecx, edx;
    if (__builtin_cpu_supports("avx2") && __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) &&
        (ecx & bit_VAES)) {
        if (__builtin_cpu_supports("avx512f")) return produce.template operator()<32>();
        return produce.template operator()<16>();
    }
#undef XCHPLOT2_CPU_VAES
#endif
    return produce.template operator()<8>();
}

using SortedRun = std::vector<SortedBin>;

// Each earlier run has reserved a prefix in the sorted tail. Merge
// in place, then release the bin before the consumer receives a tile.
inline void merge_saved(std::vector<SortedRun>& saved, unsigned bin, unsigned bits,
                        std::span<uint64_t> values, size_t first, Work& work)
{
    for (auto it = saved.rbegin(); it != saved.rend(); ++it) {
        auto& prior = (*it)[bin];
        if (!prior.count) continue;
        work.poll();
        first -= prior.count;
        prior.merge(uint64_t(bin) << bits, values.subspan(first));
        prior = {};
    }
}

} // namespace detail

// Owns the final table until collect or visit consumes it. A visited window
// remains valid only until its callback returns.
class FragmentBuckets {
public:
    FragmentBuckets(Layout layout, std::unique_ptr<detail::Fragments> rows, uint64_t sort_limit = UINT64_MAX,
                    std::vector<detail::SortedRun> saved = {})
        : layout_(layout), rows_(std::move(rows)), offsets_(layout.buckets + 1),
          sort_budget_(std::min(sort_limit, layout.sort_budget())), saved_(std::move(saved))
    {
        for (unsigned bin = 0; bin < layout_.buckets; ++bin) {
            const size_t live = rows_->size(bin);
            largest_live_ = std::max(largest_live_, live);
            offsets_[bin + 1] = offsets_[bin] + live;
            for (auto const& run : saved_) offsets_[bin + 1] += run[bin].count;
        }
        if (size() > layout_.bound) throw std::length_error("CPU table exceeds admitted row count");
    }

    size_t size() const { return offsets_.back(); }

    // The generator and sorter start separate teams. Each can lose
    // helpers independently without changing the admitted layout.
    unsigned generation_lanes = 0, sort_lanes = 0;

    uint64_t maximum() const
    {
        const auto last = std::lower_bound(offsets_.begin(), offsets_.end(), size());
        uint64_t value = 0;
        if (last != offsets_.begin()) {
            const auto bin = unsigned(last - offsets_.begin() - 1);
            rows_->visit(bin, [&](auto block) { value = std::max(value, *std::max_element(block.begin(), block.end())); });
            for (auto const& run : saved_) value = std::max(value, run[bin].maximum);
        }
        return value;
    }

    unsigned window_bins() const { return layout_.buckets / 16; }

    // A window must end on both a sort-bucket and a consumer chunk
    // boundary. Raw file chunks can span several small-k sort buckets.
    // Allow for both sort rows and any additional per-row encoder scratch.
    unsigned destination_window(uint64_t bytes, uint64_t chunk_range = 1, unsigned encoder_bytes = 0) const
    {
        if (bytes > sort_budget_) return 0;
        const auto capacity = (sort_budget_ - bytes) / (2 * sizeof(uint64_t) + encoder_bytes);
        const auto bucket_range = uint64_t{1} << (2 * layout_.k - layout_.bucket_bits);
        const auto minimum = unsigned(std::max(uint64_t{1}, chunk_range / bucket_range));
        for (auto bins = std::max(minimum, window_bins()); bins >= minimum; bins /= 2)
            if (largest_window(bins) <= capacity) return bins;
        return 0;
    }

    template<class F>
    void visit(unsigned bins, std::function<void()> const& check, F&& consume)
    {
        visit_parallel(bins, check, [&](auto window, auto&) { consume(window); });
    }

    // The sort team is idle between windows. A packer holding the same
    // CPU lease may use it without allocating or acquiring another team.
    template<class F>
    void visit_parallel(unsigned bins, std::function<void()> const& check, F&& consume)
    {
        detail::Work work(layout_.lanes, check);
        const auto capacity = largest_window(bins);
        if (capacity > sort_budget_ / sizeof(uint64_t))
            throw std::length_error("CPU fragment window exceeds the sort budget");
        auto values = std::make_unique_for_overwrite<uint64_t[]>(capacity);
        const size_t available = sort_budget_ / sizeof(uint64_t) - capacity;
        // A lane only sorts one live bin at a time. Saved runs are already
        // sorted and merge in place. For a skewed bin that cannot fit on
        // every lane, keep the disjoint slices of the original window.
        const size_t space = std::min(capacity, available);
        const auto lanes = std::min(layout_.lanes, bins);
        const bool per_lane = largest_live_ <= space / lanes;
        const size_t scratch = per_lane ? lanes * largest_live_ : space;
        const auto region_bins = layout_.buckets / layout_.fragment_regions();
        auto temp = std::make_unique_for_overwrite<uint64_t[]>(scratch);
        for (unsigned first = 0; first < layout_.buckets; first += bins) {
            auto window = std::span(values.get(), offsets_[first + bins] - offsets_[first]);
            work.parallel(bins, [&](unsigned lane, size_t i) {
                const auto bin = first + i;
                const auto begin = offsets_[bin] - offsets_[first];
                auto rows = window.subspan(begin, offsets_[bin + 1] - offsets_[bin]);
                const auto offset = per_lane ? lane * largest_live_ : begin;
                auto tile = per_lane || offset + rows.size() <= scratch ? temp.get() + offset : nullptr;
                sort_bin(unsigned(bin), rows, tile, work);
            });
            // The writer may retain each completed chunk. Release its
            // source pages before handing over the last window in a region.
            const auto region = first / region_bins;
            const auto end = (first + bins) / region_bins;
            if (region != end) rows_->discard(region, end);
            if (!window.empty()) {
                work.poll();
                consume(std::span<const uint64_t>(window), work);
            }
        }
        sort_lanes = std::min(work.lanes(), bins);
        rows_.reset();
        work.poll();
    }

    std::vector<uint64_t> collect(std::function<void()> const& check)
    {
        detail::Work work(layout_.lanes, check);
        work.poll();
        if (size() + layout_.sort_scratch() > sort_budget_ / sizeof(uint64_t))
            throw std::length_error("CPU member needs more RAM for a full raw sort");
        std::vector<uint64_t> result(size());
        const size_t scratch = std::min<size_t>(largest_live_, layout_.sort_scratch() / layout_.lanes);
        auto temp = std::make_unique_for_overwrite<uint64_t[]>(scratch * layout_.lanes);
        work.parallel(layout_.buckets, [&](unsigned lane, size_t bin) {
            auto rows = std::span(result).subspan(offsets_[bin], offsets_[bin + 1] - offsets_[bin]);
            if (rows.empty()) return;
            auto tile = largest_live_ <= scratch || rows.size() <= scratch ? temp.get() + lane * scratch : nullptr;
            sort_bin(unsigned(bin), rows, tile, work);
        });
        sort_lanes = std::min(work.lanes(), layout_.buckets);
        rows_.reset();
        work.poll();
        return result;
    }

private:
    void sort_bin(unsigned bin, std::span<uint64_t> values, uint64_t* temp, detail::Work& work)
    {
        const auto bits = layout_.k * 2 - layout_.bucket_bits;
        size_t first = 0;
        for (auto const& run : saved_) first += run[bin].count;
        detail::sort_fragments(*rows_, bin, values.subspan(first), temp, bits, work);
        detail::merge_saved(saved_, bin, bits, values, first, work);
    }

    size_t largest_window(unsigned bins) const
    {
        if (!bins || layout_.buckets % bins) throw std::invalid_argument("invalid CPU fragment window width");
        size_t largest = 0;
        for (unsigned i = 0; i < layout_.buckets; i += bins)
            largest = std::max(largest, offsets_[i + bins] - offsets_[i]);
        return largest;
    }

    Layout layout_;
    std::unique_ptr<detail::Fragments> rows_;
    std::vector<size_t> offsets_;
    size_t largest_live_ = 0;
    uint64_t sort_budget_;
    std::vector<detail::SortedRun> saved_;
};

inline FragmentBuckets generate_buckets(PlotProofParams const& params, unsigned threads, uint64_t ram_bytes,
                                        std::function<void()> const& check = {}, bool fixed_threads = false)
{
    ScopedPlotPlacement placement(unsigned(params.get_k()), params.get_strength(), threads, ram_bytes, fixed_threads);
    auto& layout = placement.layout;
    detail::Work work(layout.lanes, check);
    work.poll();
    auto fragments = detail::with_hash_width([&]<unsigned Width> {
        return detail::generate_tables<Width>(layout, params, work);
    });
    placement.finish(work.lanes());
    FragmentBuckets buckets(layout, std::move(fragments));
    buckets.generation_lanes = work.lanes();
    return buckets;
}

inline std::vector<uint64_t> generate(PlotProofParams const& params, unsigned threads, uint64_t ram_bytes,
                                      std::function<void()> const& check = {}, bool fixed_threads = false)
{
    return generate_buckets(params, threads, ram_bytes, check, fixed_threads).collect(check);
}

} // namespace pos2gpu::cpu
