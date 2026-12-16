// Native C++20 CPU producer using pos2-chip's AES rounds, parameters and fragment codec.
// Keep the implementation with the callers that already include those headers.
#pragma once

#include "host/CpuTableStorage.hpp"
#include "host/JoiningThread.hpp"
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
#include <span>
#include <stdexcept>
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
        const auto active = unsigned(std::min<size_t>(lanes_, count));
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
        // Grow lazily on the calling thread, after the member's CPU placement
        // is set. A narrow phase can leave surplus lanes asleep.
        threads_.reserve(active - 1);
        while (threads_.size() < active - 1)
            threads_.emplace_back([this, lane = unsigned(threads_.size() + 1)] { worker(lane); });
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
        while (rows.size() >= width) {
            States states;
            for (unsigned i = 0; i < width; ++i) {
                const uint64_t value = meta(rows[i]);
                states[i] = rx_set_int_vec_i128(int32_t(value >> 32), int32_t(value), int32_t(match_key), Stage);
            }
            hash(states, rounds);
            if (present.empty()) {
                for (unsigned i = 0; i < width; ++i)
                    emit(rows[i], uint32_t(rx_vec_i128_x(states[i])) & mask);
            } else {
                // Check independent bitmap words together, then append just
                // the matching queries in their original order.
                uint32_t targets[width];
                uint32_t passing = 0;
                for (unsigned i = 0; i < width; ++i) {
                    targets[i] = uint32_t(rx_vec_i128_x(states[i])) & mask;
                    passing |= uint32_t(contains(targets[i])) << i;
                }
                for (; passing; passing &= passing - 1) {
                    const unsigned i = std::countr_zero(passing);
                    emit(rows[i], targets[i]);
                }
            }
            rows = rows.subspan(width);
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

    template<bool Filter>
    __attribute__((target("avx2,vaes")))
    uint32_t hash_pairs(States& states, unsigned rounds, uint32_t filter) const
    {
        const auto first = _mm256_broadcastsi128_si256(first_);
        const auto second = _mm256_broadcastsi128_si256(second_);
        __m256i pairs[width / 2];
        for (unsigned i = 0; i < width / 2; ++i)
            pairs[i] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(states + 2 * i));
        for (unsigned round = 0; round < rounds; ++round) {
            for (auto& pair : pairs) pair = _mm256_aesenc_epi128(pair, first);
            for (auto& pair : pairs) pair = _mm256_aesenc_epi128(pair, second);
        }
        for (unsigned i = 0; i < width / 2; ++i)
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(states + 2 * i), pairs[i]);
        if constexpr (!Filter) return 0;
        const auto mask = _mm256_set1_epi32(filter);
        uint32_t result = 0;
        // Collect the fourth word of each AES state, even states first.
        // Restore row order before using the bit mask as an index.
        for (unsigned i = 0; i < width / 2; i += 4) {
            const auto a = _mm256_unpackhi_epi32(pairs[i], pairs[i + 1]);
            const auto b = _mm256_unpackhi_epi32(pairs[i + 2], pairs[i + 3]);
            const auto w = _mm256_unpackhi_epi64(a, b);
            const auto v = _mm256_permutevar8x32_epi32(w, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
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
    using Block = std::span<const Stored>;
    static_assert(sizeof(Block) <= 16);

    explicit MatchTable(Layout const& layout)
        : split_(layout.storage_bins / layout.buckets), shift_(layout.k - std::countr_zero(layout.storage_bins)),
          rows_(layout, layout.bound, layout.storage_bins, Layout::regions) {}

    void append(RowPool& pool, unsigned lane, Row row)
    {
        rows_.append(pool, lane, row.info >> shift_, Stored::pack(row));
    }

    uint32_t size() const { return rows_.size(); }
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
                std::array<Row, Layout::max_block> rows;
                unsigned count = 0;
                for (auto const& data : block) rows[count++] = data.unpack(data.match_value(i << shift_));
                f(std::span<const Row>(rows.data(), count));
            });
    }
};

// The initial table is gone before the memory peak. Keep its aligned
// eight-byte rows so every match key can read them directly.
template<>
class MatchTable<Xs> : public Table<Xs> {
    unsigned shift_;
public:
    using Block = std::span<const Xs>;
    explicit MatchTable(Layout const& layout)
        : Table<Xs>(layout, layout.n, layout.buckets, Layout::regions), shift_(layout.k - layout.bucket_bits) {}

    void append(RowPool& pool, unsigned lane, Xs row) { Table<Xs>::append(pool, lane, row.info >> shift_, row); }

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
        : rows_(layout, layout.bound, layout.buckets), shift_(2 * layout.k - layout.bucket_bits) {}

    void append(RowPool& pool, unsigned lane, uint64_t value)
    {
        Stored data;
        std::memcpy(data.data(), &value, 6);
        rows_.append(pool, lane, unsigned(value >> shift_), data);
    }

    uint32_t size() const { return rows_.size(); }
    uint32_t size(unsigned bin) const { return rows_.size(bin); }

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
    // A query admitted by the exact bitmap has a match in this bin. Put
    // that first row at the target itself, avoiding a dependent load for
    // every query. Only duplicates need links into the rest of the tile.
    bool build_direct(MatchTable<Row> const& input, unsigned bin, uint32_t heads, uint32_t capacity, Work& work)
    {
        if (capacity <= heads) return false;
        prepare(heads, capacity);
        // Reuse the ordinary index as an occupancy bitmap during the build.
        std::fill_n(heads_.begin(), (heads + 31) / 32, 0);
        uint32_t filled = heads;
        unsigned blocks_seen = 0;
        bool overflow = false;
        input.visit(bin, [&](auto block) {
            if (overflow) return;
            if (!(blocks_seen++ % 16)) work.poll();
            for (auto row : block) {
                const auto slot = row.info & (heads - 1);
                auto& word = heads_[slot / 32];
                const auto bit = uint32_t{1} << (slot % 32);
                row.info = 0;
                if (word & bit) {
                    if (filled == capacity) { overflow = true; return; }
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
    template<class F>
    void tiles(MatchTable<Row> const& input, unsigned bin, uint32_t base, uint32_t target_mask,
               uint32_t heads, uint32_t capacity, Work& work, F&& consume)
    {
        prepare(heads, capacity);
        std::fill(heads_.begin(), heads_.end(), 0);
        uint32_t filled = 0;
        unsigned blocks_seen = 0;
        input.visit(bin, [&](auto block) {
            if (!(blocks_seen++ % 16)) work.poll();
            for (auto row : block) {
                if ((row.info & ~target_mask) != base) continue;
                if (filled == capacity) {
                    consume();
                    std::fill(heads_.begin(), heads_.end(), 0);
                    filled = 0;
                }
                auto& head = heads_[row.info & (heads - 1)];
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
    void probe(std::span<const Row> rows, bool direct, F&& emit) const
    {
        struct Match { unsigned left; uint32_t right; };
        constexpr unsigned width = 128;
        Match pending[width];
        const auto mask = heads_.size() - 1;
        while (!rows.empty()) {
            const auto count = std::min<size_t>(width, rows.size());
            unsigned live = 0;
            if (direct) {
                for (unsigned i = 0; i < count; ++i) {
#if defined(__GNUC__) || defined(__clang__)
                    if (i + 8 < count) __builtin_prefetch(&nodes_[rows[i + 8].info & mask]);
#endif
                    const auto& row = nodes_[rows[i].info & mask];
                    pending[live] = {i, row.info};
                    live += row.info != 0;
                    emit(rows[i], row);
                }
            } else {
                for (unsigned i = 0; i < count; ++i) {
                    const auto id = heads_[rows[i].info & mask];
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
                    emit(rows[entry.left], row);
                }
                live = next;
            }
            rows = rows.subspan(count);
        }
    }

    template<class F>
    void visit(uint32_t target, F&& emit) const
    {
        for (auto id = heads_[target & (heads_.size() - 1)]; id; ) {
            const auto& row = nodes_[id - 1];
            emit(row);
            id = row.info;
        }
    }
private:
    void prepare(uint32_t heads, uint32_t capacity)
    {
        heads_.resize(heads);
        if (capacity > capacity_) {
            nodes_ = std::make_unique_for_overwrite<Row[]>(capacity);
            capacity_ = capacity;
        }
    }

    uint32_t capacity_ = 0;
    std::unique_ptr<Row[]> nodes_;
    std::vector<uint32_t> heads_;
};

template<unsigned Stage, class Row, class Output, class Hash>
void match(Layout& layout, PlotProofParams const& params, Hash const& hashes,
           ProofCore& proof, Work& work, RowPool& pool, MatchTable<Row>& input, Output& output)
{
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
    std::vector<RightIndex<Row>> scratch(layout.lanes);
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

    std::unique_ptr<Table<Row>> queries;
    std::vector<uint64_t> present;
    if (query_bins > 1) {
        queries = std::make_unique<Table<Row>>(layout, layout.query_rows, query_bins);
        present.resize(size_t(mask) / 64 + 1);
    }
    // Traverse the four-section cycle backwards, using a section on
    // the left before retiring its right-hand keys. The first right
    // section is also the final left section and must live until then.
    if (params.get_num_sections() != 4) throw std::logic_error("unexpected CPU matching section count");
    unsigned section = 0;
    for (unsigned step = 0; step < 4; ++step) {
        std::vector<typename MatchTable<Row>::Block> left;
        left.reserve(layout.blocks(layout.bound, layout.storage_bins));
        for (unsigned i = 0; i < section_bins; ++i)
            input.blocks(section * section_bins + i, [&](auto block) { left.push_back(block); });
        auto targets = [&](size_t first, size_t count, unsigned key, auto&& emit) {
            constexpr unsigned blocks_per_task = 8;
            work.parallel((count + blocks_per_task - 1) / blocks_per_task, [&](unsigned lane, size_t task) {
                const auto start = task * blocks_per_task;
                for (size_t i = start; i < std::min(count, start + blocks_per_task); ++i) {
                    if (i == start || (Stage == 1 && params.get_strength() > 8)) work.poll();
                    hashes.template targets<Stage>(left[first + i], proof, key, target_rounds, mask, present,
                        [&](auto const& row, uint32_t target) { emit(lane, input.decode(row), target); });
                }
            });
        };
        const unsigned right_section = proof.matching_section(section);
        for (unsigned key = 0; key < keys; ++key) {
            const uint32_t base = (right_section * keys + key) << target_bits;
            const unsigned first_bin = base >> shift;
            auto retire = [&] {
                // The last key in each quarter retires its whole region.
                const unsigned region = right_section * 4 + key * 4 / keys;
                if (step && (key + 1) * 4 % keys == 0) input.release(pool, region, region + 1);
            };
            if (!queries) {
                // All targets fit one index. Share it read-only while lanes probe
                // their own left blocks. The grant holds two rows per target.
                // A larger bucket is processed in successive tiles.
                auto& index = scratch.front();
                index.tiles(input, first_bin, base, mask, head_count, 2 * head_count, work, [&] {
                    targets(0, left.size(), key, [&](unsigned lane, Row row, uint32_t target) {
                        index.visit(target, [&](Row right) { add_pair(lane, row, right); });
                    });
                });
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
            // Leave room for newly matched output. Each wave accepts
            // at most one query per left row. After filtering, use any
            // remaining room before rebuilding the right index.
            for (size_t first = 0; first < left.size();) {
                const uint64_t slack = uint64_t(layout.lanes) * (layout.slab_bytes +
                    uint64_t(query_bins) * layout.block * sizeof(Row));
                const auto free = pool.available();
                const auto rows = (free - std::min(slack, free)) * 2 / (3 * sizeof(Row));
                const size_t limit = std::clamp<uint64_t>(rows, layout.block, layout.query_rows);
                const size_t start = first;
                while (first < left.size()) {
                    const size_t remaining = (limit - queries->size()) / layout.block;
                    if (!remaining || (first != start && remaining < layout.lanes && remaining < left.size() - first))
                        break;
                    const auto count = std::min(remaining, left.size() - first);
                    targets(first, count, key, [&](unsigned lane, Row row, uint32_t target) {
                        row.info = target;
                        queries->template append<true>(pool, lane, target >> shift, row);
                    });
                    first += count;
                }
                if (step == 3 && key + 1 == keys && first == left.size())
                    input.release(pool, section * 4, section * 4 + 4);
                work.parallel(query_bins, [&](unsigned lane, size_t bin) {
                    auto& index = scratch[lane];
                    const auto right_bin = first_bin + unsigned(bin);
                    const bool direct = index.build_direct(input, right_bin, head_count, layout.right_tile, work);
                    auto probe = [&] {
                        unsigned blocks_seen = 0;
                        queries->visit(unsigned(bin), [&](auto block) {
                            if (!(blocks_seen++ % 16)) work.poll();
                            index.probe(block, direct, [&](Row row, Row right) { add_pair(lane, row, right); });
                        });
                    };
                    if (direct) probe();
                    else index.tiles(input, right_bin, base, mask, head_count, layout.right_tile, work, probe);
                });
                queries->reset(pool);
            }
            retire();
        }
        if (!queries && step == 3) input.release(pool, section * 4, section * 4 + 4);
        section = proof.inverse_matching_section(section);
    }
    for (unsigned lane = 0; lane < layout.lanes; ++lane) {
        if (pairs[lane].count) flush(lane);
        if constexpr (Stage == 3) fragments[lane].flush(proof.fragment_codec, output, pool, lane);
    }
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

template<unsigned Width>
std::unique_ptr<Fragments> generate_tables(Layout& layout, PlotProofParams const& params, Work& work)
{
    ProofCore proof(params);
    const HashBatch<Width> hashes(params.get_plot_id());
    RowPool pool(layout);
    auto xs = std::make_unique<MatchTable<Xs>>(layout);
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
                xs->append(pool, lane, Xs{info, x + i});
            }
        }
    });
    auto t1 = std::make_unique<MatchTable<First>>(layout);
    match<1>(layout, params, hashes, proof, work, pool, *xs, *t1);
    xs.reset();
    auto t2 = std::make_unique<MatchTable<Second>>(layout);
    match<2>(layout, params, hashes, proof, work, pool, *t1, *t2);
    t1.reset();
    auto fragments = std::make_unique<Fragments>(layout);
    match<3>(layout, params, hashes, proof, work, pool, *t2, *fragments);
    if (pool.fallback()) layout.pages = TablePages::system;
    return fragments;
}

} // namespace detail

// Owns the final table until collect or visit consumes it. A visited window
// remains valid only until its callback returns.
class FragmentBuckets {
public:
    FragmentBuckets(Layout layout, std::unique_ptr<detail::Fragments> rows)
        : layout_(layout), rows_(std::move(rows)), offsets_(layout.buckets + 1)
    {
        for (unsigned bin = 0; bin < layout_.buckets; ++bin)
            offsets_[bin + 1] = offsets_[bin] + rows_->size(bin);
    }

    size_t size() const { return offsets_.back(); }

    uint64_t maximum() const
    {
        const auto last = std::lower_bound(offsets_.begin(), offsets_.end(), size());
        uint64_t value = 0;
        if (last != offsets_.begin()) rows_->visit(unsigned(last - offsets_.begin() - 1),
            [&](auto block) { value = std::max(value, *std::max_element(block.begin(), block.end())); });
        return value;
    }

    // A window ends on both a sort-bucket and a consumer chunk boundary.
    // In particular, a raw file chunk can span several small-k sort buckets.
    unsigned window_bins(uint64_t chunk_range = 1) const
    {
        const auto bucket_range = uint64_t{1} << (2 * layout_.k - layout_.bucket_bits);
        return std::max(unsigned(std::max(uint64_t{1}, chunk_range / bucket_range)),
                        layout_.buckets / 16);
    }

    // A skewed window can contain most of the member. The consumer can
    // fall back to owned raw output if its destination would exceed the sort grant.
    bool fits_destination(uint64_t bytes, unsigned bins,
                          unsigned bytes_per_row = 2 * sizeof(uint64_t)) const
    {
        const auto grant = layout_.sort_budget();
        return bytes <= grant && largest_window(bins) <= (grant - bytes) / bytes_per_row;
    }

    template<class F>
    void visit(unsigned bins, std::function<void()> const& check, F&& consume)
    {
        detail::Work work(layout_.lanes, check);
        const auto capacity = largest_window(bins);
        auto values = std::make_unique_for_overwrite<uint64_t[]>(capacity);
        const size_t scratch = std::min<size_t>(capacity, layout_.bound / 4);
        auto temp = std::make_unique_for_overwrite<uint64_t[]>(scratch);
        for (unsigned first = 0; first < layout_.buckets; first += bins) {
            auto window = std::span(values.get(), offsets_[first + bins] - offsets_[first]);
            work.parallel(bins, [&](unsigned, size_t i) {
                const auto bin = first + i;
                const auto begin = offsets_[bin] - offsets_[first];
                auto rows = window.subspan(begin, offsets_[bin + 1] - offsets_[bin]);
                detail::sort_fragments(*rows_, unsigned(bin), rows, begin + rows.size() <= scratch ? temp.get() + begin : nullptr,
                                       layout_.k * 2 - layout_.bucket_bits, work);
            });
            if (!window.empty()) consume(std::span<const uint64_t>(window));
        }
        rows_.reset();
        work.poll();
    }

    std::vector<uint64_t> collect(std::function<void()> const& check)
    {
        detail::Work work(layout_.lanes, check);
        work.poll();
        std::vector<uint64_t> result(size());
        work.parallel(layout_.buckets, [&](unsigned, size_t bin) {
            auto rows = std::span(result).subspan(offsets_[bin], offsets_[bin + 1] - offsets_[bin]);
            if (rows.empty()) return;
            std::unique_ptr<uint64_t[]> temp;
            if (rows.size() <= layout_.bound / (4 * layout_.lanes))
                temp = std::make_unique_for_overwrite<uint64_t[]>(rows.size());
            detail::sort_fragments(*rows_, unsigned(bin), rows, temp.get(), layout_.k * 2 - layout_.bucket_bits, work);
        });
        rows_.reset();
        work.poll();
        return result;
    }

private:
    size_t largest_window(unsigned bins) const
    {
        size_t largest = 0;
        for (unsigned i = 0; i < layout_.buckets; i += bins)
            largest = std::max(largest, offsets_[i + bins] - offsets_[i]);
        return largest;
    }

    Layout layout_;
    std::unique_ptr<detail::Fragments> rows_;
    std::vector<size_t> offsets_;
};

inline FragmentBuckets generate_buckets(PlotProofParams const& params, unsigned threads, uint64_t ram_bytes,
                                        std::function<void()> const& check = {}, bool fixed_threads = false)
{
    ScopedPlotPlacement placement(unsigned(params.get_k()), params.get_strength(), threads, ram_bytes, fixed_threads);
    auto& layout = placement.layout;
    detail::Work work(layout.lanes, check);
    work.poll();
    auto generate = detail::generate_tables<8>;
#ifdef XCHPLOT2_CPU_VAES
    // The compiler checks OS support for the corresponding register file.
    unsigned eax, ebx, ecx, edx;
    if (__builtin_cpu_supports("avx2") && __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) &&
        (ecx & bit_VAES))
        generate = __builtin_cpu_supports("avx512f") ? detail::generate_tables<32> : detail::generate_tables<16>;
#undef XCHPLOT2_CPU_VAES
#endif
    auto fragments = generate(layout, params, work);
    placement.finish();
    return FragmentBuckets(layout, std::move(fragments));
}

inline std::vector<uint64_t> generate(PlotProofParams const& params, unsigned threads, uint64_t ram_bytes,
                                      std::function<void()> const& check = {}, bool fixed_threads = false)
{
    return generate_buckets(params, threads, ram_bytes, check, fixed_threads).collect(check);
}

} // namespace pos2gpu::cpu
