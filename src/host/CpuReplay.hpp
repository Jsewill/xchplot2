// Low-memory k28 CPU generation for windowed delivery.
// Reuse the CPU match engine, but build only part of the final table per pass.
#pragma once

#include "host/CpuTables.hpp"

namespace pos2gpu::cpu::replay {

using namespace detail;

// The initial bucket is known at insertion. Keep just X and reproduce its
// match slot when building the right side. Left probes need only X.
template<unsigned Width>
class InitialTable {
    struct Value {
        uint32_t x;
        friend uint64_t meta(Value row) { return row.x; }
    };
    Table<Value> rows_;
    HashBatch<Width> const& hashes_;
    Layout const& layout_;

public:
    using RowType = Xs;
    using Block = std::span<const Value>;

    InitialTable(Layout const& layout, HashBatch<Width> const& hashes)
        : rows_(layout, layout.n, layout.buckets, Layout::regions), hashes_(hashes), layout_(layout) {}

    void append(RowPool& pool, unsigned lane, Xs row)
    {
        rows_.append(pool, lane, row.info >> (layout_.k - layout_.bucket_bits), Value{row.x});
    }

    void release(RowPool& pool, unsigned first, unsigned end) { rows_.release(pool, first, end); }
    static Xs decode(Value row) { return {0, row.x}; }

    template<class F>
    void blocks(unsigned bin, F&& f) const { rows_.visit(bin, f); }

    template<class F>
    void visit(unsigned bin, F&& f) const
    {
        blocks(bin, [&](Block values) {
            std::array<Xs, Layout::max_block> result;
            for (size_t i = 0; i < values.size(); i += Width) {
                typename HashBatch<Width>::States states{};
                const auto count = std::min<size_t>(Width, values.size() - i);
                for (unsigned j = 0; j < count; ++j)
                    states[j] = rx_set_int_vec_i128(0, 0, 0, int32_t(values[i + j].x));
                hashes_.hash(states, AES_G_ROUNDS);
                for (unsigned j = 0; j < count; ++j)
                    result[i + j] = {uint32_t(rx_vec_i128_x(states[j])) & (layout_.n - 1), values[i + j].x};
            }
            f(std::span<const Xs>(result.data(), values.size()));
        });
    }
};

// Each T1 pair is 56 bits. The high four slot bits select the region.
// Within that region, the first byte of the pair selects a bin, the next
// byte selects a run and only the five remaining bytes travel with the row.
template<unsigned Width>
class FirstTable {
    using Incoming = std::array<uint8_t, 6>;
    using Stored = std::array<uint8_t, 5>;
    using Offsets = std::array<uint32_t, 256>;
    static constexpr unsigned region_bins = 256;
    Layout const& layout_;
    HashBatch<Width> const& hashes_;
    std::unique_ptr<Table<Incoming>> incoming_;
    Table<Stored> rows_;
    std::vector<Offsets> ends_;
    MatchTable<First> right_;

public:
    using RowType = First;
    struct Block {
        Stored const* data;
        uint32_t offset;
        uint16_t bin;
        uint8_t count, prefix;
    };
    static_assert(sizeof(Block) <= 16);

    FirstTable(Layout const& layout, HashBatch<Width> const& hashes)
        : layout_(layout), hashes_(hashes),
          incoming_(std::make_unique<Table<Incoming>>(layout, layout.bound, layout.buckets, Layout::regions)),
          rows_(layout, layout.bound, layout.buckets, Layout::regions),
          ends_(layout.buckets), right_(layout, layout.buckets, 2 * Layout::regions)
    {
        if (layout.buckets != region_bins * Layout::regions || layout.block > UINT8_MAX)
            throw std::logic_error("unexpected CPU replay layout");
    }

    void append(RowPool& pool, unsigned lane, First row)
    {
        const auto pair = meta(row);
        Incoming low;
        std::memcpy(low.data(), &pair, low.size());
        incoming_->append(pool, lane, ((row.info >> 24) << 8) | unsigned(pair >> 48), low);
    }

    uint32_t size() const { return incoming_ ? incoming_->size() : rows_.size(); }
    void release(RowPool& pool, unsigned first, unsigned end) { rows_.release(pool, first, end); }
    static First decode(LeftKey const& row) { return row.decode(); }

    void pack(RowPool& pool, Work& work)
    {
        unsigned largest = 0;
        for (unsigned bin = 0; bin < layout_.buckets; ++bin)
            largest = std::max(largest, incoming_->size(bin));
        if (uint64_t(largest) * layout_.lanes * sizeof(Stored) > (uint64_t{16} << 20))
            throw std::length_error("CPU replay first-table bin exceeds packing scratch");
        auto scratch = std::make_unique_for_overwrite<Stored[]>(size_t(largest) * layout_.lanes);
        for (unsigned i = 0; i < Layout::regions; ++i) {
            work.parallel(region_bins, [&](unsigned lane, size_t index) {
                const auto bin = i * region_bins + unsigned(index);
                auto& offsets = ends_[bin];
                work.poll();
                incoming_->visit(bin, [&](auto block) {
                    for (auto const& row : block) ++offsets[row.back()];
                });
                uint32_t count = 0;
                for (auto& offset : offsets) {
                    const auto n = offset;
                    offset = count;
                    count += n;
                }
                // Advancing the scatter cursors leaves cumulative run ends.
                auto* sorted = scratch.get() + size_t(lane) * largest;
                incoming_->visit(bin, [&](auto block) {
                    for (auto const& row : block) {
                        auto& value = sorted[offsets[row.back()]++];
                        std::memcpy(value.data(), row.data(), value.size());
                    }
                });
                rows_.append(pool, lane, bin, std::span<const Stored>(sorted, count));
            });
            incoming_->release(pool, i, i + 1);
        }
        incoming_.reset();
    }

    template<class F>
    void blocks(unsigned bin, F&& f) const
    {
        uint32_t offset = 0, prefix = 0;
        rows_.visit(bin, [&](auto values) {
            while (ends_[bin][prefix] <= offset) ++prefix;
            f(Block{values.data(), offset, uint16_t(bin), uint8_t(values.size()), uint8_t(prefix)});
            offset += uint32_t(values.size());
        });
    }

    template<class F>
    void expand(Block block, F&& f) const
    {
        std::array<LeftKey, Layout::max_block> keys;
        auto const& ends = ends_[block.bin];
        unsigned prefix = block.prefix;
        for (unsigned i = 0; i < block.count; ++i) {
            while (ends[prefix] <= block.offset + i) ++prefix;
            auto& bytes = keys[i].bytes;
            std::memcpy(bytes.data(), block.data[i].data(), sizeof(Stored));
            bytes[5] = uint8_t(prefix);
            bytes[6] = uint8_t(block.bin);
        }
        f(std::span<const LeftKey>(keys.data(), block.count));
    }

    // Recreate one right region from its X pairs. Only this region needs
    // complete slots. The other fifteen stay in their five-byte form.
    void prepare_right(RowPool& pool, Work& work, unsigned first, unsigned rounds)
    {
        work.parallel(region_bins, [&](unsigned lane, size_t index) {
            work.poll();
            blocks(first + unsigned(index), [&](Block block) {
                expand(block, [&](auto keys) {
                    if (rounds > (AES_PAIRING_ROUNDS << 6)) work.poll();
                    for (size_t i = 0; i < keys.size(); i += Width) {
                        typename HashBatch<Width>::States states{};
                        const auto count = std::min<size_t>(Width, keys.size() - i);
                        for (unsigned j = 0; j < count; ++j) {
                            const auto pair = meta(keys[i + j]);
                            states[j] = rx_set_int_vec_i128(0, int32_t(pair & (layout_.n - 1)),
                                                           0, int32_t(pair >> layout_.k));
                        }
                        hashes_.hash(states, rounds);
                        for (unsigned j = 0; j < count; ++j) {
                            auto row = keys[i + j].decode();
                            row.info = uint32_t(rx_vec_i128_x(states[j])) & (layout_.n - 1);
                            right_.append(pool, lane, row);
                        }
                    }
                });
            });
        });
    }

    // When several keys share a rebuilt region, its first half is dead
    // before the second half is probed. Reuse those slabs for T2 output.
    void retire_right(RowPool& pool, unsigned region, unsigned key, unsigned keys)
    {
        if ((key + 1) * 4 % keys == 0) right_.reset(pool);
        else if ((key + 1) * 8 % keys == 0) right_.release(pool, 2 * region, 2 * region + 1);
    }
    template<class F>
    void visit(unsigned bin, F&& f) const { right_.visit(bin, f); }
};

// In a partial walk, the last left section never appears on the right.
// Only retain T2 sections that will actually be read by this pass.
class SelectedTable : public DenseSecondTable {
    // The last section needs only 56 metadata bits and 28 X bits. Use
    // the same nine-byte packing as a T1 row with X in the slot field.
    // Its upper 12 bits select the bin, saving two bytes per row.
    using Compact = PackedMatch<First>;
    using Indexed = DenseSecondTable::Block;
    static constexpr unsigned sections = plot_format::sections;
    static constexpr unsigned regions_per_section = Layout::regions / sections;
    static_assert(Layout::regions % sections == 0);
    Table<Compact> left_;
    uint32_t bound_, section_shift_, section_bins_;
    unsigned right_ = 0, last_ = 0;
public:
    SelectedTable(Layout const& layout, ProofCore& proof, MatchRange steps)
        : DenseSecondTable(layout, (steps.end - steps.first) * (layout.storage_bins / sections)),
          left_(layout.pending_layout(), layout.bound, layout.storage_bins, Layout::regions),
          bound_(layout.bound), section_shift_(layout.k - plot_format::section_bits),
          section_bins_(layout.storage_bins / sections)
    {
        unsigned section = 0;
        for (unsigned i = 0; i < steps.end; ++i) {
            if (i >= steps.first) {
                right_ |= 1u << proof.matching_section(section);
                last_ = section;
            }
            section = proof.inverse_matching_section(section);
        }
    }

    void append(RowPool& pool, unsigned lane, Second row)
    {
        const auto section = row.info >> section_shift_;
        if (section == last_)
            left_.append(pool, lane, row.xbits >> 16, PackedMatch<First>::pack({row.xbits, row.lo, row.hi}));
        else if (right_ & (1u << section)) DenseSecondTable::append(pool, lane, row);
    }

    // Probe the left-only section in place. The bin supplies its X
    // prefix. Repacking the entire section as indexed rows would cost
    // two extra bytes per row and another full read and write each pass.
    class Block {
        union {
            Indexed::pointer indexed_;
            Compact const* compact_;
        };
        uint32_t count_, prefix_;
    public:
        explicit Block(Indexed rows)
            : indexed_(rows.data()), count_(uint32_t(rows.size())), prefix_(UINT32_MAX) {}
        Block(std::span<const Compact> rows, unsigned bin)
            : compact_(rows.data()), count_(uint32_t(rows.size())), prefix_(bin << 16) {}

        template<class F>
        void visit(F&& probe) const
        {
            if (prefix_ == UINT32_MAX) {
                probe(Indexed(indexed_, count_), DenseSecondTable::decode);
                return;
            }
            probe(std::span<const Compact>(compact_, count_), [&](Compact const& packed) {
                const auto row = packed.unpack(packed.match_value(prefix_));
                return Second{0, row.lo, row.hi, row.info};
            });
        }
    };
    static_assert(sizeof(Block) <= 16);

    uint32_t size() const
    {
        const auto count = uint64_t(DenseSecondTable::size()) + left_.size();
        if (count > bound_) throw std::length_error("CPU table exceeds admitted row count");
        return uint32_t(count);
    }

    bool compact_left(unsigned section) const { return section == last_; }

    template<class F>
    void blocks(unsigned bin, F&& f) const
    {
        // All 4096 X bins belong to one logical section. Group them in
        // fours to follow the same retirement boundaries as indexed bins.
        if (!compact_left(bin / section_bins_)) {
            DenseSecondTable::blocks(bin, [&](auto rows) { f(Block(rows)); });
            return;
        }
        const auto first = (bin % section_bins_) * sections;
        for (auto i = first; i < first + sections; ++i)
            left_.visit(i, [&](auto rows) { f(Block(rows, i)); });
    }

    void release(RowPool& pool, unsigned first, unsigned end)
    {
        DenseSecondTable::release(pool, first, end);
        const auto offset = last_ * regions_per_section;
        const auto begin = std::max(first, offset), limit = std::min(end, offset + regions_per_section);
        if (begin < limit)
            left_.release(pool, (begin - offset) * sections, (limit - offset) * sections);
    }
};

// Sort each completed bucket independently. Most differences fit in one
// word. Escape larger ones, including the marker itself, and keep zero
// differences so identical fragments retain their full multiplicity.
inline size_t save_fragments(Layout const& layout, Work& work, Fragments const& rows,
                             uint64_t allowance, SortedRun& bins)
{
    bins = SortedRun(layout.buckets);
    const auto shift = 2 * layout.k - layout.bucket_bits;
    // One word per row, with rare wide differences stored separately.
    // Share pages within a region so consuming its last bin returns the
    // pages instead of stranding thousands of buffers in thread arenas.
    uint64_t reserved = bins.capacity() * sizeof(bins.front());
    if (reserved > allowance) throw std::length_error("CPU replay fragments exceed the table budget");
#ifdef __EMSCRIPTEN__
    // A WebAssembly heap cannot return idle slabs to the OS. Store each
    // bin separately so it can reuse a hole left by the previous pass
    // instead of growing the heap by another contiguous half-member.
    constexpr unsigned region_bins = 1, alignment = 1;
#else
    const auto region_bins = layout.buckets / layout.fragment_regions();
    const auto alignment = layout.slab_bytes / sizeof(uint32_t);
#endif
    size_t largest = 0;
    for (unsigned first = 0; first < layout.buckets; first += region_bins) {
        size_t count = 0;
        for (unsigned bin = first; bin < first + region_bins; ++bin) {
            bins[bin].count = rows.size(bin);
            count += bins[bin].count;
            largest = std::max(largest, size_t(bins[bin].count));
        }
        if (!count) continue;
        count = (count + alignment - 1) / alignment * alignment;
        reserved += count * sizeof(uint32_t);
        if (reserved > allowance) throw std::length_error("CPU replay fragments exceed the table budget");
        auto pages = layout.pages;
        std::shared_ptr<uint32_t[]> region = table_rows<uint32_t>(count, pages);
        auto* next = region.get();
        for (unsigned bin = first; bin < first + region_bins; ++bin) {
            auto& saved = bins[bin];
            if (saved.count) saved.words = {region, next};
            next += saved.count;
        }
    }
    if (2 * largest * layout.lanes * sizeof(uint64_t) > (uint64_t{16} << 20))
        throw std::length_error("CPU replay fragment bin exceeds sorting scratch");
    auto scratch = std::make_unique_for_overwrite<uint64_t[]>(2 * largest * layout.lanes);
    std::atomic<uint64_t> bytes{reserved};
    work.parallel(layout.buckets, [&](unsigned lane, size_t i) {
        const auto bin = unsigned(i);
        auto& saved = bins[bin];
        if (!saved.count) return;
        auto* data = scratch.get() + 2 * largest * lane;
        auto values = std::span<uint64_t>(data, saved.count);
        sort_fragments(rows, bin, values, data + largest, shift, work);
        // The second half of this lane's sort scratch is now free.
        auto* wide = data + largest;
        auto const count = saved.encode(uint64_t(bin) << shift, values, wide);
        if (!count) return;
        const auto added = count * sizeof(uint64_t);
        if (bytes.fetch_add(added, std::memory_order_relaxed) + added > allowance)
            throw std::length_error("CPU replay fragments exceed the table budget");
        saved.wide.assign(wide, wide + count);
    });
    return size_t(bytes.load(std::memory_order_relaxed));
}

template<unsigned Width>
FragmentBuckets generate(Layout& layout, PlotProofParams const& params, Work& work, Plan plan)
{
    ProofCore proof(params);
    HashBatch<Width> hashes(params.get_plot_id());
    // A full walk uses the ordinary indexed T2. Partial walks start
    // with half the result, then finish in one or two more passes.
    const MatchRange passes[] = {{0, 2}, {2, plan.passes == 2 ? 4u : 3u}, {3, 4}};
    std::vector<SortedRun> saved(plan.passes - 1);
    uint64_t retained = 0;
    auto rows = std::make_unique<Fragments>(layout);
    RowPool pool(layout, plan.table_bytes / layout.slab_bytes);
    for (unsigned pass = 0; pass < plan.passes; ++pass) {
        const auto steps = passes[pass];
        {
            auto first = std::make_unique<FirstTable<Width>>(layout, hashes);
            {
                InitialTable<Width> xs(layout, hashes);
                generate_xs(layout, hashes, work, pool, xs);
                match<1>(layout, params, hashes, proof, work, pool, xs, *first);
            }
            first->pack(pool, work);
            auto finish = [&](auto&& second, MatchRange range) {
                match<2>(layout, params, hashes, proof, work, pool, *first, second);
                first.reset();
                match<3>(layout, params, hashes, proof, work, pool, second, *rows, range);
            };
            if (plan.passes == 1) finish(DenseSecondTable(layout), {});
            else finish(SelectedTable(layout, proof, steps), steps);
            if (pass + 1 == plan.passes) break;
        }
        // Retain idle pages for the next pass, leaving room for the sorted
        // run. Each region rounds up once. Each wide delta consumes at
        // least UINT32_MAX of the disjoint bins' combined value range.
        auto const wide = (uint64_t{1} << (2 * layout.k)) / UINT32_MAX;
        auto const bound = uint64_t(layout.buckets) * sizeof(SortedBin) + uint64_t(rows->size()) * sizeof(uint32_t)
            + uint64_t(layout.fragment_regions()) * layout.slab_bytes + wide * sizeof(uint64_t);
        auto const budget = plan.table_bytes - retained;
        auto const allowance = std::min(bound, pool.available() + budget % layout.slab_bytes);
        pool.set_limit((budget - allowance) / layout.slab_bytes);
        retained += save_fragments(layout, work, *rows, allowance, saved[pass]);
        rows->reset(pool);
        if (retained >= plan.table_bytes) throw std::length_error("saved CPU fragments exceed the table budget");
        pool.set_limit((plan.table_bytes - retained) / layout.slab_bytes);
    }
    // Retain only the last pass in slabs. Earlier sorted runs are merged
    // directly into the writer's windows, without rebuilding a full table.
    const auto source = uint64_t(layout.slabs(rows->size(), layout.buckets, 6, layout.fragment_regions()))
        * layout.slab_bytes + layout.directory_bytes(6) + retained;
    const auto budget = plan.bytes() - worker_overhead;
    if (source > budget) throw std::length_error("CPU replay fragments exceed the sort budget");
    return FragmentBuckets(layout, std::move(rows), budget - source, std::move(saved));
}

inline FragmentBuckets generate_buckets(PlotProofParams const& params, unsigned threads, Plan plan,
                                        std::function<void()> const& check = {})
{
    if (!supported(params.get_k(), params.get_strength()) || params.get_num_sections() != 4 ||
        !plan.passes || plan.passes > 3 || threads > plan.lanes)
        throw std::invalid_argument("CPU replay requires a supported k28 CPU grant");
    if (const auto capacity = available_cpu_threads()) threads = std::min(threads, capacity);
    auto layout = Layout::low_memory(threads);
    Work work(layout.lanes, check);
    work.poll();
    auto const start = std::chrono::steady_clock::now();
    auto rows = with_hash_width([&]<unsigned Width> { return generate<Width>(layout, params, work, plan); });
    rows.generation_lanes = work.lanes();
    if (plot_runtime_options().phase_timing)
        std::fprintf(stderr, "[cpu-tables] k=28 strength=%u lanes=%u affinity=inherited table_pages=system tables=replay passes=%u generation_ms=%.3f\n",
            unsigned(params.get_strength()), work.lanes(), plan.passes,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    return rows;
}

} // namespace pos2gpu::cpu::replay

namespace pos2gpu::cpu {

// All consumers pass the complete grant, including worker overhead.
inline FragmentBuckets generate_streaming(PlotProofParams const& params, unsigned threads, uint64_t bytes,
                                          std::function<void()> const& check = {}, bool fixed_threads = false)
{
    if (replay::selected(params.get_k(), params.get_strength(), bytes)) {
        const auto plan = replay::plan(bytes, threads);
        if (bytes < plan.bytes()) throw std::length_error("insufficient RAM for CPU replay");
        return replay::generate_buckets(params, threads, plan, check);
    }
    return generate_buckets(params, threads, bytes - std::min(bytes, worker_overhead), check, fixed_threads);
}

} // namespace pos2gpu::cpu
