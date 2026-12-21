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
          ends_(layout.buckets), right_(layout, layout.buckets, Layout::regions)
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

    void clear_right(RowPool& pool) { right_.reset(pool); }
    template<class F>
    void visit(unsigned bin, F&& f) const { right_.visit(bin, f); }
};

// In a partial walk, the last left section never appears on the right.
// Only retain T2 sections that will actually be read by this pass.
class SelectedTable : public DenseSecondTable {
    // The last section needs only 56 metadata bits and 28 X bits. Use
    // the same nine-byte packing as a T1 row with X in the slot field.
    // Its upper 12 bits select the bin, saving two bytes per row.
    Table<PackedMatch<First>> left_;
    unsigned right_ = 0, last_ = 0;
public:
    SelectedTable(Layout const& layout, ProofCore& proof, MatchRange steps)
        : DenseSecondTable(layout, (steps.end - steps.first) * (layout.storage_bins / 4)),
          left_(layout.pending_layout(), layout.bound, layout.storage_bins, Layout::regions)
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
        const auto section = row.info >> 26;
        if (section == last_)
            left_.append(pool, lane, row.xbits >> 16, PackedMatch<First>::pack({row.xbits, row.lo, row.hi}));
        else if (right_ & (1u << section)) DenseSecondTable::append(pool, lane, row);
    }

    // Only after T1 has gone is there room for the ordinary left blocks.
    // No right probe visits these bins, so the order within the section
    // and the discarded match slots do not affect the result.
    void restore_left(RowPool& pool, Work& work)
    {
        left_.size();
        for (unsigned region = 0; region < Layout::regions; ++region) {
            work.parallel(256, [&](unsigned lane, size_t i) {
                work.poll();
                const auto bin = region * 256 + unsigned(i);
                left_.visit(bin, [&](auto values) {
                    for (auto const& packed : values) {
                        const auto row = packed.unpack(packed.match_value(bin << 16));
                        append_left(pool, lane, {(last_ << 26) | ((bin / 4) << 16), row.lo, row.hi, row.info});
                    }
                });
            });
            left_.release(pool, region, region + 1);
        }
        size();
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
    const auto region_bins = layout.buckets / layout.fragment_regions();
    const auto alignment = layout.slab_bytes / sizeof(uint32_t);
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
        saved.maximum = values.back();
        // The second half of this lane's sort scratch is now free.
        auto* wide = data + largest;
        size_t count = 0;
        uint64_t previous = uint64_t(bin) << shift;
        for (size_t j = 0; j < values.size(); ++j) {
            const auto delta = values[j] - previous;
            saved.words[j] = uint32_t(std::min<uint64_t>(delta, UINT32_MAX));
            if (delta >= UINT32_MAX) wide[count++] = delta;
            previous = values[j];
        }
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
    std::unique_ptr<Fragments> rows;
    for (unsigned pass = 0; pass < plan.passes; ++pass) {
        const auto steps = passes[pass];
        if (retained >= plan.table_bytes) throw std::length_error("saved CPU fragments exceed the table budget");
        rows = std::make_unique<Fragments>(layout);
        {
            RowPool pool(layout, (plan.table_bytes - retained) / layout.slab_bytes);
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
                if constexpr (requires { second.restore_left(pool, work); }) second.restore_left(pool, work);
                match<3>(layout, params, hashes, proof, work, pool, second, *rows, range);
            };
            if (plan.passes == 1) finish(DenseSecondTable(layout), {});
            else finish(SelectedTable(layout, proof, steps), steps);
            if (pass + 1 == plan.passes) break;
        }
        // Drop unused matching slabs before allocating the sorted run.
        const auto source = uint64_t(layout.slabs(rows->size(), layout.buckets, 6, layout.fragment_regions()))
            * layout.slab_bytes;
        const auto available = plan.table_bytes - std::min(plan.table_bytes, retained + source);
        retained += save_fragments(layout, work, *rows, available, saved[pass]);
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
    if (plot_runtime_options().phase_timing)
        std::fprintf(stderr, "[cpu-tables] k=28 strength=%u lanes=%u affinity=inherited table_pages=system tables=replay passes=%u generation_ms=%.3f\n",
            unsigned(params.get_strength()), layout.lanes, plan.passes,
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
