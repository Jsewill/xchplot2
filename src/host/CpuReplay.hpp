// Low-memory k28, strength-2 CPU generation for compact worker delivery.
// Reuse the CPU match engine, but build only part of the final table per pass.
#pragma once

#include "host/CpuTables.hpp"

namespace pos2gpu::cpu::replay {

using namespace detail;

// Saved fragments and the next pass share this allowance. At four lanes
// reserve another 224 MiB for directories, blocks, two sections of run
// counts and index scratch. The host probe already deducts existing mappings.
inline constexpr uint64_t table_bytes = uint64_t{2700} << 20;
inline constexpr uint64_t required_bytes = table_bytes + (uint64_t{224} << 20) + worker_overhead;
inline constexpr unsigned max_lanes = 4;

inline bool supported(unsigned k, unsigned strength) { return k == 28 && strength == 2; }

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
    Table<Incoming> incoming_;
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
          incoming_(layout, layout.bound, layout.buckets, Layout::regions),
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
        incoming_.append(pool, lane, ((row.info >> 24) << 8) | unsigned(pair >> 48), low);
    }

    uint32_t size() const { return incoming_.size(); }
    void release(RowPool& pool, unsigned first, unsigned end) { rows_.release(pool, first, end); }
    static First decode(LeftKey const& row) { return row.decode(); }

    void pack(RowPool& pool, Work& work)
    {
        unsigned largest = 0;
        for (unsigned bin = 0; bin < layout_.buckets; ++bin)
            largest = std::max(largest, incoming_.size(bin));
        if (uint64_t(largest) * layout_.lanes * sizeof(Stored) > (uint64_t{16} << 20))
            throw std::length_error("CPU replay first-table bin exceeds packing scratch");
        auto scratch = std::make_unique_for_overwrite<Stored[]>(size_t(largest) * layout_.lanes);
        for (unsigned i = 0; i < Layout::regions; ++i) {
            work.parallel(region_bins, [&](unsigned lane, size_t index) {
                const auto bin = i * region_bins + unsigned(index);
                auto& offsets = ends_[bin];
                work.poll();
                incoming_.visit(bin, [&](auto block) {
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
                incoming_.visit(bin, [&](auto block) {
                    for (auto const& row : block) {
                        auto& value = sorted[offsets[row.back()]++];
                        std::memcpy(value.data(), row.data(), value.size());
                    }
                });
                rows_.append(pool, lane, bin, std::span<const Stored>(sorted, count));
            });
            incoming_.release(pool, i, i + 1);
        }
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
    void prepare_right(RowPool& pool, Work& work, unsigned first)
    {
        work.parallel(region_bins, [&](unsigned lane, size_t index) {
            work.poll();
            blocks(first + unsigned(index), [&](Block block) {
                expand(block, [&](auto keys) {
                    for (size_t i = 0; i < keys.size(); i += Width) {
                        typename HashBatch<Width>::States states{};
                        const auto count = std::min<size_t>(Width, keys.size() - i);
                        for (unsigned j = 0; j < count; ++j) {
                            const auto pair = meta(keys[i + j]);
                            states[j] = rx_set_int_vec_i128(0, int32_t(pair & (layout_.n - 1)),
                                                           0, int32_t(pair >> layout_.k));
                        }
                        hashes_.hash(states, AES_PAIRING_ROUNDS);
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
    unsigned right_ = 0, last_ = 0;
public:
    SelectedTable(Layout const& layout, ProofCore& proof, MatchRange steps)
        : DenseSecondTable(layout, (steps.end - steps.first) * (layout.storage_bins / 4))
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
        if (section == last_) append_left(pool, lane, row);
        else if (right_ & (1u << section)) DenseSecondTable::append(pool, lane, row);
    }
};

// Sort each completed bucket independently. Most differences fit in one
// word. Escape larger ones, including the marker itself, and keep zero
// differences so identical fragments retain their full multiplicity.
class SavedFragments {
    std::vector<std::vector<uint32_t>> bins_;

public:
    size_t save(Layout const& layout, Work& work, Fragments const& rows, uint64_t allowance)
    {
        bins_.resize(layout.buckets);
        const auto shift = 2 * layout.k - layout.bucket_bits;
        size_t largest = 0;
        for (unsigned bin = 0; bin < layout.buckets; ++bin)
            largest = std::max(largest, size_t(rows.size(bin)));
        if (2 * largest * layout.lanes * sizeof(uint64_t) > (uint64_t{16} << 20))
            throw std::length_error("CPU replay fragment bin exceeds sorting scratch");
        auto scratch = std::make_unique_for_overwrite<uint64_t[]>(2 * largest * layout.lanes);
        std::atomic<uint64_t> bytes{bins_.capacity() * sizeof(bins_.front())};
        work.parallel(layout.buckets, [&](unsigned lane, size_t i) {
            const auto bin = unsigned(i);
            auto* data = scratch.get() + 2 * largest * lane;
            auto values = std::span<uint64_t>(data, rows.size(bin));
            sort_fragments(rows, bin, values, data + largest, shift, work);
            auto& words = bins_[bin];
            uint64_t previous = uint64_t(bin) << shift;
            size_t count = values.size();
            for (auto value : values) {
                if (value - previous >= UINT32_MAX) count += 2;
                previous = value;
            }
            const auto added = count * sizeof(uint32_t);
            if (bytes.fetch_add(added, std::memory_order_relaxed) + added > allowance)
                throw std::length_error("CPU replay fragments exceed the table budget");
            words.reserve(count);
            previous = uint64_t(bin) << shift;
            for (auto value : values) {
                const auto delta = value - previous;
                if (delta >= UINT32_MAX) {
                    words.push_back(UINT32_MAX);
                    words.push_back(uint32_t(delta >> 32));
                }
                words.push_back(uint32_t(delta));
                previous = value;
            }
        });
        return size_t(bytes.load(std::memory_order_relaxed));
    }

    void restore(Layout const& layout, Work& work, RowPool& pool, Fragments& rows) const
    {
        const auto shift = 2 * layout.k - layout.bucket_bits;
        work.parallel(layout.buckets, [&](unsigned lane, size_t bin) {
            work.poll();
            auto const& words = bins_[bin];
            uint64_t value = uint64_t(bin) << shift;
            for (size_t i = 0; i < words.size(); ++i) {
                if (words[i] == UINT32_MAX) {
                    value += uint64_t(words.at(++i)) << 32;
                    ++i;
                }
                value += words.at(i);
                rows.append(pool, lane, value);
            }
        });
    }
};

template<unsigned Width>
std::unique_ptr<Fragments> generate(Layout& layout, PlotProofParams const& params, Work& work)
{
    ProofCore proof(params);
    HashBatch<Width> hashes(params.get_plot_id());
    // At first we can afford three of the four T2 sections. After
    // saving half the fragments, there is only space for two at a time.
    constexpr MatchRange passes[] = {{0, 2}, {2, 3}, {3, 4}};
    std::array<SavedFragments, std::size(passes) - 1> saved;
    uint64_t retained = 0;
    std::unique_ptr<Fragments> rows;
    for (unsigned pass = 0; pass < std::size(passes); ++pass) {
        const auto steps = passes[pass];
        if (retained >= table_bytes) throw std::length_error("saved CPU fragments exceed the table budget");
        rows = std::make_unique<Fragments>(layout);
        {
            RowPool pool(layout, (table_bytes - retained) / layout.slab_bytes);
            auto first = std::make_unique<FirstTable<Width>>(layout, hashes);
            {
                InitialTable<Width> xs(layout, hashes);
                generate_xs(layout, hashes, work, pool, xs);
                match<1>(layout, params, hashes, proof, work, pool, xs, *first);
            }
            first->pack(pool, work);
            SelectedTable second(layout, proof, steps);
            match<2>(layout, params, hashes, proof, work, pool, *first, second);
            first.reset();
            match<3>(layout, params, hashes, proof, work, pool, second, *rows, steps);
            if (pass == saved.size()) {
                for (auto const& run : saved) run.restore(layout, work, pool, *rows);
                rows->size();
                break;
            }
        }
        // Drop unused matching slabs before allocating the sorted run.
        const auto source = uint64_t(layout.slabs(rows->size(), layout.buckets, 6, layout.fragment_regions()))
            * layout.slab_bytes;
        retained += saved[pass].save(layout, work, *rows, table_bytes - std::min(table_bytes, retained + source));
    }
    return rows;
}

inline FragmentBuckets generate_buckets(PlotProofParams const& params, unsigned threads,
                                        std::function<void()> const& check = {})
{
    if (!supported(params.get_k(), params.get_strength()) || params.get_num_sections() != 4 ||
        params.get_num_match_keys(2) != 4 || threads > max_lanes)
        throw std::invalid_argument("CPU replay requires k28, strength 2 and at most four threads");
    auto layout = Layout::low_memory(threads);
    Work work(layout.lanes, check);
    work.poll();
    auto const start = std::chrono::steady_clock::now();
    auto rows = with_hash_width([&]<unsigned Width> { return generate<Width>(layout, params, work); });
    if (plot_runtime_options().phase_timing)
        std::fprintf(stderr, "[cpu-tables] k=28 strength=2 lanes=%u affinity=inherited table_pages=system tables=replay generation_ms=%.3f\n",
            layout.lanes, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    // The ordinary dense sort grant can accommodate a full raw result.
    // Replay has room only for windows alongside the packed destination.
    const auto source = uint64_t(layout.slabs(layout.bound, layout.buckets, 6, layout.fragment_regions()))
        * layout.slab_bytes + layout.directory_bytes(6);
    return FragmentBuckets(layout, std::move(rows), required_bytes - worker_overhead - source);
}

} // namespace pos2gpu::cpu::replay
