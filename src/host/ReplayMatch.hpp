// Walk one, two or all four T3 edges per pass.
// Rebuild the input match keys when searching a right band.
#pragma once

#include "gpu/AesHashGpu.cuh"
#include "host/BandedMatch.hpp"
#include "host/FragmentMerge.hpp"
#include "host/GpuCleanup.hpp"
#include "host/GpuPipeline.hpp"
#include "host/ReplayColumns.hpp"

#include <cstring>
#include <memory>
#include <span>
#include <type_traits>

namespace pos2gpu::resident::replay {

struct Buffers {
    uint64_t* counter = nullptr;
    uint32_t* counts = nullptr;
    void* index = nullptr;
    uint32_t* work = nullptr;
    Word* rows = nullptr;
    uint32_t* membership = nullptr;
    size_t index_size;
    pos2gpu::replay::Plan plan;

    template<class Allocate>
    Buffers(int strength, pos2gpu::replay::Plan layout, Allocate allocate)
        : index_size(replay_index_bytes(strength, layout)), plan(layout)
    {
        Shape const shape(plan);
        if (plan.tiled_readback && (!plan.packed() || plan.sliced()))
            throw std::logic_error("invalid k28 replay readback layout");
        if (plan.indexed_runs && plan.windowed())
            throw std::logic_error("invalid k28 replay column layout");
        allocate(counter, sizeof(uint64_t), "d_counter");
        allocate(counts, shape.counts_size, "d_replay_counts");
        auto const shared = sort_reuse(plan);
        if (shared) {
            auto const offset = shape.work_size - shared;
            allocate(work, offset + index_size, "d_replay_arena");
            index = reinterpret_cast<uint8_t*>(work) + offset;
        } else {
            allocate(index, index_size, "d_replay_index");
            allocate(work, shape.work_size, "d_replay_arena");
        }
        if (plan.windowed()) allocate(membership, window::device_membership(plan), "d_replay_membership");
        if (plan.device_slots) allocate(rows, plan.device_slots * shape.slot_size, "d_replay_rows");
    }
};

struct Slots : SlotMap {
    struct Release {
        size_t bytes;
        void operator()(uint64_t* ptr) const noexcept
        {
            if (!bytes) return delete[] ptr;
            release_gpu_memory("GPU replay rows", bytes, &GpuCleanupCharges::host,
                               [&] { streaming_free_pinned_uint64(ptr); });
        }
    };
    using Transfer = std::unique_ptr<uint64_t[], Release>;

    // Registration is an optimization. A driver that declines it can
    // still transfer the same contiguous runs from ordinary RAM.
    static Transfer allocate(size_t bytes, bool staged)
    {
        if (!bytes) return Transfer(nullptr, Release{0});
        auto const count = bytes / sizeof(uint64_t);
        if (!staged) {
            if (auto* ptr = streaming_alloc_pinned_uint64(count)) return Transfer(ptr, Release{bytes});
        }
        return Transfer(new uint64_t[count], Release{0});
    }

    // With a registered transfer window only the CPU touches these rows.
    // All copies through the window complete before its next use.
    pos2gpu::replay::Plan plan;
    unsigned const prefix_end;
    Transfer host, tail;
    Word* device;

    explicit Slots(Buffers const& buffers)
        : SlotMap(Shape(buffers.plan)), plan(buffers.plan),
          prefix_end(plan.packed() && !plan.released_before_output ? shape.total_slots :
                     shape.readback_end(plan.device_slots)),
          host(allocate((prefix_end - plan.device_slots) * shape.slot_size, plan.stage_host)),
          tail(allocate((shape.total_slots - prefix_end) * shape.slot_size, plan.stage_host)),
          device(buffers.rows)
    {
        if (plan.released_before_output && plan.released_before_output != shape.releasable(plan))
            throw std::logic_error("invalid k28 replay output reservation");
    }

    Word* address(unsigned slot) const
    {
        if (slot < plan.device_slots) return device + slot * shape.rows;
        if (slot >= prefix_end) return reinterpret_cast<Word*>(tail.get()) + (slot - prefix_end) * shape.rows;
        return reinterpret_cast<Word*>(host.get()) + (slot - plan.device_slots) * shape.rows;
    }

    template<class Device>
    void put(Device& gpu, unsigned& slot, void const* source)
    {
        slot = take();
        gpu.copy(address(slot), source, shape.slot_size);
    }

    template<class Device>
    void get(Device& gpu, void* dst, unsigned slot, size_t bytes) const
    {
        if (bytes) gpu.copy(dst, address(slot), bytes);
    }

    // Before encoding the final run, keep only the rows still needed
    // for readback. No queued transfer may refer to the retired table.
    template<class Device>
    uint64_t* readback(Device& gpu, Runs& result, unsigned start, bool last)
    {
        unsigned const ranges = plan.sliced() ? 2 : 1;
        // T3 has retired both input columns. Free the first contiguous
        // host range for the writer, moving just the live fragments in
        // its way. finish() has already waited for their last scatter.
        auto const first = plan.device_slots;
        auto const count = ranges * shape.range_slots;
        std::fill_n(used.begin() + first, count, true);
        auto const width = pos2gpu::replay::range_width(start, shape.width);
        for (auto& bin : std::span(result.at).subspan(start, width)) {
            for (unsigned i = 0; i < shape.fragment_runs; ++i) {
                auto& slot = bin[i].first;
                bool const in_readback = slot >= first && slot < first + count;
                if (!in_readback && !(last && slot >= prefix_end)) continue;
                auto const dst = take();
                if (last && dst >= prefix_end) throw std::logic_error("k28 replay exceeds retained slots");
                if (dst < first && last && !plan.stage_host) gpu.write(address(dst), address(slot), shape.slot_size);
                else if (dst < first) gpu.copy(address(dst), address(slot), shape.slot_size);
                else std::memcpy(address(dst), address(slot), shape.slot_size);
                slot = dst;
            }
        }
        if (last)
        {
            // The next allocation depends on this release. Propagate
            // any driver failure before inviting the consumer to grow.
            if (auto const bytes = tail.get_deleter().bytes)
            {
                auto* ptr = tail.release();
                checked_gpu_free(bytes, &GpuCleanupCharges::host, [&] { streaming_free_pinned_uint64(ptr); });
            }
            else tail.reset();
        }
        return host.get();
    }
};

// Partition in device memory before transferring complete, contiguous runs.
// Every counter includes excess rows. Check all of them before reading a run.
struct Partition {
    unsigned stage;
    uint32_t* counts;
    Word* out;
    uint64_t const* meta;
    uint32_t const* keys;
    uint32_t const* xs;
    unsigned keep, pass, rows_per_run, page, x_slots;

    POS2_DEVICE_INLINE unsigned bin(uint32_t i) const
    {
        return stage == 3 ? uint32_t(meta[i] >> 52) & 15 : keys[i] >> 24;
    }

    POS2_DEVICE_INLINE void store(uint32_t i, uint32_t b, uint32_t j) const
    {
        if (j >= rows_per_run) return;
        auto const offset = b * rows_per_run + j;
        if (!stage) {
            if (!x_slots) reinterpret_cast<uint32_t*>(out)[offset] = xs[i];
            else {
                auto* band_start = reinterpret_cast<uint32_t*>(out + b * x_slots * rows_per_run);
                band_start[pass * rows_per_run + j] = xs[i];
            }
        } else if (stage == 2) {
            if (!(keep & (1u << (b / 4)))) return;
            out[offset].put(meta[i]);
            out[offset + page].put((uint64_t(keys[i] & 0xffffffu) << 32) | xs[i]);
        } else {
            out[offset].put(meta[i]);
        }
    }
};

struct PackLeft {
    Word const* input;
    Word* output;
    uint32_t const* counts;
    unsigned rows;
    POS2_DEVICE_INLINE void operator()(uint32_t i) const
    {
        auto const bin = i < rows ? 0u : 2u;
        auto const row = i < rows ? i : i - rows;
        auto const* pair = input + bin * rows + row;
        auto const lo = row < counts[bin] ? pair->get() & 0xfffffff : 0;
        auto const hi = row < counts[bin + 1] ? pair[rows].get() & 0xfffffff : 0;
        output[i].put(lo | (hi << 28));
    }
};

struct XsKeys {
    AesHashKeys keys;
    uint32_t const* xs;
    uint64_t* out;
    POS2_DEVICE_INLINE void operator()(uint32_t i, uint32_t const* tables) const
    {
        auto const x = xs[i];
        out[i] = (uint64_t(x) << 32) | g_x_smem(keys, x, 28, tables);
    }
};

struct PairKeys {
    AesHashKeys keys;
    Word const* pairs;
    uint64_t* meta;
    uint32_t* info;
    uint32_t* indices;
    int rounds;
    POS2_DEVICE_INLINE void operator()(uint32_t i, uint32_t const* tables) const
    {
        if (pairs) meta[i] = pairs[i].get();
        auto const pair = meta[i];
        info[i] = pairing_smem(keys, pair >> 28, pair & 0xfffffff, tables, rounds).r[0] & 0xfffffff;
        indices[i] = i;
    }
};

struct Unpack {
    Word const* first;
    Word const* second;
    uint64_t* meta;
    uint32_t* xs;
    uint32_t* info = nullptr;
    uint32_t* indices = nullptr;
    uint32_t bin = 0;
    uint32_t base = 0;
    bool full = false;
    POS2_DEVICE_INLINE void operator()(uint32_t i) const
    {
        meta[i] = first[i].get();
        if (second) {
            auto const data = second[i].get();
            if (info) {
                xs[i] = uint32_t(data);
                info[i] = (bin << 24) | uint32_t(data >> 32);
                if (indices) indices[i] = base + i;
            } else {
                xs[i] = uint32_t(data >> (full ? 0 : (bin % 2) * 28)) & 0xfffffff;
            }
        }
    }
};

// Keep a sorted right band in columns 0..3. The next two columns hold
// a slice of left rows and its packed input, followed by the result page.
template<class Device>
class Pass {
    Device& gpu;
    Buffers const& buf;
    Slots& storage;
    unsigned left, right, last, keep;
    unsigned first_band = 0;
    Shape const& shape;
    std::function<void()> const& check;

    void read_rows(uint64_t* output, uint64_t const* sorted, uint32_t count)
    {
        if (buf.plan.stage_host) gpu.copy(output, sorted, count * sizeof(uint64_t));
        else gpu.read(output, sorted, count * sizeof(uint64_t));
    }

    void read_tiles(uint64_t* output, uint64_t const* sorted, uint32_t count, unsigned bin,
                    uint32_t total, pos2gpu::replay::Receive const& receive)
    {
        // finish() has consumed the last scatter counts. Reuse those
        // device words for the end offsets of this sorted band.
        constexpr auto tiles = pos2gpu::replay::tiles_per_band;
        uint32_t ends[tiles];
        gpu.apply(tiles, TileEnds{sorted, buf.counts, count, bin});
        gpu.read(ends, buf.counts, sizeof(ends));
        if (ends[tiles - 1] != count) throw std::runtime_error("incomplete GPU replay band");
        uint32_t offset = 0;
        for (unsigned i = 0; i < tiles; ++i) {
            auto const rows = ends[i] - offset;
            if (ends[i] < offset || ends[i] > count || rows > pos2gpu::replay::tile_rows)
                throw std::length_error("GPU replay exceeds the writer window");
            if (rows) read_rows(output, sorted + offset, rows);
            receive(0, bin * tiles + i, {output, rows}, total);
            offset = ends[i];
        }
    }

    unsigned left_only() const { return buf.plan.packed() ? 4u : left; }
    Field field(unsigned stage, unsigned bin) const
    {
        if (stage == 1) return Field::pair;
        return bin / 4 == left_only() ? Field::x : Field::key_x;
    }

    void store(Runs& rows, unsigned stage, unsigned pass, uint32_t count,
               uint64_t const* meta, uint32_t const* keys, uint32_t const* xs)
    {
        // When Xs span RAM and VRAM, scatter to a device page first.
        auto const stride = ProbeLayout(stage, buf.plan.packing, buf.plan.wide_probes).stride;
        auto const direct = !stage && buf.plan.device_slots >= 16 * shape.x_slots;
        auto* page_out = direct ? storage.device : reinterpret_cast<Word*>(buf.work + 4 * stride);
        auto* counts = buf.counts + pass * 16;
        auto const indexed = buf.plan.indexed(stage);
        // Scatter all bins with the same stride. A left-only bin uses
        // only the front of its staging area during transfer.
        IndexedColumn const column(stage == 2 ? page_out + shape.page_rows : page_out,
                                   stage == 2 ? Field::key_x : Field::pair, shape);
        if (indexed) {
            auto const left_section = stage == 2 ? left_only() : 4u;
            IndexRows<typename Device::Counter> store{column, meta, keys, xs, page_out, false,
                                                      stage == 1 ? 15u : keep, left_section};
            store_column(gpu, count, store, counts);
        } else {
            gpu.scatter(count, Partition{stage, counts, page_out, meta, keys, xs, keep, pass, shape.rows,
                                         shape.page_rows, direct ? shape.x_slots : 0});
        }
        if (!stage) {
            if (!direct) {
                for (unsigned bin = 0; bin < 16; ++bin) {
                    auto* dst = reinterpret_cast<uint32_t*>(storage.address(bin * shape.x_slots));
                    gpu.copy(dst + pass * shape.rows, reinterpret_cast<uint32_t*>(page_out) + bin * shape.rows,
                             shape.rows * sizeof(uint32_t));
                }
            }
            return;
        }
        // The scatter occupies two pages, ending before column six
        // (eight for narrow probes). Reuse the retired output there.
        auto* packed = reinterpret_cast<Word*>(buf.work + (stride == shape.page_rows ? 8 : 6) * stride);
        if (!indexed && stage == 2 && !buf.plan.packed()) {
            auto* src = page_out + shape.page_rows + 4 * left * shape.rows;
            gpu.apply(2 * shape.rows, PackLeft{src, packed, counts + 4 * left, shape.rows});
        }
        for (unsigned bin = 0; bin < 16; ++bin) {
            if (stage == 2 && !(keep & (1u << (bin / 4)))) continue;
            // Validate the totals for every output band, but only
            // transfer the fragments this pass will actually write.
            if (stage == 3 && bin - first_band >= shape.width) continue;
            auto& run = rows.at[bin][pass];
            auto* src = page_out + bin * shape.rows;
            if (!indexed || stage != 1) storage.put(gpu, run.first, src);
            if (indexed) {
                auto const kind = field(stage, bin);
                storage.assign_column(rows.at[bin], kind, pass);
                auto* data = reinterpret_cast<uint8_t*>(column.offsets(bin));
                storage.column_parts(rows.at[bin], kind, pass, [&](unsigned slot, size_t offset, size_t start, size_t len) {
                    gpu.copy(reinterpret_cast<uint8_t*>(storage.address(slot)) + offset, data + start, len);
                });
            } else if (stage == 2 && bin / 4 == left_only()) {
                if (bin % 2) run.second = rows.at[bin - 1][pass].second;
                else storage.put(gpu, run.second, packed + (bin % 4 / 2) * shape.rows);
            } else if (stage == 2) storage.put(gpu, run.second, src + shape.page_rows);
        }
    }

    uint32_t finish(Runs& rows)
    {
        gpu.read(rows.count, buf.counts, shape.counts_size);
        uint32_t total = 0;
        for (auto const& bins : rows.count)
            for (auto n : bins) {
                if (n > shape.rows) throw Overflow("k28 replay run exceeded its row allowance");
                total += n;
            }
        if (!total) throw std::runtime_error("empty k28 replay table");
        return total;
    }

    template<class T>
    uint32_t gather(Runs const& rows, unsigned bin, T* dst, T* second,
                    unsigned first, unsigned count)
    {
        uint32_t n = 0;
        for (unsigned i = first; i < first + count; ++i) {
            auto const& run = rows.at[bin][i];
            auto const size = rows.count[i][bin];
            if constexpr (std::is_same_v<T, uint32_t>) {
                auto* xs = reinterpret_cast<uint32_t*>(storage.address(bin * shape.x_slots));
                gpu.copy(dst + n, xs + i * shape.rows, size * sizeof(T));
            } else {
                storage.get(gpu, dst + n, run.first, size * sizeof(T));
                if (second) storage.get(gpu, second + n, run.second, size * sizeof(T));
            }
            n += size;
        }
        return n;
    }

    // Gather a batch into the same staging columns used for 56-bit
    // inputs. Only the indexed column retains gaps between runs.
    uint32_t expand(Runs const& rows, unsigned bin, unsigned first, unsigned count, Word* packed, Word* full,
                    uint64_t* meta, uint32_t* xs = nullptr, uint32_t* info = nullptr,
                    uint32_t* indices = nullptr, unsigned base = 0)
    {
        if (count > ExpandColumns::max_runs) throw std::logic_error("k28 replay exceeded its input slice");
        auto const kind = field(full ? 2 : 1, bin);
        IndexedColumn const column(packed, kind, shape);
        ExpandColumns restore{column, full, meta, xs, info, indices, bin, base, kind == Field::x};
        uint32_t n = 0;
        for (unsigned j = 0; j < count; ++j) {
            auto const i = first + j;
            auto const size = rows.count[i][bin];
            restore.start[j] = n;
            if (full) storage.get(gpu, full + n, rows.at[bin][i].first, size * sizeof(Word));
            auto* data = reinterpret_cast<uint8_t*>(column.offsets(j));
            storage.column_parts(rows.at[bin], kind, i, [&](unsigned slot, size_t offset, size_t start, size_t len) {
                gpu.copy(data + start, reinterpret_cast<uint8_t*>(storage.address(slot)) + offset, len);
            });
            n += size;
        }
        gpu.apply(count * ExpandColumns::threads, restore);
        return n;
    }

    // Xs and T1 rebuild their discarded keys once per right band. The
    // first match needs only X on the left, and the second only metadata.
    uint32_t prepare(Runs const& rows, ProbeLayout layout, unsigned stage, unsigned bin, unsigned start,
                     uint32_t*& sorted, uint64_t*& other)
    {
        auto* cols = buf.work;
        auto const stride = layout.stride;
        auto const slice_runs = stride / (4 * shape.rows);
        auto const slice = slice_runs * shape.rows;
        auto* input = reinterpret_cast<Word*>(cols + 2 * stride);
        auto* meta = reinterpret_cast<uint64_t*>(cols + 4 * stride);
        auto const keys = make_keys(gpu.cfg.plot_id.data());
        uint32_t n = 0;
        if (stage == 1) {
            auto* xs = cols + 4 * stride;
            n = gather(rows, bin, xs, static_cast<uint32_t*>(nullptr), start, layout.runs());
            auto* raw = reinterpret_cast<uint64_t*>(cols);
            if (n) {
                gpu.hash_rows(n, XsKeys{keys, xs, raw});
                auto* result = gpu.sort_words(raw, raw + 2 * stride, n, 24);
                if (result != raw) gpu.copy(raw, result, n * sizeof(uint64_t));
            }
            other = raw;
            return n;
        }
        uint32_t* xs = nullptr;
        if (stage == 2) {
            auto const indexed = buf.plan.indexed(1);
            n = indexed ? expand(rows, bin, start, layout.runs(), input, nullptr, meta)
                        : gather(rows, bin, input, static_cast<Word*>(nullptr), start, layout.runs());
            if (n) gpu.hash_rows(n, PairKeys{keys, indexed ? nullptr : input, meta, cols, cols + stride, gpu.cfg.strength - 2});
        } else {
            xs = cols + 6 * stride;
            for (unsigned i = start; i < start + layout.runs(); i += slice_runs) {
                if (buf.plan.indexed(2)) {
                    n += expand(rows, bin, i, slice_runs, input + slice, input, meta + n, xs + n,
                                cols + n, cols + stride + n, n);
                    continue;
                }
                auto const len = gather(rows, bin, input, input + slice, i, slice_runs);
                if (len) gpu.apply(len, Unpack{input, input + slice, meta + n, xs + n,
                                               cols + n, cols + stride + n, bin, n});
                n += len;
            }
        }
        if (n) {
            sorted = gpu.sort(cols, cols + 2 * stride, stride, n);
            other = reinterpret_cast<uint64_t*>(sorted == cols ? cols + 2 * stride : cols);
            gpu.apply(n, Permute{meta, xs, other, sorted + stride});
        }
        return n;
    }

    void match(Runs const& src, Runs& dst, unsigned stage, unsigned section, unsigned neighbor, bool retire)
    {
        auto* offsets = static_cast<uint64_t*>(buf.index);
        auto const keys = stage == 1 ? 4u : 1u << gpu.cfg.strength;
        ProbeLayout const layout(stage, buf.plan.packing, buf.plan.wide_probes);
        auto const stride = layout.stride;
        auto const slice_runs = stride / (4 * shape.rows);
        bool const narrow = stride == shape.page_rows;
        auto const slice = slice_runs * shape.rows;
        for (unsigned step = 0; step < layout.steps(); ++step) {
            check();
            unsigned const part = step / layout.pieces;
            unsigned const start = layout.start(step);
            unsigned const bin = neighbor * 4 + part;
            auto const begin = section * keys + part * (keys / 4);
            uint32_t* sorted = nullptr;
            uint64_t* right_meta = nullptr;
            auto const nr = prepare(src, layout, stage, bin, start, sorted, right_meta);
            // A prefix directory describes the sorted right input. Build it
            // once per piece, before set_offsets supplies each left range.
            // Exact directories are built by the first probe itself.
            if (nr && buf.plan.prefix_only) {
                if (stage == 1) gpu.prepare_first(right_meta, nr);
                else gpu.prepare(sorted, nr);
            }
            if (retire) storage.retire(src, bin, stage, start, layout.runs());
            bool indexed = false;
            for (unsigned slice_id = 0; slice_id < layout.slices(); ++slice_id) {
                auto const output_bin = stage == 3 && !buf.plan.packed() ?
                    (section == left ? part : 4 + part) : bin;
                auto const pass = layout.page_index(output_bin, step, slice_id);
                auto const first = section * 4 + slice_id * layout.left_bins();
                // The sorted right inputs have moved out of the way.
                // End the result page before the live match directory.
                bool const shared = sort_reuse(buf.plan) != 0;
                auto const offset = shared ? 6 * stride - stride / 8 : (layout.widened ? 6 : narrow ? 9 : 7) * stride;
                auto* out = reinterpret_cast<uint64_t*>(buf.work + offset);
                auto* info = stage == 1 ? buf.work + (shared ? 5 : narrow ? 8 : 6) * stride : nullptr;
                uint32_t* bits = nullptr;
                uint64_t made = 0;
                if (nr && stage == 1) {
                    auto* x = buf.work + 4 * stride;
                    // In a shared arena column five already holds the
                    // keys for the result page. Stream Xs through four.
                    auto const chunk = std::min(shape.runs, (shared ? 1 : 4) * stride / shape.rows);
                    for (unsigned i = 0; i < layout.left_bins() * shape.runs; i += chunk) {
                        auto const n = gather(src, first + i / shape.runs, x, static_cast<uint32_t*>(nullptr),
                                              i % shape.runs, chunk);
                        if (!n) continue;
                        set_offsets(gpu, offsets, section, bin, n, nr, keys, nullptr);
                        made += gpu.first_range(right_meta, nr, out + made, info + made, shape.page_rows - made,
                                                begin, 1, {x, n}, indexed);
                        if (made > shape.page_rows) throw Overflow("k28 replay match exceeded its result page");
                        indexed = true;
                    }
                } else if (nr) {
                    auto* left_meta = reinterpret_cast<uint64_t*>(buf.work + 4 * stride);
                    auto* lx = reinterpret_cast<uint32_t*>(left_meta + slice);
                    auto* input = reinterpret_cast<Word*>(buf.work + 5 * stride);
                    auto* second = stage == 3 ? input + slice : nullptr;
                    if (stage == 2) {
                        info = sorted + stride;
                        bits = narrow ? buf.work + 8 * stride : info + shape.page_rows;
                    }
                    gpu.begin_matches();
                    for (unsigned i = 0; i < layout.left_bins() * shape.runs; i += slice_runs) {
                        auto const source = first + i / shape.runs;
                        auto const full = buf.plan.packed() || section != left;
                        uint32_t n;
                        if (buf.plan.indexed(stage - 1)) {
                            n = expand(src, source, i % shape.runs, slice_runs, second ? second : input,
                                       second ? input : nullptr, left_meta, lx);
                        } else {
                            n = gather(src, source, input, second, i % shape.runs, slice_runs);
                            if (n) gpu.apply(n, Unpack{input, second, left_meta, lx, nullptr, nullptr, source, 0, full});
                        }
                        if (!n) continue;
                        set_offsets(gpu, offsets, section, bin, n, nr, keys, sorted);
                        if (stage == 2)
                            gpu.second(left_meta, nr, right_meta, sorted, 0, out, info, bits, shape.page_rows,
                                       begin, begin + keys / 4, n, indexed);
                        else
                            gpu.third(left_meta, lx, nr, right_meta, sorted + stride, sorted, 0, out, shape.page_rows,
                                      begin, begin + keys / 4, n, indexed);
                        indexed = true;
                    }
                    made = gpu.match_count();
                }
                if (made > shape.page_rows) throw Overflow("k28 replay match exceeded its result page");
                store(dst, stage, pass, uint32_t(made), out, info, bits);
            }
        }
    }

public:
    Pass(Device& device, Buffers const& buffers, Slots& store, unsigned pass, std::function<void()> const& poll)
        : gpu(device), buf(buffers), storage(store),
          left(cycle[pass]), right(cycle[pass + 1]), last(buffers.plan.halves() ? cycle[pass + 2] : right),
          keep(buffers.plan.packed() ? 15u : (1u << left) | (1u << right) | (1u << last)),
          shape(store.shape), check(poll) {}

    Tables run(unsigned pass, pos2gpu::replay::Receive const& receive)
    {
        first_band = pass / buf.plan.runs_per_range() * shape.width;
        // A pass needs only two directories. Each stage consumes all
        // live entries of its input before the next one can reuse it.
        // Keep the largest sliced layout off the worker thread's stack.
        auto tables = std::make_unique<std::array<Runs, 2>>();
        auto& [xs, first] = *tables;
        gpu.begin("replay Xs");
        gpu.zero(buf.counts, shape.counts_size);
        auto const width = (1u << 28) / shape.runs;
        for (unsigned i = 0; i < shape.runs; ++i) {
            check();
            gpu.generate(buf.work, buf.work + shape.page_rows, i * width, width);
            store(xs, 0, i, width, nullptr, buf.work, buf.work + shape.page_rows);
        }
        if (finish(xs) != (1u << 28)) throw std::runtime_error("incomplete replay Xs");

        auto build = [&](Runs const& src, Runs& dst, unsigned stage) {
            gpu.zero(buf.counts, shape.counts_size);
            // Walk the cycle backwards: each next right section was just
            // the left, so its last read can immediately release the band.
            for (unsigned i = 0; i < 4; ++i) {
                auto const edge = (4 - i) % 4;
                match(src, dst, stage, cycle[edge], cycle[edge + 1], i != 0);
            }
            for (unsigned i = 0; i < 4; ++i) storage.retire(src, cycle[1] * 4 + i, stage);
            return finish(dst);
        };
        gpu.begin("replay T1");
        auto const t1 = build(xs, first, 1);
        gpu.begin("replay T2");
        auto& second = xs;
        auto const t2 = build(first, second, 2);
        gpu.begin("replay T3");
        auto& fragments = first;
        uint32_t t3;
        if (buf.plan.packed()) t3 = build(second, fragments, 3);
        else {
            gpu.zero(buf.counts, shape.counts_size);
            // Walk backwards. The shared section is read on the left
            // before its final use on the right releases both columns.
            if (buf.plan.halves()) match(second, fragments, 3, right, last, true);
            match(second, fragments, 3, left, right, true);
            for (unsigned i = 0; i < 4; ++i) storage.retire(second, left * 4 + i, 3);
            t3 = finish(fragments);
        }
        auto* output = storage.readback(gpu, fragments, first_band, pass + 1 == buf.plan.pass_count());

        gpu.begin("replay sort");
        auto* input = reinterpret_cast<Word*>(buf.work);
        auto const runs = shape.fragment_runs;
        auto const parts = unsigned(buf.plan.packing);
        auto const chunk = runs / parts;
        auto* raw = reinterpret_cast<uint64_t*>(buf.work) + chunk * shape.rows;
        // A later range recomputes the same tables. Only sort and
        // transfer the bands the writer can keep from this traversal.
        auto const run = pass % buf.plan.runs_per_range();
        auto const size = pos2gpu::replay::range_width(first_band, shape.width);
        for (unsigned bin = first_band; bin < first_band + size; ++bin) {
            check();
            uint32_t n = 0;
            uint64_t ends[1 + unsigned(packings.back())]{};
            for (unsigned i = 0; i < runs; i += chunk) {
                auto const count = gather(fragments, bin, input, static_cast<Word*>(nullptr), i, chunk);
                ends[1 + i / chunk] = n + count;
                if (!count) continue;
                gpu.apply(count, Unpack{input, nullptr, raw, nullptr});
                auto* sorted = gpu.sort_words(raw, reinterpret_cast<uint64_t*>(buf.work), count, 52);
                if (buf.plan.tiled_readback) read_tiles(output, sorted, count, bin, t3, receive);
                else read_rows(output + n, sorted, count);
                n += count;
            }
            if (buf.plan.tiled_readback) {
                if (!n) throw std::runtime_error("invalid sorted GPU replay band");
                continue;
            }
            auto* sorted = output;
            if (parts > 1 && n) {
                // Both ranges belong to the retired table. Release the
                // CPU grant before the receiver starts its writer.
                auto* other = output + shape.rows * runs;
                auto lanes = pos2gpu::detail::host_sort_lanes(gpu.cfg, n);
                auto permit = gpu.cfg.reserve_host_threads ? gpu.cfg.reserve_host_threads(lanes) : nullptr;
                sorted = pos2gpu::detail::merge_fragment_tiles(output, other, {ends, parts + 1},
                                                               uint64_t(bin) << 52, 52, lanes);
            }
            receive(run, bin, {sorted, n}, t3);
        }
        gpu.end();
        return {t1, t2, t3};
    }
};

template<class Device, class Validate>
void generate(Device& gpu, Buffers const& buffers, pos2gpu::replay::Receive const& receive,
              std::function<void()> const& check, Validate validate)
{
    Slots storage(buffers);
    Tables first{};
    uint64_t total = 0;
    auto const runs = buffers.plan.runs_per_range();
    if (!runs || !buffers.plan.width || buffers.plan.width > pos2gpu::replay::bands)
        throw std::logic_error("invalid GPU replay traversal");
    for (unsigned pass = 0; pass < buffers.plan.pass_count(); ++pass) {
        storage.start_pass();
        auto const edge = (pass % runs) * (pos2gpu::replay::sections / runs);
        auto const rows = Pass<Device>(gpu, buffers, storage, edge, check).run(pass, receive);
        if (!pass) {
            first = rows;
            validate(rows.first);
        } else if (first.first != rows.first || first.second != rows.second)
            throw std::runtime_error("inconsistent k28 replay table sizes");
        if (pass < runs) total += rows.third;
    }
    if (total > capacity) throw Overflow("k28 replay exceeds the fragment limit");
}

} // namespace pos2gpu::resident::replay
