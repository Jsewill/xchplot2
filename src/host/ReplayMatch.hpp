// Walk one T3 edge per pass. Keep only the two T2 sections that edge
// reads, and rebuild the input match keys when searching a right band.
#pragma once

#include "gpu/AesHashGpu.cuh"
#include "host/BandedMatch.hpp"
#include "host/GpuCleanup.hpp"
#include "host/GpuPipeline.hpp"
#include "host/ReplayLayout.hpp"

#include <memory>
#include <type_traits>

namespace pos2gpu::resident::replay {

// A T1 pair or final fragment has 56 bits. A T2 row adds 28 X bits
// and 24 key bits (the band supplies the other four). Two slots suffice.
struct Word {
    uint8_t bytes[7];

    POS2_HOST_DEVICE_INLINE void put(uint64_t value)
    {
        for (unsigned j = 0; j < 7; ++j) bytes[j] = uint8_t(value >> (8 * j));
    }
    POS2_HOST_DEVICE_INLINE uint64_t get() const
    {
        uint64_t value = 0;
        for (unsigned j = 0; j < 7; ++j) value |= uint64_t(bytes[j]) << (8 * j);
        return value;
    }
};
static_assert(sizeof(Word) * rows_per_run == slot_bytes);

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
        : index_size(index_bytes(strength, 0)), plan(layout)
    {
        allocate(counter, sizeof(uint64_t), "d_counter");
        allocate(counts, counts_bytes, "d_replay_counts");
        allocate(index, index_size, "d_replay_index");
        allocate(work, arena, "d_replay_arena");
        if (plan.windowed) allocate(membership, window::membership, "d_replay_membership");
        allocate(rows, plan.device_slots * slot_bytes, "d_replay_rows");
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
        auto const count = bytes / sizeof(uint64_t);
        if (!staged) {
            if (auto* ptr = streaming_alloc_pinned_uint64(count)) return Transfer(ptr, Release{bytes});
        }
        return Transfer(new uint64_t[count], Release{0});
    }

    // With a registered transfer window only the CPU touches these rows.
    // All copies through the window complete before its next use.
    pos2gpu::replay::Plan plan;
    Transfer host;
    Word* device;

    explicit Slots(Buffers const& buffers)
        : plan(buffers.plan), host(allocate(host_table(plan.device_slots), plan.stage_host)), device(buffers.rows) {}

    Word* address(unsigned slot) const
    {
        if (slot < plan.device_slots) return device + slot * rows_per_run;
        return reinterpret_cast<Word*>(host.get()) + (slot - plan.device_slots) * rows_per_run;
    }

    template<class Device>
    void put(Device& gpu, unsigned& slot, void const* source)
    {
        slot = take();
        gpu.copy(address(slot), source, slot_bytes);
    }

    template<class Device>
    void get(Device& gpu, void* dst, unsigned slot, size_t bytes) const
    {
        if (bytes) gpu.copy(dst, address(slot), bytes);
    }

    // A quarter table fits entirely on the GPU. Retire the remaining
    // host runs before lending their storage to the sorted readback.
    // Only the last pass needs to free it for another compressed run.
    template<class Device>
    uint64_t* readback(Device& gpu, Runs& result, bool last)
    {
        for (auto& bin : result.at) {
            for (unsigned i = 0; i < producers / 4; ++i) {
                auto& slot = bin[i].first;
                if (slot < plan.device_slots) continue;
                auto const dst = take();
                if (dst >= plan.device_slots) throw std::logic_error("k28 replay fragments exceed device slots");
                if (plan.stage_host) gpu.copy(address(dst), address(slot), slot_bytes);
                else gpu.write(address(dst), address(slot), slot_bytes);
                slot = dst;
            }
        }
        if (last) {
            host.reset();
            host = allocate(output_bytes, plan.stage_host);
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
    unsigned left, right, pass;

    POS2_DEVICE_INLINE unsigned bin(uint32_t i) const
    {
        return stage == 3 ? uint32_t(meta[i] >> 52) & 15 : keys[i] >> 24;
    }

    POS2_DEVICE_INLINE void store(uint32_t i, uint32_t b, uint32_t j) const
    {
        if (j >= rows_per_run) return;
        auto const offset = b * rows_per_run + j;
        if (!stage) {
            auto* band_start = reinterpret_cast<uint32_t*>(out + b * xs_slots * rows_per_run);
            band_start[pass * rows_per_run + j] = xs[i];
        } else if (stage == 2) {
            if (b / 4 != left && b / 4 != right) return;
            // Only eight bins survive. Store their two columns in the
            // same space as sixteen single-column bins.
            auto const row = ((b / 4 == left ? 0 : 4) + b % 4) * rows_per_run + j;
            out[row].put(meta[i]);
            out[row + page / 2].put((uint64_t(keys[i] & 0xffffffu) << 32) | xs[i]);
        } else {
            out[offset].put(meta[i]);
        }
    }
};

// No search ever uses the keys of a left T2 bin. Store adjacent
// bins at the same offset in opposite halves of one 56-bit word.
// Their counts need not agree. Never read the unused end of a run.
struct PackLeft {
    Word const* input;
    Word* output;
    uint32_t const* counts;
    POS2_DEVICE_INLINE void operator()(uint32_t i) const
    {
        auto const bin = (i / rows_per_run) * 2;
        auto const row = i % rows_per_run;
        auto const* pair = input + bin * rows_per_run + row;
        auto const lo = row < counts[bin] ? pair->get() & 0xfffffff : 0;
        auto const hi = row < counts[bin + 1] ? pair[rows_per_run].get() & 0xfffffff : 0;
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
        auto const pair = pairs[i].get();
        meta[i] = pair;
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
    POS2_DEVICE_INLINE void operator()(uint32_t i) const
    {
        meta[i] = first[i].get();
        if (second) {
            auto const data = second[i].get();
            if (info) {
                xs[i] = uint32_t(data);
                info[i] = (bin << 24) | uint32_t(data >> 32);
                indices[i] = base + i;
            } else {
                xs[i] = uint32_t(data >> ((bin % 2) * 28)) & 0xfffffff;
            }
        }
    }
};

// Keep a sorted right band in columns 0..3. The next two columns hold
// a slice of left rows and its packed input. Column 7 collects matches.
template<class Device>
class Pass {
    Device& gpu;
    Buffers const& buf;
    Slots& storage;
    unsigned left, right;
    std::function<void()> const& check;

    void store(Runs& rows, unsigned stage, unsigned pass, uint32_t count,
               uint64_t const* meta, uint32_t const* keys, uint32_t const* xs)
    {
        auto* page_out = stage ? reinterpret_cast<Word*>(buf.work + 4 * column) : storage.device;
        auto* counts = buf.counts + pass * 16;
        gpu.scatter(count, Partition{stage, counts, page_out, meta, keys, xs, left, right, pass});
        if (!stage) return;
        auto* packed = reinterpret_cast<Word*>(buf.work + 5 * column);
        if (stage == 2)
            gpu.apply(2 * rows_per_run, PackLeft{page_out + page / 2, packed, counts + 4 * left});
        for (unsigned bin = 0; bin < 16; ++bin) {
            auto& run = rows.at[bin][pass];
            if (stage == 2) {
                if (bin / 4 != left && bin / 4 != right) continue;
                auto* src = page_out + ((bin / 4 == left ? 0 : 4) + bin % 4) * rows_per_run;
                storage.put(gpu, run.first, src);
                if (bin / 4 == right)
                    storage.put(gpu, run.second, src + page / 2);
                else if (bin % 2)
                    run.second = rows.at[bin - 1][pass].second;
                else
                    storage.put(gpu, run.second, packed + (bin % 4 / 2) * rows_per_run);
            } else {
                storage.put(gpu, run.first, page_out + bin * rows_per_run);
            }
        }
    }

    uint32_t finish(Runs& rows)
    {
        gpu.read(rows.count, buf.counts, counts_bytes);
        uint32_t total = 0;
        for (auto const& bins : rows.count)
            for (auto n : bins) {
                if (n > rows_per_run) throw Overflow("k28 replay run exceeded its row allowance");
                total += n;
            }
        if (!total) throw std::runtime_error("empty k28 replay table");
        return total;
    }

    template<class T>
    uint32_t gather(Runs const& rows, unsigned bin, T* dst, T* second = nullptr,
                    unsigned first = 0, unsigned count = producers)
    {
        uint32_t n = 0;
        for (unsigned i = first; i < first + count; ++i) {
            auto const& run = rows.at[bin][i];
            auto const size = rows.count[i][bin];
            if constexpr (std::is_same_v<T, uint32_t>) {
                auto* xs = reinterpret_cast<uint32_t*>(storage.device + bin * xs_slots * rows_per_run);
                gpu.copy(dst + n, xs + i * rows_per_run, size * sizeof(T));
            } else {
                storage.get(gpu, dst + n, run.first, size * sizeof(T));
                if (second) storage.get(gpu, second + n, run.second, size * sizeof(T));
            }
            n += size;
        }
        return n;
    }

    static constexpr unsigned slice_runs = producers / 8;
    static constexpr unsigned slice = slice_runs * rows_per_run;

    // Xs and T1 rebuild their discarded keys once per right band. The
    // first match needs only X on the left, and the second only metadata.
    uint32_t prepare(Runs const& rows, unsigned stage, unsigned bin, unsigned start, uint32_t*& sorted, uint64_t*& other)
    {
        auto* cols = buf.work;
        auto* input = reinterpret_cast<Word*>(cols + 2 * column);
        auto* meta = reinterpret_cast<uint64_t*>(cols + 4 * column);
        auto const keys = make_keys(gpu.cfg.plot_id.data());
        uint32_t n = 0;
        if (stage == 1) {
            auto* xs = cols + 4 * column;
            n = gather(rows, bin, xs);
            auto* raw = reinterpret_cast<uint64_t*>(cols);
            if (n) {
                gpu.hash_rows(n, XsKeys{keys, xs, raw});
                auto* result = gpu.sort_words(raw, raw + band, n, 24);
                if (result != raw) gpu.copy(raw, result, n * sizeof(uint64_t));
            }
            other = raw;
            return n;
        }
        uint32_t* xs = nullptr;
        if (stage == 2) {
            n = gather(rows, bin, input, static_cast<Word*>(nullptr), start, producers / 2);
            if (n) gpu.hash_rows(n, PairKeys{keys, input, meta, cols, cols + column, gpu.cfg.strength - 2});
        } else {
            xs = cols + 6 * column;
            for (unsigned i = start; i < start + producers / 2; i += slice_runs) {
                auto const len = gather(rows, bin, input, input + slice, i, slice_runs);
                if (len) gpu.apply(len, Unpack{input, input + slice, meta + n, xs + n,
                                               cols + n, cols + column + n, bin, n});
                n += len;
            }
        }
        if (n) {
            sorted = gpu.sort(cols, cols + 2 * column, column, n);
            other = reinterpret_cast<uint64_t*>(sorted == cols ? cols + 2 * column : cols);
            gpu.apply(n, Permute{meta, xs, other, sorted + column});
        }
        return n;
    }

    void match(Runs const& src, Runs& dst, unsigned stage, unsigned section, unsigned neighbor, bool retire)
    {
        auto* offsets = static_cast<uint64_t*>(buf.index);
        auto const keys = stage == 1 ? 4u : 1u << gpu.cfg.strength;
        ProbeLayout const layout(stage);
        for (unsigned step = 0; step < layout.steps(); ++step) {
            check();
            unsigned const part = step / layout.pieces;
            unsigned const start = layout.start(step);
            unsigned const bin = neighbor * 4 + part;
            auto const begin = section * keys + part * (keys / 4);
            uint32_t* sorted = nullptr;
            uint64_t* right_meta = nullptr;
            auto const nr = prepare(src, stage, bin, start, sorted, right_meta);
            if (retire) storage.retire(src, bin, stage, start, layout.runs());
            bool indexed = false;
            for (unsigned slice_id = 0; slice_id < layout.slices(); ++slice_id) {
                auto const pass = layout.page_index(stage == 3 ? part : bin, step, slice_id);
                auto const first = section * 4 + slice_id * layout.pieces;
                auto* out = reinterpret_cast<uint64_t*>(buf.work + 7 * column);
                auto* info = stage == 1 ? buf.work + 6 * column : nullptr;
                uint32_t* bits = nullptr;
                uint64_t made = 0;
                if (nr && stage == 1) {
                    auto* x = buf.work + 4 * column;
                    auto const n = gather(src, first, x);
                    if (n) {
                        set_offsets(gpu, offsets, section, bin, n, nr, keys, nullptr);
                        made = gpu.first_range(right_meta, nr, out, info, page, begin, 1, {x, n});
                    }
                } else if (nr) {
                    auto* left_meta = reinterpret_cast<uint64_t*>(buf.work + 4 * column);
                    auto* lx = reinterpret_cast<uint32_t*>(left_meta + slice);
                    auto* input = reinterpret_cast<Word*>(buf.work + 5 * column);
                    auto* second = stage == 3 ? input + slice : nullptr;
                    if (stage == 2) {
                        info = sorted + column;
                        bits = info + page;
                    }
                    gpu.begin_matches();
                    for (unsigned i = 0; i < 2 * producers; i += slice_runs) {
                        auto const n = gather(src, first + i / producers, input, second, i % producers, slice_runs);
                        if (!n) continue;
                        gpu.apply(n, Unpack{input, second, left_meta, lx, nullptr, nullptr, first + i / producers});
                        set_offsets(gpu, offsets, section, bin, n, nr, keys, sorted);
                        if (stage == 2)
                            gpu.second(left_meta, nr, right_meta, sorted, 0, out, info, bits, page,
                                       begin, begin + keys / 4, n, indexed);
                        else
                            gpu.third(left_meta, lx, nr, right_meta, sorted + column, sorted, 0, out, page,
                                      begin, begin + keys / 4, n, indexed);
                        indexed = true;
                    }
                    made = gpu.match_count();
                }
                if (made > page) throw Overflow("k28 replay match exceeded its result page");
                store(dst, stage, pass, uint32_t(made), out, info, bits);
            }
        }
    }

public:
    Pass(Device& device, Buffers const& buffers, Slots& store, unsigned pass, std::function<void()> const& poll)
        : gpu(device), buf(buffers), storage(store),
          left(cycle[pass]), right(cycle[pass + 1]), check(poll) {}

    Tables run(unsigned pass, pos2gpu::replay::Receive const& receive)
    {
        Runs xs, first, second, fragments;
        gpu.begin("replay Xs");
        gpu.zero(buf.counts, counts_bytes);
        constexpr auto width = (1u << 28) / producers;
        for (unsigned i = 0; i < producers; ++i) {
            check();
            gpu.generate(buf.work, buf.work + page, i * width, width);
            store(xs, 0, i, width, nullptr, buf.work, buf.work + page);
        }
        if (finish(xs) != (1u << 28)) throw std::runtime_error("incomplete replay Xs");

        auto build = [&](Runs const& src, Runs& dst, unsigned stage) {
            gpu.zero(buf.counts, counts_bytes);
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
        auto const t2 = build(first, second, 2);
        gpu.begin("replay T3");
        gpu.zero(buf.counts, counts_bytes);
        match(second, fragments, 3, left, right, true);
        for (unsigned i = 0; i < 4; ++i) storage.retire(second, left * 4 + i, 3);
        auto const t3 = finish(fragments);
        auto* output = storage.readback(gpu, fragments, pass + 1 == pos2gpu::replay::passes);

        gpu.begin("replay sort");
        auto* input = reinterpret_cast<Word*>(buf.work);
        auto* raw = reinterpret_cast<uint64_t*>(buf.work + band);
        for (unsigned bin = 0; bin < 16; ++bin) {
            check();
            auto const n = gather(fragments, bin, input, static_cast<Word*>(nullptr), 0, producers / 4);
            if (n) {
                gpu.apply(n, Unpack{input, nullptr, raw, nullptr});
                auto* sorted = gpu.sort_words(raw, raw + band / 4, n, 52);
                if (storage.plan.stage_host) gpu.copy(output, sorted, n * sizeof(uint64_t));
                else gpu.read(output, sorted, n * sizeof(uint64_t));
            }
            receive(pass, bin, {output, n});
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
    for (unsigned pass = 0; pass < pos2gpu::replay::passes; ++pass) {
        storage.start_pass();
        auto const rows = Pass<Device>(gpu, buffers, storage, pass, check).run(pass, receive);
        if (!pass) {
            first = rows;
            validate(rows.first);
        } else if (first.first != rows.first || first.second != rows.second)
            throw std::runtime_error("inconsistent k28 replay table sizes");
        total += rows.third;
    }
    if (total > capacity) throw Overflow("k28 replay exceeds the fragment limit");
}

} // namespace pos2gpu::resident::replay
