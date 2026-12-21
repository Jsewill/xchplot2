// The discrete Level Zero engine can reset when successive small transfers
// touch different addresses across a multi-GiB table. Keep GPU accesses to
// host rows in one registered run. Only the CPU walks the full host table.
#pragma once

#include "host/BandedMatch.hpp"

#include <array>
#include <cstring>
#include <map>

namespace pos2gpu::resident {

struct BandTransfer {
    uint64_t* window = nullptr;
    // All device columns, including split key and metadata columns, come
    // from the streaming allocator. Runs never straddle two allocations.
    std::map<void*, size_t> const* allocations = nullptr;
    uint64_t* device_run = nullptr;

    bool device(void const* ptr) const
    {
        auto it = allocations->upper_bound(const_cast<void*>(ptr));
        if (it == allocations->begin()) return false;
        --it;
        return reinterpret_cast<uintptr_t>(ptr) - reinterpret_cast<uintptr_t>(it->first) < it->second;
    }

    // The callback waits for the event and checks the queue before CPU
    // access or reuse. Failed downloads never reach their destination.
    template<class Move>
    void copy(void* dst, void const* src, size_t bytes, Move move) const
    {
        bool const from_device = device(src), to_device = device(dst);
        if (!from_device && !to_device) {
            std::memmove(dst, src, bytes);
            return;
        }
        for (size_t i = 0; i < bytes; i += run_window_bytes) {
            size_t const n = std::min(bytes - i, run_window_bytes);
            void* out = static_cast<uint8_t*>(dst) + i;
            void const* in = static_cast<uint8_t const*>(src) + i;
            if (!from_device) std::memcpy(window, in, n);
            move(to_device ? out : window, from_device ? in : window, n);
            if (!to_device) std::memcpy(out, window, n);
        }
    }

    // Host columns share one registered upload and one completion check.
    // Pack widest first so every possible subset remains aligned. Leave
    // resident columns in place, including those between two host columns.
    template<class Device, class Wait>
    Run stage(Device& gpu, Run src, Wait finish_previous) const
    {
        size_t used = 0;
        auto load = [&]<class T>(T* ptr) {
            if (!ptr || device(ptr)) return ptr;
            auto* target = reinterpret_cast<T*>(reinterpret_cast<uint8_t*>(device_run) + used);
            size_t const bytes = rows_per_run * sizeof(T);
            std::memcpy(reinterpret_cast<uint8_t*>(window) + used, ptr, bytes);
            used += bytes;
            return target;
        };
        Run const result{load(src.meta), load(src.xs), load(src.low)};
        // The preceding kernel reads device_run, never window. Finish
        // preparing this host run before waiting to reuse the GPU buffer.
        finish_previous();
        if (used) gpu.write(device_run, window, used);
        return result;
    }

    template<class Device>
    static void restore(Device& gpu, Restore const& op, uint32_t count)
    {
        // rebalance() bounds an overflow by extra_per_run. Retain its
        // original row order even when only some columns live on the GPU.
        std::array<ExtraRow, extra_per_run> rows;
        std::array<uint64_t, extra_per_run> meta;
        std::array<uint32_t, extra_per_run> xs;
        std::array<uint16_t, extra_per_run> low;
        gpu.copy(rows.data(), op.rows, count * sizeof(ExtraRow));
        Restore const scatter{{meta.data(), xs.data(), low.data()}, rows.data(), 0};
        for (uint32_t i = 0; i < count; ++i) scatter(i);
        auto const dst = op.output.slice(op.start);
        gpu.copy(dst.meta, meta.data(), count * sizeof(*dst.meta));
        if (dst.xs) gpu.copy(dst.xs, xs.data(), count * sizeof(*dst.xs));
        if (dst.low) gpu.copy(dst.low, low.data(), count * sizeof(*dst.low));
    }

    template<class Device>
    static void store(Device& gpu, StoreFirst const& op, uint32_t bin)
    {
        auto const dst = op.data.run(1, op.pass, bin);
        gpu.copy(dst.meta, op.meta + bin * rows_per_run, rows_per_run * sizeof(*op.meta));
        gpu.copy(dst.low, op.low + bin * rows_per_run, rows_per_run * sizeof(*op.low));
    }

    template<class Device>
    static void store(Device& gpu, StoreX const& op, uint32_t bin)
    {
        gpu.copy(op.data.x_run(op.pass, bin), op.xs + bin * rows_per_run, rows_per_run * sizeof(*op.xs));
    }

    template<class Device>
    static void store(Device& gpu, ParkLastX const& op, uint32_t run)
    {
        auto const pass = run / 8, bin = (12 + run % 8) % 16;
        gpu.copy(op.data.last_x(pass, bin), op.data.x_run(pass, bin), rows_per_run * sizeof(uint32_t));
    }
};

} // namespace pos2gpu::resident
