// Bounded, reusable storage for native CPU match tables.
#pragma once

#include "host/CpuPlotTuning.hpp"
#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <new>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace pos2gpu::cpu::detail {

// Only the live parts of the two matching tables and the query window
// compete for slabs. A busy lane or section can borrow any free slab.
// Return them at phase barriers, after Work has drained all readers.
class RowPool {
public:
    using Slab = std::unique_ptr<std::byte[], TableRowDelete<std::byte>>;
    static_assert(sizeof(Slab) <= 16);

    explicit RowPool(Layout const& layout) : RowPool(layout, layout.slab_limit()) {}

    RowPool(Layout const& layout, size_t slabs)
        : limit_(slabs), bytes_(layout.slab_bytes), pages_(layout.pages)
    {
        free_.reserve(limit_);
    }

    Slab take()
    {
        {
            std::lock_guard lock(mutex_);
            if (!free_.empty()) {
                auto slab = std::move(free_.back());
                free_.pop_back();
                return slab;
            }
            if (allocated_ == limit_)
                throw std::length_error("CPU match tables exceed the admitted RAM budget");
            ++allocated_;
        }
        TablePages advice = pages_;
        auto result = table_rows<std::byte>(bytes_, advice);
        if (advice != pages_) fallback_.store(true, std::memory_order_relaxed);
        return result;
    }

    void release(Slab slab) { free_.push_back(std::move(slab)); }
    // At a phase barrier the writer can claim part of this pool's budget.
    // Drop only idle pages. Live table blocks must keep their addresses.
    void set_limit(size_t slabs)
    {
        auto const live = allocated_ - free_.size();
        if (live > slabs) throw std::length_error("CPU match tables exceed the admitted RAM budget");
        if (slabs < allocated_) {
            free_.resize(slabs - live);
            allocated_ = slabs;
        }
        limit_ = slabs;
    }

    uint64_t available() const { return uint64_t(limit_ - allocated_ + free_.size()) * bytes_; }
    bool fallback() const { return fallback_.load(std::memory_order_relaxed); }

private:
    size_t limit_, allocated_ = 0;
    unsigned bytes_;
    TablePages pages_;
    std::atomic<bool> fallback_{false};
    std::vector<Slab> free_;
    std::mutex mutex_;
};

// A lane owns its bucket tails. It needs a fresh slab only after using
// every block of its previous slab in that region. The directory never
// moves while readers or appenders can hold a block address.
template<class T>
class Table {
    // Only the tail is hot while scattering rows. Four tails fit in
    // one 64-byte cache line. Keep the head for traversal separately.
    struct Bin { T* cursor; uint32_t tail, count; };
    struct alignas(64) Run { uint32_t next, end, head; };
    struct Page { RowPool::Slab data; uint32_t previous; };
    static_assert(sizeof(Bin) <= 16 && sizeof(Run) == 64 && sizeof(Page) <= 32);

public:
    Table(Layout const& layout, uint32_t rows, uint32_t bins, unsigned regions = 1)
        : block_(layout.block), limit_(rows), bins_(bins), lanes_(layout.lanes),
          regions_(regions), region_shift_(std::countr_zero(bins / regions)),
          slab_bytes_(layout.slab_bytes), per_slab_(slab_bytes_ / (block_ * sizeof(T))),
          pages_(layout.slabs(rows, bins, sizeof(T), regions)),
          links_(std::make_unique_for_overwrite<uint32_t[]>(pages_.size() * per_slab_)),
          directory_(size_t(lanes_) * bins), first_(directory_.size()),
          runs_(size_t(lanes_) * regions) {}

    template<bool Query = false>
    void append(RowPool& pool, unsigned lane, unsigned bin, T value)
    {
        const auto index = size_t(lane) * bins_ + bin;
        auto& dest = directory_[index];
        const unsigned offset = dest.count & (block_ - 1);
        if (!offset) [[unlikely]] start_block(pool, lane, bin, index, dest);
#if defined(__GNUC__) || defined(__clang__)
        // Query bins are revisited frequently. Prefetch inside this block.
        if constexpr (Query) {
            const int next = int((offset + 64 / sizeof(T)) & (block_ - 1)) - int(offset);
            __builtin_prefetch(dest.cursor + next, 1, 2);
        }
#endif
        *dest.cursor++ = value;
        ++dest.count;
    }

    // Packing produces a whole run for one bin. Copy through the tail
    // of its current block before allocating any more space.
    void append(RowPool& pool, unsigned lane, unsigned bin, std::span<const T> rows)
    {
        const auto index = size_t(lane) * bins_ + bin;
        auto& dest = directory_[index];
        while (!rows.empty()) {
            const unsigned offset = dest.count & (block_ - 1);
            if (!offset) start_block(pool, lane, bin, index, dest);
            const auto count = std::min<size_t>(block_ - offset, rows.size());
            dest.cursor = std::copy_n(rows.begin(), count, dest.cursor);
            dest.count += uint32_t(count);
            rows = rows.subspan(count);
        }
    }

    void release(RowPool& pool, unsigned first, unsigned end)
    {
        retire(first, end, [&](RowPool::Slab slab) { pool.release(std::move(slab)); });
    }

    // The matching pool is gone by the time the writer consumes rows.
    void discard(unsigned first, unsigned end)
    {
        retire(first, end, [](RowPool::Slab) {});
    }

    void reset(RowPool& pool)
    {
        release(pool, 0, regions_);
        next_page_ = 0;
    }

    // Count complete blocks, leaving each lane room for one partial
    // slab and a partial block per bin. A packed row's nominal stride
    // alone misses the padding at the end of each slab.
    uint64_t available_rows(uint64_t bytes) const
    {
        const auto blocks = (bytes / slab_bytes_) * per_slab_;
        const auto tails = uint64_t(lanes_) * (regions_ * per_slab_ + bins_);
        return (blocks - std::min(blocks, tails)) * block_;
    }

    uint32_t size() const
    {
        uint64_t total = 0;
        for (auto const& b : directory_) total += b.count;
        if (total > limit_) throw std::length_error("CPU table exceeds admitted row count");
        return uint32_t(total);
    }

    uint32_t size(unsigned bin) const
    {
        uint32_t total = 0;
        for (unsigned lane = 0; lane < lanes_; ++lane)
            total += directory_[size_t(lane) * bins_ + bin].count;
        return total;
    }

    template<class F>
    void visit(unsigned bin, F&& f) const
    {
        for (unsigned lane = 0; lane < lanes_; ++lane) {
            const auto index = size_t(lane) * bins_ + bin;
            uint32_t id = first_[index], remaining = directory_[index].count;
            while (remaining) {
                const auto count = std::min(remaining, block_);
                const auto next = remaining > count ? links_[id] : id;
#if defined(__GNUC__) || defined(__clang__)
                if (remaining > count) __builtin_prefetch(address(next));
#endif
                f(std::span<const T>(address(id), count));
                remaining -= count;
                id = next;
            }
        }
    }

private:
    template<class F>
    void retire(unsigned first, unsigned end, F&& release)
    {
        for (unsigned lane = 0; lane < lanes_; ++lane) {
            auto* bins = directory_.data() + size_t(lane) * bins_;
            std::fill(bins + (first << region_shift_), bins + (end << region_shift_), Bin{});
            for (unsigned region = first; region < end; ++region) {
                auto& run = runs_[lane * regions_ + region];
                for (auto id = run.head; id; id = pages_[id - 1].previous)
                    release(std::move(pages_[id - 1].data));
                run = {};
            }
        }
    }

    void start_block(RowPool& pool, unsigned lane, unsigned bin, size_t index, Bin& dest)
    {
        auto& run = runs_[lane * regions_ + (bin >> region_shift_)];
        if (run.next == run.end) refill(pool, run);
        const auto id = run.next++;
        if (dest.count) links_[dest.tail] = id;
        else first_[index] = id;
        dest.tail = id;
        dest.cursor = address(id);
    }

    T* address(uint32_t id) const
    {
        auto const& page = pages_[id / per_slab_];
        return reinterpret_cast<T*>(page.data.get()) + (id % per_slab_) * block_;
    }

    void refill(RowPool& pool, Run& run)
    {
        const auto index = next_page_.fetch_add(1, std::memory_order_relaxed);
        if (index >= pages_.size()) throw std::length_error("CPU table exceeds admitted capacity");
        auto& page = pages_[index];
        page.data = pool.take();
        // A recycled slab can have held a different row type.
        static_assert(std::is_trivial_v<T>);
        ::new (page.data.get()) T[per_slab_ * block_];
        page.previous = run.head;
        run.head = index + 1;
        run.next = index * per_slab_;
        run.end = run.next + per_slab_;
    }

    unsigned block_, limit_, bins_, lanes_, regions_, region_shift_, slab_bytes_, per_slab_;
    std::atomic<uint32_t> next_page_{0};
    std::vector<Page> pages_;
    std::unique_ptr<uint32_t[]> links_;
    std::vector<Bin> directory_;
    std::vector<uint32_t> first_;
    std::vector<Run> runs_;
};

} // namespace pos2gpu::cpu::detail
