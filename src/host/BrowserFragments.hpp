// One sorted member, delivered incrementally from a browser to a CPU worker.
// Use the replay table's delta format. No packet needs an entire member or
// even all the rows from one sort window.
#pragma once

#include "host/SortedBin.hpp"
#include <bit>
#include <cstring>
#include <stdexcept>

namespace pos2gpu::browser {

static_assert(std::endian::native == std::endian::little);
inline constexpr size_t frame_rows = 1 << 18;
// Total row count, rows in this frame, one word per row, then wide deltas.
inline constexpr size_t frame_words = 2 + frame_rows * 3;

class Encoder {
    std::shared_ptr<uint32_t[]> buffer_ = std::make_shared_for_overwrite<uint32_t[]>(frame_words);
    std::unique_ptr<uint64_t[]> wide_ = std::make_unique_for_overwrite<uint64_t[]>(frame_rows);
    size_t used_ = 0, escapes_ = 0;
    uint32_t remaining_;
    uint64_t previous_ = 0;
public:
    explicit Encoder(uint32_t count) : remaining_(count) { buffer_[0] = count; }

    template<class Send>
    void append(std::span<uint64_t const> rows, Send&& send)
    {
        if (rows.size() > remaining_) throw std::length_error("too many browser fragments");
        while (!rows.empty()) {
            const auto n = std::min(rows.size(), frame_rows - used_);
            SortedBin bin;
            bin.words = {buffer_, buffer_.get() + 2 + used_};
            escapes_ += bin.encode(previous_, rows.first(n), wide_.get() + escapes_);
            previous_ = bin.maximum;
            used_ += n;
            remaining_ -= uint32_t(n);
            rows = rows.subspan(n);
            if (used_ == frame_rows || !remaining_) {
                buffer_[1] = uint32_t(used_);
                std::memcpy(buffer_.get() + 2 + used_, wide_.get(), escapes_ * sizeof(uint64_t));
                send(std::span<uint32_t const>(buffer_.get(), 2 + used_ + 2 * escapes_));
                used_ = escapes_ = 0;
            }
        }
    }
};

class Decoder {
    std::unique_ptr<uint64_t[]> rows_ = std::make_unique_for_overwrite<uint64_t[]>(frame_rows);
    uint64_t previous_ = 0;
    uint32_t received_ = 0, total_ = 0;
public:
    bool complete() const { return total_ && received_ == total_; }
    uint32_t total() const { return total_; }

    // The native worker supplies both limits. Never allocate from wire counts.
    std::span<uint64_t const> read(std::span<uint32_t const> input, uint64_t bound, uint64_t limit)
    {
        if (input.size() < 3 || input.size() > frame_words || !input[0] || input[0] > bound ||
            (total_ && total_ != input[0]) || complete())
            throw std::invalid_argument("invalid browser member size");
        const auto n = input[1];
        if (n != std::min<size_t>(input[0] - received_, frame_rows) || input.size() < 2 + n)
            throw std::invalid_argument("invalid browser fragment count");
        size_t next = 2 + n;
        uint64_t value = previous_;
        for (size_t i = 0; i < n; ++i) {
            uint64_t delta = input[2 + i];
            if (delta == UINT32_MAX) {
                if (input.size() - next < 2) throw std::invalid_argument("truncated browser delta");
                std::memcpy(&delta, input.data() + next, sizeof(delta));
                next += 2;
                if (delta < UINT32_MAX) throw std::invalid_argument("invalid wide browser delta");
            }
            if (value >= limit || delta >= limit - value)
                throw std::invalid_argument("browser fragment out of range");
            rows_[i] = value += delta;
        }
        if (next != input.size()) throw std::invalid_argument("trailing browser data");
        previous_ = value;
        total_ = input[0];
        received_ += n;
        return {rows_.get(), n};
    }
};

} // namespace pos2gpu::browser
