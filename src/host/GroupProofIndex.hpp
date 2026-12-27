// A verified view of the on-disk GSZ index for one open group. Keep the packed
// bytes while sampling so that random challenges need no extra disk seeks.
#pragma once
#include "host/PlotParameters.hpp"

#include "plot/PlotFile.hpp"
#include <algorithm>
#include <cstdint>
#include <functional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace pos2gpu::verification_detail
{
class GroupProofIndex
{
    // Verification samples the same file many times. Shorter intervals than
    // a farm-wide cache cost 256 KiB per open k28 file and bound lookup work.
    static constexpr uint64_t stride = 256;
    struct Anchor { uint64_t bit, offset; };
    std::vector<Anchor> anchors_;
    std::vector<uint64_t> packed_;
    uint64_t chunks_, bits_, expected_, largest_ = 0;
    unsigned rice_;

    // Each size has exactly one encoding. Reject negative zero and overlong
    // codes here so a second full-size re-encoding is unnecessary.
    uint64_t read_size(BitReader& bits, uint64_t& position) const
    {
        auto const low = bits.read_u64(rice_ + 1);
        auto const quotient = bits.read_unary_64();
        if (quotient + rice_ + 2 > 64) throw std::runtime_error("group index code exceeds its bound");
        position += quotient + rice_ + 2;
        auto const magnitude = (quotient << rice_) | (low >> 1);
        if (!(low & 1)) return expected_ + magnitude;
        if (!magnitude || magnitude >= expected_) throw std::runtime_error("invalid group index size delta");
        return expected_ - magnitude;
    }

public:
    GroupProofIndex(PlotGroupFile& file, uint64_t memory_bytes, std::function<void()> const& check_cancelled)
    {
        if (check_cancelled) check_cancelled();
        auto const& info = file.getInfo();
        if (!pos2gpu::supported_plot_k(info.k)) throw std::runtime_error("unsupported verification plot k");
        chunks_ = file.getChunkCount();
        auto const bytes = info.chunk_index_compressed_size;
        if (info.chunk_index_offset < info.chunks_pos || !bytes || bytes > chunks_ * 8)
            throw std::runtime_error("invalid group index bounds");
        bits_ = bytes * 8;
        expected_ = gsz_expected_for_g(info.group_size);
        rice_ = unsigned(gsz_rice_k_for_g(info.group_size));
        auto const words = (bytes + 7) / 8, count = (chunks_ + stride - 1) / stride;
        if (1024 * 1024 + words * sizeof(uint64_t) + count * sizeof(Anchor) > memory_bytes)
            throw std::runtime_error("group index buffers exceed the worker memory cap");
        packed_.resize(size_t(words));
        anchors_.reserve(size_t(count));
        file.readPackedIndex(packed_);
        BitReader bits(packed_, size_t(bits_));
        uint64_t position = 0, offset = info.chunks_pos;
        for (uint64_t chunk = 0; chunk < chunks_; ++chunk)
        {
            if (chunk % stride == 0) anchors_.push_back({position, offset});
            if (chunk % 65536 == 0 && check_cancelled) check_cancelled();
            auto const size = read_size(bits, position);
            if (size > info.chunk_index_offset - offset)
                throw std::runtime_error("group index does not cover payload");
            offset += size;
            largest_ = std::max(largest_, size);
        }
        if (offset != info.chunk_index_offset) throw std::runtime_error("group index does not cover payload");
        auto const padding = bits_ - position;
        if (padding > 7 || (padding && bits.read_u64(unsigned(padding))))
            throw std::runtime_error("group plot has a noncanonical index or unfinished tail");
        if (check_cancelled) check_cancelled();
    }

    uint64_t largest_chunk_bytes() const { return largest_; }
    uint64_t memory_bytes() const
    { return packed_.capacity() * sizeof(uint64_t) + anchors_.capacity() * sizeof(Anchor); }

    std::pair<uint64_t, uint64_t> operator()(uint64_t chunk)
    {
        if (chunk >= chunks_) throw std::runtime_error("group chunk index is out of range");
        auto [position, offset] = anchors_[size_t(chunk / stride)];
        auto const word = size_t(position / 64);
        BitReader bits{std::span(packed_).subspan(word), size_t(bits_ - word * 64)};
        if (position % 64) (void)bits.read_u64(unsigned(position % 64));
        for (uint64_t skip = chunk % stride; skip; --skip) offset += read_size(bits, position);
        return {offset, offset + read_size(bits, position)};
    }
};
} // namespace pos2gpu::verification_detail
