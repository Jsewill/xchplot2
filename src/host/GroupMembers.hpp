// Retained member storage for the experimental ordinary-group grow path.
#pragma once
#include "host/PlotParameters.hpp"
#include "host/GroupFormat.hpp"
#include "host/GroupPacked.hpp"
#include "host/HostPages.hpp"
#include "pos2_keygen.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstring>
#include <exception>
#include <functional>
#include <iterator>
#include <optional>
#include <utility>
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__CUDACC__)
#include <immintrin.h>
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#ifdef interface
#undef interface
#endif
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace group_grow
{
// Fragment counts usually fit in a narrow index. Generic raw inputs can be
// larger, so select the representation from the actual count before filling it.
class FragmentBoundaries
{
public:
    FragmentBoundaries() = default;
    FragmentBoundaries(FragmentBoundaries&& other) noexcept { *this = std::move(other); }
    FragmentBoundaries& operator=(FragmentBoundaries&& other) noexcept
    {
        if (this == &other) return *this;
        narrow_values_ = std::move(other.narrow_values_);
        wide_ = std::move(other.wide_);
        narrow_ = other.narrow_;
        capacity_ = std::exchange(other.capacity_, 0);
        return *this;
    }
    FragmentBoundaries(FragmentBoundaries const&) = delete;
    FragmentBoundaries& operator=(FragmentBoundaries const&) = delete;
    static uint64_t allocation_bytes(size_t chunks, size_t count)
    {
        size_t const width = count <= UINT32_MAX ? sizeof(uint32_t) : sizeof(size_t);
        group_tools::require(chunks < SIZE_MAX && chunks + 1 <= SIZE_MAX / width,
                             "member boundary length overflow");
        return uint64_t(chunks + 1) * width;
    }
    void reset(size_t chunks, size_t count)
    {
        (void)allocation_bytes(chunks, count);
        bool const narrow = count <= UINT32_MAX;
        if (narrow == narrow_ && capacity_ == chunks + 1) return;
        narrow_values_.reset();
        wide_.reset();
        capacity_ = 0;
        narrow_ = narrow;
        if (narrow_) narrow_values_.reset(new uint32_t[chunks + 1]);
        else wide_.reset(new size_t[chunks + 1]);
        capacity_ = chunks + 1;
    }
    size_t operator[](size_t index) const
    { return narrow_ ? size_t(narrow_values_[index]) : wide_[index]; }
    void set(size_t index, size_t value)
    {
        group_tools::require(!narrow_ || value <= UINT32_MAX, "member boundary index overflow");
        if (narrow_) narrow_values_[index] = uint32_t(value);
        else wide_[index] = value;
    }
    uint64_t storage_bytes() const
    { return uint64_t(capacity_) * (narrow_ ? sizeof(uint32_t) : sizeof(size_t)); }
    bool narrow() const { return narrow_; }
    std::span<uint32_t const> narrow_values() const
    {
        group_tools::require(narrow_, "wide member boundaries cannot be transferred");
        return {narrow_values_.get(), capacity_};
    }
    void clear() { *this = FragmentBoundaries{}; }
private:
    bool narrow_ = true;
    std::unique_ptr<uint32_t[]> narrow_values_;
    std::unique_ptr<size_t[]> wide_;
    size_t capacity_ = 0;
};

// A codec region always knows its chunk base. Packed fragments can therefore
// be read directly using the same little-endian word extraction as BitReader.
// No temporary unpacked member or window is needed.
class FragmentRegion
{
public:
    static_assert(pos2gpu::plot_format::smallest_k + PlotGroupFile::PROOFS_PER_CHUNK_BITS >= 13 &&
                  pos2gpu::plot_format::largest_k + PlotGroupFile::PROOFS_PER_CHUNK_BITS < 64);
    FragmentRegion() = default;
    FragmentRegion(std::span<uint64_t const> values) : data_(values.data()), count_(values.size()) {}
    size_t size() const { return count_; }
    bool empty() const { return count_ == 0; }
    uint64_t operator[](size_t index) const
    {
        unsigned const width = unsigned(packed_base_ & 63);
        if (!width) return data_[index];
        size_t const bit = size_t((packed_base_ >> 6) & 63) + index * width;
        size_t const word = bit >> 6;
        unsigned const shift = unsigned(bit & 63);
        uint64_t value = data_[word] >> shift;
        if (width > 64 - shift) value |= data_[word + 1] << (64 - shift);
        return (packed_base_ & ~uint64_t(8191)) + (value & ((1ull << width) - 1));
    }
    template<unsigned FixedWidth = 0, class Emit> void visit(size_t first, size_t count, Emit&& emit) const
    {
        group_tools::require(first <= count_ && count <= count_ - first, "fragment read outside region");
        unsigned const width = FixedWidth ? FixedWidth : unsigned(packed_base_ & 63);
        if constexpr (FixedWidth)
            group_tools::require(width == (packed_base_ & 63), "wrong packed fragment width");
        if (!width)
        {
            for (size_t i = 0; i < count; ++i) emit(data_[first + i]);
            return;
        }
        // A word loaded at the first byte covers any 24..34-bit field.
        // Two 34-bit fields (or three fields of any supported width)
        // guarantee eight readable bytes, even for a partial chunk.
        // Use the scalar reader for the tail of the supplied tile.
        uint64_t const prefix = packed_base_ & ~uint64_t(8191);
        uint64_t const mask = (1ull << width) - 1;
        size_t bit = size_t((packed_base_ >> 6) & 63) + first * width;
        constexpr size_t tail = FixedWidth == 34 ? 1 : 2;
        size_t i = 0;
        for (; i + tail < count; ++i, bit += width)
        {
            uint64_t word;
            std::memcpy(&word, reinterpret_cast<uint8_t const*>(data_) + (bit >> 3), sizeof(word));
            emit(prefix | ((word >> (bit & 7)) & mask));
        }
        for (; i < count; ++i) emit((*this)[first + i]);
    }
    void copy_to(size_t first, std::span<uint64_t> output) const
    {
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__CUDACC__)
        if ((packed_base_ & 63) == 34 && output.size() >= Reader28::minimum && __builtin_cpu_supports("avx2"))
        {
            group_tools::require(first <= count_ && output.size() <= count_ - first, "fragment read outside region");
            return copy_compact_28(first, output);
        }
#endif
        auto* next = output.data();
        visit(first, output.size(), [&](uint64_t value) { *next++ = value; });
    }
    // A bounded scratch reader owns these little-endian low-field words until
    // every codec task borrowing the region has joined.
    static FragmentRegion packed(std::span<uint64_t const> words, uint8_t k, uint64_t chunk,
                                 unsigned shift, size_t count, bool validated);
    uint64_t front() const { return (*this)[0]; }
    uint64_t back() const { return (*this)[count_ - 1]; }
    bool validated_deltas(uint8_t k) const
    {
        return (packed_base_ & 63) == k + PlotGroupFile::PROOFS_PER_CHUNK_BITS &&
               (packed_base_ & (1ull << 12));
    }
    class Iterator
    {
    public:
        using value_type = uint64_t;
        using difference_type = std::ptrdiff_t;
        using reference = uint64_t;
        using pointer = void;
        using iterator_category = std::random_access_iterator_tag;
        Iterator() = default;
        Iterator(FragmentRegion const* region, size_t index) : region_(region), index_(index) {}
        uint64_t operator*() const { return (*region_)[index_]; }
        uint64_t operator[](difference_type offset) const { return *(*this + offset); }
        Iterator& operator++() { ++index_; return *this; }
        Iterator operator++(int) { auto prior = *this; ++*this; return prior; }
        Iterator& operator--() { --index_; return *this; }
        Iterator operator--(int) { auto prior = *this; --*this; return prior; }
        Iterator& operator+=(difference_type offset) { index_ += offset; return *this; }
        Iterator& operator-=(difference_type offset) { index_ -= offset; return *this; }
        friend Iterator operator+(Iterator it, difference_type offset) { it += offset; return it; }
        friend Iterator operator+(difference_type offset, Iterator it) { return it + offset; }
        friend Iterator operator-(Iterator it, difference_type offset) { it -= offset; return it; }
        friend difference_type operator-(Iterator a, Iterator b)
        { return difference_type(a.index_) - difference_type(b.index_); }
        friend bool operator==(Iterator a, Iterator b) { return a.index_ == b.index_; }
        friend auto operator<=>(Iterator a, Iterator b) { return a.index_ <=> b.index_; }
    private:
        FragmentRegion const* region_ = nullptr;
        size_t index_ = 0;
    };
    Iterator begin() const { return {this, 0}; }
    Iterator end() const { return {this, count_}; }
private:
    friend class MemberView;
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__CUDACC__)
    friend class ChunkCodec;
    // Four 34-bit fields span exactly 17 bytes, preserving the bit offset
    // within the first byte. The shuffle reads only the first five dwords.
    struct Reader28
    {
        static constexpr size_t minimum = 6;
        uint8_t const* bytes;
        __m256i prefix, shifts;

        __attribute__((target("avx2")))
        Reader28(FragmentRegion const& region, size_t first, uint64_t offset = 0)
        {
            size_t const bit = size_t((region.packed_base_ >> 6) & 63) + first * 34;
            bytes = reinterpret_cast<uint8_t const*>(region.data_) + (bit >> 3);
            prefix = _mm256_set1_epi64x((region.packed_base_ & ~uint64_t(8191)) + offset);
            shifts = _mm256_add_epi64(_mm256_set1_epi64x(bit & 7), _mm256_setr_epi64x(0, 2, 4, 6));
        }
        __attribute__((target("avx2")))
        __m256i next(size_t remaining)
        {
            // Six fields cover 24 bytes. Mask the final word until all
            // 32 bytes of an unaligned load are inside the input slice.
            auto const block = remaining < 8
                ? _mm256_maskload_epi64(reinterpret_cast<long long const*>(bytes), _mm256_setr_epi64x(-1, -1, -1, 0))
                : _mm256_loadu_si256(reinterpret_cast<__m256i const*>(bytes));
            bytes += 17;
            auto const words = _mm256_permutevar8x32_epi32(block, _mm256_setr_epi32(0, 1, 1, 2, 2, 3, 3, 4));
            auto const mask = _mm256_set1_epi64x((1ull << 34) - 1);
            return _mm256_or_si256(prefix, _mm256_and_si256(mask, _mm256_srlv_epi64(words, shifts)));
        }
    };

    __attribute__((target("avx2")))
    void copy_compact_28(size_t first, std::span<uint64_t> output) const
    {
        Reader28 reader(*this, first);
        size_t i = 0;
        for (; i + Reader28::minimum <= output.size(); i += 4)
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(output.data() + i), reader.next(output.size() - i));
        auto* next = output.data() + i;
        visit<34>(first + i, output.size() - i, [&](uint64_t value) { *next++ = value; });
    }
#endif
    uint64_t const* data_ = nullptr;
    size_t count_ = 0;
    // Chunk bases have k + PROOFS_PER_CHUNK_BITS trailing zeroes. Reuse only
    // their low bits for field width and initial word shift, keeping bounded
    // window descriptors small without narrowing any file/fragment value.
    uint64_t packed_base_ = 0;
};

inline FragmentRegion FragmentRegion::packed(std::span<uint64_t const> words, uint8_t k, uint64_t chunk,
                                             unsigned shift, size_t count, bool validated)
{
    unsigned const width = k + PlotGroupFile::PROOFS_PER_CHUNK_BITS;
    group_tools::require(pos2gpu::supported_plot_k(k) && shift < 64 &&
        chunk < PlotGroupFile::getChunkCountForK(k) && count <= (SIZE_MAX - shift) / width &&
        (shift + count * width) / 64 + ((shift + count * width) % 64 != 0) <= words.size(),
        "invalid packed scratch region");
    FragmentRegion result;
    result.data_ = words.data(); result.count_ = count;
    result.packed_base_ = (chunk << width) | (uint64_t(shift) << 6) | width |
        (validated ? 1ull << 12 : 0);
    return result;
}

class MemberRegions
{
public:
    MemberRegions() = default;
    MemberRegions(std::span<uint64_t const> const* raw, size_t count)
        : data_(raw), count_(count), raw_(true) {}
    MemberRegions(FragmentRegion const* regions, size_t count) : data_(regions), count_(count) {}
    MemberRegions(std::span<std::span<uint64_t const> const> raw)
        : MemberRegions(raw.data(), raw.size()) {}
    MemberRegions(std::span<std::span<uint64_t const>> raw)
        : MemberRegions(raw.data(), raw.size()) {}
    MemberRegions(std::vector<std::span<uint64_t const>> const& raw)
        : MemberRegions(raw.data(), raw.size()) {}
    template <size_t N> MemberRegions(std::array<std::span<uint64_t const>, N> const& raw)
        : MemberRegions(raw.data(), raw.size()) {}
    MemberRegions(std::span<FragmentRegion const> regions)
        : MemberRegions(regions.data(), regions.size()) {}
    MemberRegions(std::span<FragmentRegion> regions)
        : MemberRegions(regions.data(), regions.size()) {}
    MemberRegions(std::vector<FragmentRegion> const& regions)
        : MemberRegions(regions.data(), regions.size()) {}
    template <size_t N> MemberRegions(std::array<FragmentRegion, N> const& regions)
        : MemberRegions(regions.data(), regions.size()) {}
    size_t size() const { return count_; }
    bool empty() const { return count_ == 0; }
    FragmentRegion operator[](size_t index) const
    {
        return raw_ ? FragmentRegion(static_cast<std::span<uint64_t const> const*>(data_)[index])
                    : static_cast<FragmentRegion const*>(data_)[index];
    }
private:
    void const* data_ = nullptr;
    size_t count_ = 0;
    bool raw_ = false;
};

// Construction can return consumed whole pages without moving the remaining
// input. The owner prepares views and releases pages; codec workers only read
// those retained views. Concurrent admission reads the remaining allocation
// after the native release has succeeded.
class PackedMemberBuffer
{
public:
    PackedMemberBuffer() = default;
    ~PackedMemberBuffer() { reset(); }
    PackedMemberBuffer(PackedMemberBuffer const&) = delete;
    PackedMemberBuffer& operator=(PackedMemberBuffer const&) = delete;
    PackedMemberBuffer(PackedMemberBuffer&& other) noexcept { *this = std::move(other); }
    PackedMemberBuffer& operator=(PackedMemberBuffer&& other) noexcept
    {
        if (this != &other)
        {
            reset();
            data_ = std::exchange(other.data_, nullptr);
            begin_ = std::exchange(other.begin_, 0);
            bytes_.store(other.bytes_.exchange(0));
        }
        return *this;
    }
    static size_t allocation_bytes(size_t words)
    {
        group_tools::require(words <= SIZE_MAX / sizeof(uint64_t), "packed member allocation overflow");
        return aligned_bytes(words * sizeof(uint64_t));
    }
    void allocate(size_t words)
    {
        group_tools::require(!data_, "packed member buffer is already allocated");
        size_t const bytes = allocation_bytes(words);
        if (!bytes) return;
#ifdef _WIN32
        void* data = ::VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (!data) throw std::bad_alloc();
#else
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        // Avoid asking for compaction on a fragmented host. The mapping
        // and its independently releasable prefix keep base-page alignment.
        bool const large = bytes >= (2u << 20) && pos2gpu::large_pages_available(page_bytes(), bytes);
#endif
        void* data = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (data == MAP_FAILED) throw std::bad_alloc();
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        if (large) (void)::madvise(data, bytes, MADV_HUGEPAGE);
#endif
#endif
        data_ = static_cast<uint64_t*>(data);
        bytes_.store(bytes);
    }
    void retain_prefix(size_t bytes)
    {
        size_t const keep = aligned_bytes(bytes), current = bytes_.load();
        group_tools::require(keep >= begin_ && keep - begin_ <= current, "cannot restore consumed member pages");
        size_t const retained = keep - begin_;
        if (retained == current) return;
        auto* tail = reinterpret_cast<uint8_t*>(data_) + keep;
#ifdef _WIN32
        bool const released = ::VirtualFree(tail, current - retained, MEM_DECOMMIT) != 0;
#else
        bool const released = ::munmap(tail, current - retained) == 0;
#endif
        group_tools::require(released, "cannot release consumed member pages");
        bytes_.store(retained);
    }
    void retain_suffix(size_t bytes)
    {
        size_t const first = bytes / page_bytes() * page_bytes(), current = bytes_.load();
        group_tools::require(first >= begin_ && first - begin_ <= current, "cannot restore consumed member pages");
        size_t const released_bytes = first - begin_;
        if (!released_bytes) return;
        auto* head = reinterpret_cast<uint8_t*>(data_) + begin_;
#ifdef _WIN32
        bool const released = ::VirtualFree(head, released_bytes, MEM_DECOMMIT) != 0;
#else
        bool const released = ::munmap(head, released_bytes) == 0;
#endif
        group_tools::require(released, "cannot release consumed member pages");
        begin_ = first;
        bytes_.store(current - released_bytes);
    }
    uint64_t* get() const { return data_; }
    size_t bytes() const { return bytes_.load(); }
    bool contains(size_t first, size_t end) const
    { return first >= begin_ && end >= first && end - begin_ <= bytes_.load(); }
private:
    static size_t page_bytes()
    {
        static size_t const page = []
        {
#ifdef _WIN32
            SYSTEM_INFO info{}; ::GetSystemInfo(&info);
            auto const value = info.dwPageSize;
#else
            auto const value = ::sysconf(_SC_PAGESIZE);
#endif
            group_tools::require(value > 0, "cannot determine member allocation page size");
            return size_t(value);
        }();
        return page;
    }
    static size_t aligned_bytes(size_t bytes)
    {
        size_t const page = page_bytes();
        group_tools::require(bytes <= SIZE_MAX - (page - 1), "packed member allocation overflow");
        return (bytes + page - 1) / page * page;
    }
    void reset() noexcept
    {
#ifdef _WIN32
        if (data_) ::VirtualFree(data_, 0, MEM_RELEASE);
#else
        if (bytes_.load()) ::munmap(reinterpret_cast<uint8_t*>(data_) + begin_, bytes_.load());
#endif
        data_ = nullptr;
        begin_ = 0;
        bytes_.store(0);
    }
    uint64_t* data_ = nullptr;
    size_t begin_ = 0;
    std::atomic<size_t> bytes_{0};
};

class Member;
class MemberView
{
public:
    MemberView() = default;
    MemberView(std::span<uint64_t const> raw) : raw_(raw), count_(raw.size()) {}
    size_t size() const { return count_; }
    bool empty() const { return count_ == 0; }
    bool compact() const { return boundaries_ != nullptr; }
    uint8_t k() const { return k_; }
    uint64_t immutable_id() const { return id_; }
    std::span<uint64_t const> raw() const { return raw_; }
    size_t boundary(size_t chunk) const { return (*boundaries_)[chunk]; }
    FragmentRegion region(uint64_t chunk, size_t first, size_t count) const
    {
        group_tools::require(first <= count_ && count <= count_ - first, "member region exceeds bounds");
        if (!compact()) return raw_.subspan(first, count);
        group_tools::require(chunk < PlotGroupFile::getChunkCountForK(k_) &&
            first == boundary(size_t(chunk)) && count == boundary(size_t(chunk + 1)) - first,
            "packed member chunk mismatch");
        FragmentRegion result;
        unsigned const width = k_ + PlotGroupFile::PROOFS_PER_CHUNK_BITS;
        size_t const bit = first * width;
        size_t const end = (first + count) * width;
        group_tools::require(retained_->contains((bit >> 6) * sizeof(uint64_t), end / 8 + (end % 8 != 0)),
                             "member region crosses the consumed frontier");
        result.data_ = packed_ ? packed_ + (bit >> 6) : nullptr;
        result.count_ = count;
        result.packed_base_ = (chunk << width) | ((bit & 63) << 6) | width |
            (validated_deltas_ ? 1ull << 12 : 0);
        return result;
    }
    FragmentRegion region(uint64_t chunk) const
    {
        group_tools::require(compact() && chunk < PlotGroupFile::getChunkCountForK(k_),
                             "invalid packed member chunk");
        size_t const first = boundary(size_t(chunk));
        return region(chunk, first, boundary(size_t(chunk + 1)) - first);
    }
private:
    friend class Member;
    std::span<uint64_t const> raw_;
    uint64_t const* packed_ = nullptr;
    FragmentBoundaries const* boundaries_ = nullptr;
    PackedMemberBuffer const* retained_ = nullptr;
    size_t count_ = 0;
    uint64_t id_ = 0;
    uint8_t k_ = 0;
    bool validated_deltas_ = false;
};

class Members;
class CompactMemberBuilder;
class CompactMemberReceiver;

// Preserve the exact batch framing while packing incoming tiles. Every prefix
// owns an independent SHA snapshot, so a rejected suffix can be removed before
// extending that prefix. A builder commits only after its member is complete.
// Serialize mutation with all cache readers; concurrent producer/consumer
// batches use separate caches.
class MemberBatchHash
{
    struct FreeState
    {
        void operator()(pos2_sha256_state* state) const noexcept { pos2_sha256_state_free(state); }
    };
    using State = std::unique_ptr<pos2_sha256_state, FreeState>;
    struct Prefix
    {
        uint64_t id = 0;
        std::array<uint8_t, 32> digest{};
        State state;
    };
public:
    explicit MemberBatchHash(size_t capacity) : capacity_(capacity)
    {
        (void)memory_bytes(capacity);
        if (capacity) prefixes_ = std::make_unique<Prefix[]>(capacity);
        base_.reset(pos2_sha256_state_new());
        group_tools::require(bool(base_), "cannot allocate group hash state");
    }
    // Builders borrow this fixed address. Own the cache through a unique_ptr
    // when transferring incoming/prefetched batch ownership between controller
    // slots; destroying it while a builder is active is a caller lifetime error.
    MemberBatchHash(MemberBatchHash const&) = delete;
    MemberBatchHash& operator=(MemberBatchHash const&) = delete;
    MemberBatchHash(MemberBatchHash&&) = delete;
    MemberBatchHash& operator=(MemberBatchHash&&) = delete;
    static uint64_t memory_bytes(size_t capacity)
    {
        group_tools::require(capacity <= UINT16_MAX, "group hash capacity exceeds membership limit");
        // Include the empty base, an active builder clone, the temporary digest
        // clone, allocator allowances, and all committed prefix snapshots.
        return sizeof(MemberBatchHash) + uint64_t(capacity) * sizeof(Prefix) + 64 +
            uint64_t(capacity + 3) * pos2_sha256_state_bytes();
    }
    size_t size() const { return size_; }
    void reserve(size_t capacity)
    {
        group_tools::require(!active_, "cannot resize an active group hash cache");
        (void)memory_bytes(capacity);
        if (capacity <= capacity_) return;
        auto prefixes = std::make_unique<Prefix[]>(capacity);
        for (size_t i = 0; i < size_; ++i) prefixes[i] = std::move(prefixes_[i]);
        prefixes_ = std::move(prefixes); capacity_ = capacity;
    }
    void reset() { truncate(0); }
    void truncate(size_t count)
    {
        group_tools::require(!active_ && count <= size_, "invalid group hash truncation");
        for (size_t i = count; i < size_; ++i) prefixes_[i] = Prefix{};
        size_ = count;
    }
    std::optional<std::array<uint8_t, 32>> digest_for(Members members) const;
    // Pooled producers can finish out of order. Extend the same canonical SHA
    // prefix once the next immutable member is available to its owner.
    void append(MemberView member, std::function<void()> const& check_running)
    {
        group_tools::require(member.compact() && member.immutable_id(), "cannot cache an unsealed member");
        auto state = start(member.size());
        try
        {
            size_t offset = 0, chunk = 0;
            update(state.get(), member, offset, chunk, member.size(), check_running);
            commit(member.immutable_id(), std::move(state));
        }
        catch (...) { active_ = false; throw; }
    }
private:
    friend class CompactMemberBuilder;
    friend class CompactMemberReceiver;
    friend std::array<uint8_t, 32> members_digest(uint8_t, Members, MemberBatchHash const*, std::function<void()> const&);
    static void update(pos2_sha256_state* state, MemberView view, size_t& offset, size_t& chunk,
                       size_t available, std::function<void()> const& check_running = {})
    {
        std::array<uint64_t, 512> values;
        while (offset < available)
        {
            if (check_running) check_running();
            size_t count = 0;
            while (count < values.size() && offset < available)
            {
                while (view.boundary(chunk + 1) <= offset) ++chunk;
                auto const region = view.region(chunk);
                size_t const end = std::min({available, view.boundary(chunk + 1),
                                            offset + values.size() - count});
                size_t const index = offset - view.boundary(chunk);
                region.copy_to(index, std::span(values).subspan(count, end - offset));
                count += end - offset;
                offset = end;
            }
            group_tools::require(pos2_sha256_state_update(state,
                reinterpret_cast<uint8_t const*>(values.data()), count * sizeof(uint64_t)) == POS2_OK,
                "cannot hash incoming member fragments");
        }
    }
    State start(uint64_t count)
    {
        group_tools::require(!active_ && size_ < capacity_, "group hash builder capacity exceeded");
        State state(pos2_sha256_state_clone(size_ ? prefixes_[size_ - 1].state.get() : base_.get()));
        group_tools::require(bool(state), "cannot clone group hash state");
        group_tools::require(pos2_sha256_state_update(state.get(),
            reinterpret_cast<uint8_t const*>(&count), sizeof(count)) == POS2_OK,
            "cannot hash incoming member size");
        active_ = true;
        return state;
    }
    void commit(uint64_t id, State state)
    {
        group_tools::require(active_ && size_ < capacity_ && id, "invalid group hash commit");
        std::array<uint8_t, 32> digest{};
        group_tools::require(pos2_sha256_state_digest(state.get(), digest.data()) == POS2_OK,
                             "cannot finish incoming member hash");
        prefixes_[size_].id = id;
        prefixes_[size_].digest = digest;
        prefixes_[size_].state = std::move(state);
        ++size_;
        active_ = false;
    }
    std::unique_ptr<Prefix[]> prefixes_;
    State base_;
    size_t capacity_ = 0, size_ = 0;
    bool active_ = false;
};

class Member
{
public:
    Member() = default;
    explicit Member(std::vector<uint64_t>&& raw) : raw_(std::move(raw)) {}
    Member(Member&& other) noexcept { *this = std::move(other); }
    Member& operator=(Member&& other) noexcept
    {
        if (this == &other) return *this;
        raw_ = std::move(other.raw_);
        packed_ = std::move(other.packed_);
        packed_words_ = std::exchange(other.packed_words_, 0);
        boundaries_ = std::move(other.boundaries_);
        borrowed_ = std::exchange(other.borrowed_, {});
        count_ = std::exchange(other.count_, 0);
        id_ = std::exchange(other.id_, 0);
        k_ = std::exchange(other.k_, 0);
        validated_deltas_ = std::exchange(other.validated_deltas_, false);
        return *this;
    }
    Member(Member const&) = delete;
    Member& operator=(Member const&) = delete;
    // The caller keeps the producer's lease alive through every engine call.
    static Member borrowed(std::span<uint64_t const> raw)
    { Member result; result.borrowed_ = raw; return result; }
    size_t size() const { return k_ ? count_ : (borrowed_.empty() ? raw_.size() : borrowed_.size()); }
    bool empty() const { return size() == 0; }
    bool compact() const { return k_ != 0; }
    MemberView view() const
    {
        if (!compact()) return borrowed_.empty() ? std::span<uint64_t const>(raw_) : borrowed_;
        MemberView result;
        result.packed_ = packed_.get();
        result.retained_ = &packed_;
        result.boundaries_ = &boundaries_;
        result.count_ = count_;
        result.id_ = id_;
        result.k_ = k_;
        result.validated_deltas_ = validated_deltas_;
        return result;
    }
    uint64_t storage_bytes() const
    {
        return uint64_t(raw_.capacity()) * sizeof(uint64_t) + packed_.bytes()
            + boundaries_.storage_bytes();
    }
    static uint64_t compact_bytes(uint8_t k, size_t count)
    {
        auto const words = packed_words(k, count);
        uint64_t const payload = PackedMemberBuffer::allocation_bytes(words);
        uint64_t const boundaries = FragmentBoundaries::allocation_bytes(
            size_t(PlotGroupFile::getChunkCountForK(k)), count);
        group_tools::require(boundaries <= UINT64_MAX - payload, "packed member length overflow");
        return payload + boundaries;
    }
    // Conversion is opt-in. Admit compact_bytes() in addition to all resident
    // raw/producer allocations first; both representations coexist until done.
    // An already compact member keeps its identity; hash is used only when a
    // new compact representation is constructed.
    void compact(uint8_t k, MemberBatchHash* hash = nullptr);
    // The wire prelude needs all boundaries before the first payload word.
    // Take ownership even if the receiver disconnects partway through.
    template<class Sink>
    void drain_packed(size_t words_per_tile, Sink&& sink) &&
    {
        group_tools::require(compact() && words_per_tile &&
            packed_.bytes() == PackedMemberBuffer::allocation_bytes(packed_words_),
            "cannot transfer an incomplete compact member");
        Member source(std::move(*this));
        PackedMemberValidation validation{source.count_, source.validated_deltas_ ? 0u : PackedMemberValidation::wide_delta};
        sink(PackedFragmentTile{source.boundaries_.narrow_values(), {}, validation}, source.count_);
        // Small network frames should not force a system call per page.
        constexpr size_t release_words = (1u << 20) / sizeof(uint64_t);
        for (size_t first = 0; first < source.packed_words_;)
        {
            auto const count = std::min(words_per_tile, source.packed_words_ - first);
            sink(PackedFragmentTile{{}, {source.packed_.get() + first, count}, {}}, source.count_);
            if (first / release_words != (first + count) / release_words && first + count < source.packed_words_)
                source.packed_.retain_suffix((first + count) * sizeof(uint64_t));
            first += count;
        }
    }
    // The consumer has durably finished every chunk at or above this index.
    // Keep a boundary's shared page until all of its lower chunks are consumed.
    void release_after(uint64_t first_consumed)
    {
        group_tools::require(compact() && first_consumed <= PlotGroupFile::getChunkCountForK(k_),
                             "invalid member consumption frontier");
        size_t const bits = boundaries_[size_t(first_consumed)] * (k_ + PlotGroupFile::PROOFS_PER_CHUNK_BITS);
        packed_.retain_prefix(bits / 8 + (bits % 8 != 0));
    }
    // Forward contribution encoding no longer needs the chunks below this
    // frontier. Keep the page shared with the first unconsumed packed word.
    void release_before(uint64_t first_remaining)
    {
        group_tools::require(compact() && first_remaining <= PlotGroupFile::getChunkCountForK(k_),
                             "invalid member consumption frontier");
        if (first_remaining == PlotGroupFile::getChunkCountForK(k_))
            packed_.retain_suffix(PackedMemberBuffer::allocation_bytes(packed_words_));
        else
        {
            size_t const bits = boundaries_[size_t(first_remaining)] * (k_ + PlotGroupFile::PROOFS_PER_CHUNK_BITS);
            packed_.retain_suffix((bits >> 6) * sizeof(uint64_t));
        }
    }
private:
    friend class CompactMemberBuilder;
    friend class CompactMemberReceiver;
    void identify()
    {
        // IDs are never recycled, including when allocator addresses repeat.
        // Exhaustion permanently prevents issuing a wrapped identity.
        static std::atomic<uint64_t> next_id{1};
        uint64_t id = next_id.load(std::memory_order_relaxed);
        for (;;)
        {
            group_tools::require(id != UINT64_MAX, "compact member identity exhausted");
            if (next_id.compare_exchange_weak(id, id + 1, std::memory_order_relaxed)) break;
        }
        id_ = id;
    }
    static size_t packed_words(uint8_t k, size_t count)
    {
        group_tools::require(pos2gpu::supported_plot_k(k), "invalid packed member k");
        size_t const width = k + PlotGroupFile::PROOFS_PER_CHUNK_BITS;
        group_tools::require(count <= SIZE_MAX / width, "packed member bit length overflow");
        size_t const bits = count * width;
        size_t const words = bits / 64 + (bits % 64 != 0);
        group_tools::require(words <= SIZE_MAX / sizeof(uint64_t), "packed member length overflow");
        return words;
    }
    std::vector<uint64_t> raw_;
    PackedMemberBuffer packed_;
    size_t packed_words_ = 0;
    std::span<uint64_t const> borrowed_;
    FragmentBoundaries boundaries_;
    size_t count_ = 0;
    uint64_t id_ = 0;
    uint8_t k_ = 0;
    bool validated_deltas_ = true;
};

// Supports ordered GPU drain tiles as well as a single owned raw member.
// Exact allocations avoid an unmodelled vector-growth replacement peak.
class CompactMemberBuilder
{
public:
    CompactMemberBuilder(uint8_t k, size_t count, MemberBatchHash* hash = nullptr) : expected_(count)
    {
        (void)Member::compact_bytes(k, count);
        member_.k_ = k;
        member_.count_ = count;
        member_.packed_words_ = Member::packed_words(k, count);
        // The accumulator writes complete words once and keeps the unwritten
        // tail zero-padded, so the payload needs no initial clearing pass.
        if (member_.packed_words_) member_.packed_.allocate(member_.packed_words_);
        cursor_.next_word = member_.packed_.get();
        member_.boundaries_.reset(size_t(PlotGroupFile::getChunkCountForK(k)), count);
        member_.boundaries_.set(0, 0);
        if (hash)
        {
            hash_state_ = hash->start(count);
            hash_ = hash;
        }
    }
    ~CompactMemberBuilder() { if (hash_) hash_->active_ = false; }
    CompactMemberBuilder(CompactMemberBuilder const&) = delete;
    CompactMemberBuilder& operator=(CompactMemberBuilder const&) = delete;
    CompactMemberBuilder(CompactMemberBuilder&&) = delete;
    CompactMemberBuilder& operator=(CompactMemberBuilder&&) = delete;
    void append(std::span<uint64_t const> values)
    {
        check_tile(values);
        try
        {
            cursor_ = pack(cursor_, values, 1ull << (2 * member_.k_));
            if (hash_) update_hash(values);
        }
        catch (...) { failed_ = true; throw; }
    }

    // One lane can extend the canonical SHA prefix while the others
    // pack independent whole words in the existing member allocation.
    template<class Run>
    void append_parallel(std::span<uint64_t const> values, size_t lanes, Run run)
    {
        if (lanes < 2 || values.empty()) return append(values);
        check_tile(values);
        try
        {
            size_t const workers = lanes - bool(hash_);
            size_t const prefix = cursor_.written % 64;
            size_t const blocks = (prefix + values.size() + 63) / 64;
            size_t const stride = 64 * (blocks / workers + (blocks % workers != 0));
            size_t const tasks = (prefix + values.size() - 1) / stride + 1;
            auto stop = [&](size_t task) { return std::min(values.size(), (task + 1) * stride - prefix); };

            // Check the cuts before writing. Each lane may set boundaries
            // only above its predecessor's last chunk and through its own
            // last chunk, even if a producer delivers an unsorted interior.
            uint64_t const limit = 1ull << (2 * member_.k_);
            uint64_t previous = cursor_.previous;
            for (size_t task = 0; task < tasks; ++task)
            {
                uint64_t const last = values[stop(task) - 1];
                group_tools::require(last >= previous && last < limit, "empty, unsorted or out-of-range incoming member");
                previous = last;
            }
            Cursor tail;
            std::atomic<bool> wide{cursor_.wide_delta};
            run(tasks + bool(hash_), [&](size_t job)
            {
                if (hash_ && !job) return update_hash(values);
                size_t const task = job - bool(hash_);
                size_t const first = task ? stop(task - 1) : 0;
                size_t const end = stop(task);
                auto cursor = cursor_;
                if (first)
                {
                    unsigned const width = member_.k_ + PlotGroupFile::PROOFS_PER_CHUNK_BITS;
                    cursor.written += first;
                    cursor.previous = values[first - 1];
                    cursor.chunk = size_t(cursor.previous >> width);
                    cursor.next_word += (first * width + cursor.packed_bits) / 64;
                    cursor.packed_bits = 0;
                    cursor.packed_word = 0;
                }
                cursor = pack(cursor, values.subspan(first, end - first), values[end - 1] + 1);
                if (cursor.wide_delta) wide.store(true, std::memory_order_relaxed);
                if (end == values.size()) tail = cursor;
            });
            cursor_ = tail;
            cursor_.wide_delta = wide.load(std::memory_order_relaxed);
        }
        catch (...) { failed_ = true; throw; }
    }
    Member finish()
    {
        group_tools::require(!finished_ && !failed_ && cursor_.written == expected_, "incomplete packed member");
        size_t const chunks = size_t(PlotGroupFile::getChunkCountForK(member_.k_));
        while (cursor_.chunk < chunks) member_.boundaries_.set(++cursor_.chunk, cursor_.written);
        member_.identify();
        if (hash_)
        {
            hash_->commit(member_.id_, std::move(hash_state_));
            hash_ = nullptr;
        }
        member_.validated_deltas_ = !cursor_.wide_delta;
        if (cursor_.packed_bits) *cursor_.next_word = cursor_.packed_word;
        finished_ = true;
        return std::move(member_);
    }
private:
    Member member_;
    size_t expected_;
    struct Cursor
    {
        size_t written = 0, chunk = 0;
        uint64_t previous = 0;
        uint64_t* next_word = nullptr;
        uint64_t packed_word = 0;
        unsigned packed_bits = 0;
        bool wide_delta = false;
    } cursor_;

    void check_tile(std::span<uint64_t const> values) const
    {
        group_tools::require(!finished_ && !failed_ && values.size() <= expected_ - cursor_.written,
                             "packed member count exceeds declaration");
    }
    void update_hash(std::span<uint64_t const> values)
    {
        group_tools::require(values.size() <= SIZE_MAX / sizeof(uint64_t) &&
            pos2_sha256_state_update(hash_state_.get(), reinterpret_cast<uint8_t const*>(values.data()),
                values.size_bytes()) == POS2_OK, "cannot hash incoming member fragments");
    }
    Cursor pack(Cursor cursor, std::span<uint64_t const> values, uint64_t end)
    {
        unsigned const width = member_.k_ + PlotGroupFile::PROOFS_PER_CHUNK_BITS;
        uint64_t const mask = (1ull << width) - 1;
        uint64_t const maximum_delta = uint64_t(72 - member_.k_) * (178ull << (member_.k_ - 8));
        for (uint64_t value : values)
        {
            group_tools::require(value < end && (!cursor.written || value >= cursor.previous),
                                 "empty, unsorted or out-of-range incoming member");
            size_t const chunk = size_t(value >> width);
            if (cursor.written && chunk == cursor.chunk && value - cursor.previous >= maximum_delta)
                cursor.wide_delta = true;
            while (cursor.chunk < chunk) member_.boundaries_.set(++cursor.chunk, cursor.written);
            uint64_t const low = value & mask;
            cursor.packed_word |= low << cursor.packed_bits;
            unsigned const remaining = 64 - cursor.packed_bits;
            if (width >= remaining)
            {
                *cursor.next_word++ = cursor.packed_word;
                cursor.packed_word = width > remaining ? low >> remaining : 0;
                cursor.packed_bits = width - remaining;
            }
            else cursor.packed_bits += width;
            cursor.previous = value;
            ++cursor.written;
        }
        return cursor;
    }
    bool finished_ = false, failed_ = false;
    MemberBatchHash* hash_ = nullptr;
    MemberBatchHash::State hash_state_;
};

// Receives the same little-endian low-field words as CompactMemberBuilder,
// without a second full member or a host packing scan. Only the internal GPU
// producer may supply the validation summary, after its device work completes.
// A recovery hash reconstructs only each received tile's complete fields. It
// uses the same native logical framing as raw input without retaining a raw
// member or rescanning the completed compact allocation.
class CompactMemberReceiver
{
public:
    CompactMemberReceiver(uint8_t k, size_t count, bool trust_validation = true,
                          MemberBatchHash* hash = nullptr)
        : trust_validation_(trust_validation)
    {
        static_assert(PlotGroupFile::PROOFS_PER_CHUNK_BITS == 6,
                      "GPU compact transport requires the ordinary chunk layout");
        static_assert(std::endian::native == std::endian::little,
                      "packed transfer uses little-endian 64-bit fields");
        group_tools::require(count <= UINT32_MAX, "packed transfer requires narrow fragment indexes");
        (void)Member::compact_bytes(k, count);
        member_.k_ = k;
        member_.count_ = count;
        member_.packed_words_ = Member::packed_words(k, count);
        if (member_.packed_words_) member_.packed_.allocate(member_.packed_words_);
        member_.boundaries_.reset(size_t(PlotGroupFile::getChunkCountForK(k)), count);
        if (hash)
        {
            hash_state_ = hash->start(count);
            hash_ = hash;
        }
    }
    ~CompactMemberReceiver() { if (hash_) hash_->active_ = false; }
    CompactMemberReceiver(CompactMemberReceiver const&) = delete;
    CompactMemberReceiver& operator=(CompactMemberReceiver const&) = delete;
    CompactMemberReceiver(CompactMemberReceiver&&) = delete;
    CompactMemberReceiver& operator=(CompactMemberReceiver&&) = delete;
    void restart()
    {
        group_tools::require(!finished_ && !hash_, "packed retry requires a private, unhashed receiver");
        // A new prelude and its payload must overwrite the entire member
        // before it can finish. Keep the allocation for the same fragment count.
        written_ = 0;
        member_.validated_deltas_ = false;
        started_ = failed_ = false;
    }
    void append(PackedFragmentTile const& tile)
    {
        append_parallel(tile, 1, [](size_t, auto copy) { copy(0); });
    }
    // The transfer buffer is borrowed until run returns. Validate the tile
    // before splitting it, and advance the digest only after every copy joins.
    template<class Run>
    void append_parallel(PackedFragmentTile const& tile, size_t lanes, Run run)
    {
        group_tools::require(!finished_ && !failed_, "packed transfer is already finished or failed");
        try
        {
            if (!started_)
            {
                size_t const chunks = size_t(PlotGroupFile::getChunkCountForK(member_.k_));
                auto const validation = tile.validation;
                group_tools::require(tile.words.empty() && tile.boundaries.size() == chunks + 1 &&
                    validation.checked_count == member_.count_ &&
                    !(validation.flags & ~PackedMemberValidation::known_flags) &&
                    !(validation.flags & (PackedMemberValidation::out_of_range | PackedMemberValidation::unsorted)),
                    "invalid packed transfer validation or boundary prelude");
                group_tools::require(tile.boundaries.front() == 0 && tile.boundaries.back() == member_.count_,
                                     "packed transfer boundary endpoints differ");
                uint32_t previous = 0;
                for (size_t chunk = 0; chunk <= chunks; ++chunk)
                {
                    uint32_t const next = tile.boundaries[chunk];
                    group_tools::require(next >= previous && next <= member_.count_,
                                         "packed transfer boundaries are not ordered");
                    member_.boundaries_.set(chunk, next);
                    previous = next;
                }
                member_.validated_deltas_ = !(validation.flags & PackedMemberValidation::wide_delta);
                started_ = true;
                return;
            }
            group_tools::require(tile.boundaries.empty() && !tile.validation.checked_count && !tile.validation.flags &&
                tile.words.size() <= member_.packed_words_ - written_, "invalid packed transfer payload tile");
            if (!tile.words.empty())
            {
                size_t const count = std::clamp(lanes, size_t(1), tile.words.size());
                size_t const stride = tile.words.size() / count;
                run(count, [&](size_t task)
                {
                    size_t const first = task * stride;
                    size_t const end = task + 1 == count ? tile.words.size() : first + stride;
                    auto const words = tile.words.subspan(first, end - first);
                    std::copy(words.begin(), words.end(), member_.packed_.get() + written_ + first);
                });
            }
            written_ += tile.words.size();
            if (hash_)
            {
                unsigned const width = member_.k_ + PlotGroupFile::PROOFS_PER_CHUNK_BITS;
                size_t const available = std::min(member_.count_, written_ * 64 / width);
                MemberBatchHash::update(hash_state_.get(), member_.view(), hashed_, hash_chunk_, available);
            }
        }
        catch (...) { failed_ = true; throw; }
    }
    Member finish(bool deltas_checked = false)
    {
        group_tools::require(started_ && !finished_ && !failed_ && written_ == member_.packed_words_,
                             "incomplete packed transfer");
        unsigned const tail = unsigned((member_.count_ *
            (member_.k_ + PlotGroupFile::PROOFS_PER_CHUNK_BITS)) & 63);
        if (tail)
        {
            failed_ = (member_.packed_.get()[written_ - 1] >> tail) != 0;
            group_tools::require(!failed_, "packed transfer tail is not zero padded");
        }
        // A network peer's validation declaration cannot substitute for local
        // inspection. Packed words encode low fields only; the received chunk
        // boundaries provide their high fields. Check each region before
        // allowing codecs to rely on the validated-delta fast path.
        if (!trust_validation_ && !deltas_checked)
        {
            failed_ = true;
            auto const view = member_.view();
            uint64_t const maximum_delta = uint64_t(72 - member_.k_) * (178ull << (member_.k_ - 8));
            member_.validated_deltas_ = true;
            for (uint64_t chunk = 0; chunk < PlotGroupFile::getChunkCountForK(member_.k_); ++chunk)
            {
                auto const region = view.region(chunk);
                for (size_t i = 1; i < region.size(); ++i)
                {
                    group_tools::require(region[i] >= region[i - 1], "unsorted packed transfer payload");
                    if (region[i] - region[i - 1] >= maximum_delta) member_.validated_deltas_ = false;
                }
            }
            failed_ = false;
        }
        member_.identify();
        if (hash_)
        {
            group_tools::require(hashed_ == member_.count_, "incomplete packed member hash");
            hash_->commit(member_.id_, std::move(hash_state_));
            hash_ = nullptr;
        }
        finished_ = true;
        return std::move(member_);
    }
private:
    Member member_;
    size_t written_ = 0, hashed_ = 0, hash_chunk_ = 0;
    bool started_ = false, finished_ = false, failed_ = false;
    bool trust_validation_;
    MemberBatchHash* hash_ = nullptr;
    MemberBatchHash::State hash_state_;
};

inline void Member::compact(uint8_t k, MemberBatchHash* hash)
{
    if (compact())
    {
        group_tools::require(k == k_, "packed member k mismatch");
        return;
    }
    CompactMemberBuilder builder(k, size(), hash);
    builder.append(view().raw());
    *this = builder.finish();
}

// Preserve raw fixture callers while allowing owned/borrowed compact storage.
// This adapter owns no payload; its source collection must outlive engine work.
class Members
{
public:
    Members() = default;
    Members(std::vector<uint64_t> const* raw, size_t count) : raw_(raw, count) {}
    Members(Member const* stored, size_t count) : stored_(stored, count) {}
    Members(std::span<std::vector<uint64_t> const> raw) : raw_(raw) {}
    Members(std::span<std::vector<uint64_t>> raw) : raw_(raw) {}
    Members(std::vector<std::vector<uint64_t>> const& raw) : raw_(raw) {}
    template <size_t N> Members(std::array<std::vector<uint64_t>, N> const& raw) : raw_(raw) {}
    Members(std::span<Member const> stored) : stored_(stored) {}
    Members(std::span<Member> stored) : stored_(stored) {}
    Members(std::vector<Member> const& stored) : stored_(stored) {}
    template <size_t N> Members(std::array<Member, N> const& stored) : stored_(stored) {}
    size_t size() const { return raw_.empty() ? stored_.size() : raw_.size(); }
    bool empty() const { return size() == 0; }
    MemberView operator[](size_t index) const
    { return raw_.empty() ? stored_[index].view() : MemberView(raw_[index]); }
    Members subspan(size_t first, size_t count = std::dynamic_extent) const
    { return raw_.empty() ? Members(stored_.subspan(first, count)) : Members(raw_.subspan(first, count)); }
private:
    std::span<std::vector<uint64_t> const> raw_;
    std::span<Member const> stored_;
};

inline std::optional<std::array<uint8_t, 32>> MemberBatchHash::digest_for(Members members) const
{
    if (members.empty() || members.size() > size_) return std::nullopt;
    for (size_t i = 0; i < members.size(); ++i)
    {
        auto const member = members[i];
        if (!member.compact() || !member.immutable_id() || member.immutable_id() != prefixes_[i].id)
            return std::nullopt;
    }
    return prefixes_[members.size() - 1].digest;
}

inline constexpr size_t member_digest_words = 1024;
// Recovery binds the native uint64 count prefix and logical fragment bytes.
// Both ordinary growth and a resident final batch use this same contract.
inline std::array<uint8_t, 32> members_digest(uint8_t k, Members members,
    MemberBatchHash const* hash, std::function<void()> const& check_running)
{
    if (hash) if (auto digest = hash->digest_for(members)) return *digest;
    struct Reader
    {
        Members members;
        uint8_t k;
        size_t member = 0, chunk = 0, offset = 0;
        bool prefix = true;
        uint64_t count = 0;
        std::array<uint64_t, member_digest_words> decoded;
        std::exception_ptr error;
        std::function<void()> const* check_running = nullptr;
    } reader{members, k};
    reader.check_running = &check_running;
    auto next = [](void* context, pos2_sha256_segment* segment) noexcept -> int
    {
        auto& reader = *static_cast<Reader*>(context);
        try
        {
            (*reader.check_running)();
            if (reader.member == reader.members.size()) return 0;
            auto const view = reader.members[reader.member];
            if (reader.prefix)
            {
                reader.count = view.size();
                *segment = {reinterpret_cast<uint8_t const*>(&reader.count), sizeof(reader.count)};
                reader.prefix = false;
                return 1;
            }
            if (!view.compact())
            {
                auto const raw = view.raw();
                group_tools::require(raw.size() <= SIZE_MAX / sizeof(uint64_t), "member hash length overflow");
                auto const part = raw.subspan(reader.offset, std::min(raw.size() - reader.offset, reader.decoded.size()));
                *segment = {reinterpret_cast<uint8_t const*>(part.data()), part.size_bytes()};
                reader.offset += part.size();
                if (reader.offset == raw.size())
                { ++reader.member; reader.offset = 0; reader.prefix = true; }
                return 1;
            }
            size_t const chunks = size_t(PlotGroupFile::getChunkCountForK(reader.k));
            size_t filled = 0;
            while (reader.chunk < chunks && filled < reader.decoded.size())
            {
                auto const region = view.region(reader.chunk);
                size_t const count = std::min(region.size() - reader.offset, reader.decoded.size() - filled);
                region.copy_to(reader.offset, std::span(reader.decoded).subspan(filled, count));
                reader.offset += count; filled += count;
                if (reader.offset == region.size()) { ++reader.chunk; reader.offset = 0; }
            }
            *segment = {reinterpret_cast<uint8_t const*>(reader.decoded.data()), filled * sizeof(uint64_t)};
            if (reader.chunk == chunks)
            { ++reader.member; reader.chunk = 0; reader.prefix = true; }
            return 1;
        }
        catch (...) { reader.error = std::current_exception(); return -1; }
    };
    std::array<uint8_t, 32> result{};
    int status;
    if (hash && hash->size() && hash->size() < members.size() && hash->digest_for(members.subspan(0, hash->size())))
    {
        // Foreground CPU interrupted the producer between members. Resume the
        // ordinary digest reader at the first member outside its sealed prefix.
        reader.member = hash->size();
        MemberBatchHash::State state(pos2_sha256_state_clone(hash->prefixes_[reader.member - 1].state.get()));
        group_tools::require(bool(state), "cannot clone group hash state");
        pos2_sha256_segment segment{};
        while (next(&reader, &segment) == 1)
            group_tools::require(pos2_sha256_state_update(state.get(), segment.data, segment.len) == POS2_OK,
                "cannot hash incoming group members");
        status = pos2_sha256_state_digest(state.get(), result.data());
    }
    else status = pos2_sha256_stream(next, &reader, result.data());
    if (reader.error) std::rethrow_exception(reader.error);
    group_tools::require(status == POS2_OK, "cannot hash incoming group members");
    return result;
}
} // namespace group_grow
