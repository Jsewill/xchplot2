// Exercise the CUDA offset representation without requiring a GPU.
#include "gpu/CompactMatchIndex.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace {
namespace index16 = pos2gpu::compact_match_index;

void require(bool ok, char const* message)
{
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

void boundaries()
{
    constexpr uint32_t base = 0x10000000;
    constexpr uint16_t untouched = 0xcafe;
    // A singleton directory also tests the final entry of each plane.
    for (int delta = -32769; delta <= 32769; ++delta) {
        uint16_t words[2] = {0, untouched};
        uint32_t const rank = base + delta;
        index16::store(words, 1, 0, rank, base, false);
        bool const direct = -16384 <= delta && delta <= 16383;
        require((words[0] < 0x8000) == direct, "incorrect exception marker");
        if (direct) require(words[1] == untouched, "direct entry wrote the fallback plane");
        require(index16::load(words, 1, 0, base, false) == rank, "residual round trip");
    }
}

template<size_t N>
void directory(std::array<uint32_t, N> const& ranks)
{
    std::array<uint16_t, 2 * N + 2> storage{};
    storage.front() = storage.back() = 0xabcd;
    auto* words = storage.data() + 1;
    bool const wide = index16::needs_full_width(ranks.back());
    for (uint32_t i = 0; i < N; ++i)
        index16::store(words, N, i, ranks[i], ranks.front(), wide);
    for (uint32_t i = 0; i < N; ++i)
        require(index16::load(words, N, i, ranks.front(), wide) == ranks[i],
                "wrong rank or end sentinel");
    require(storage.front() == 0xabcd && storage.back() == 0xabcd, "directory guard overwritten");
}
} // namespace

int main()
{
    boundaries();
    require(!index16::needs_full_width(0x7fffffffu), "31-bit offsets fit with a marker");
    require(index16::needs_full_width(0x80000000u), "32-bit offsets need both halves");
    directory<4>({0, 0, 0, 0});
    directory<6>({37, 37, 39, 80000, 80000, 0x7fffffffu});
    directory<3>({0x7ffffffdu, 0x7ffffffeu, 0x80000000u});
    directory<4>({0, 0x80000000u, 0xfffffffeu, std::numeric_limits<uint32_t>::max()});
}
