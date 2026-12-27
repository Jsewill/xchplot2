// The PoS2 1.0 strength limit and the four-section match layout used by
// all supported plot sizes. Keep admission and generation on the same bounds.
#pragma once

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace pos2gpu {

// The canonical member format is independent of the application build,
// the network and the choice of CPU/GPU implementation. Older farm plans,
// v2 batch rows and generation leases already imply this specific format.
namespace plot_format {
inline constexpr std::string_view pos2_1_0 = "pos2-1.0";
inline constexpr auto current = pos2_1_0;
inline constexpr unsigned smallest_k = 18, largest_k = 28;
// Adding a test geometry must not change the default on an existing network.
inline constexpr unsigned farming_k = 28;
inline constexpr auto sizes = [] {
    std::array<uint8_t, (largest_k - smallest_k) / 2 + 1> values{};
    for (unsigned i = 0; i < values.size(); ++i) values[i] = uint8_t(smallest_k + 2 * i);
    return values;
}();
inline constexpr unsigned section_bits = 2;
inline constexpr unsigned sections = 1u << section_bits;
inline constexpr unsigned proofs_per_chunk_bits = 6;
inline constexpr unsigned proofs_per_chunk = 1u << proofs_per_chunk_bits;
inline constexpr unsigned min_strength = 2, max_strength = 17;
inline constexpr unsigned strengths = max_strength - min_strength + 1;

// A manifest's format column is also its compatibility contract. Keep
// these spellings bound to the original canonical rows and memo.
inline constexpr std::string_view single_member = "gplot-v2";
inline constexpr std::string_view raw_member = "raw-v2";
inline constexpr std::string_view grouped = "gplot-v2-grouped";

// Low-memory layouts with fixed-width rows and section indexes require
// this particular geometry, even if the general plotter gains more sizes.
constexpr bool k28_layout(unsigned k)
{
    return current == pos2_1_0 && k == 28 && sections == 4;
}

// Match the producer's per-section bound (TableConstructorGeneric.hpp).
// CPU admission and GPU shards must use the same table envelope.
constexpr uint64_t max_section_rows(int k, int bits = section_bits)
{
    // The reference's margin is relative to k28, independent of the
    // largest supported k or the network's choice of farming size.
    const int margin = 8 - (28 - k) / 2;
    return (uint64_t{1} << (k - bits)) + (uint64_t{1} << (k - margin));
}

// Host-only planning does not depend on a built copy of PlotGroupFile.
// The reference tests check both counts for every supported geometry.
constexpr uint64_t chunk_count(unsigned k)
{
    if (k < proofs_per_chunk_bits || k - proofs_per_chunk_bits >= 64)
        throw std::invalid_argument("invalid group chunk count");
    return uint64_t{1} << (k - proofs_per_chunk_bits);
}
} // namespace plot_format

constexpr bool supported_plot_k(uint64_t k)
{
    return k >= plot_format::smallest_k && k <= plot_format::largest_k && !(k & 1);
}

constexpr bool supported_plot_strength(uint64_t k, uint64_t strength)
{
    return strength >= plot_format::min_strength && strength <= plot_format::max_strength && strength + 3 <= k;
}

constexpr bool supported_plot_parameters(uint64_t k, uint64_t strength)
{
    return supported_plot_k(k) && supported_plot_strength(k, strength);
}

static_assert(supported_plot_parameters(plot_format::farming_k, plot_format::min_strength));

inline void validate_plot_parameters(uint64_t k, uint64_t strength)
{
    if (!supported_plot_k(k)) throw std::invalid_argument("k must be even in [" +
        std::to_string(plot_format::smallest_k) + ", " + std::to_string(plot_format::largest_k) + "]");
    if (!supported_plot_strength(k, strength))
        throw std::invalid_argument("strength must be in [" + std::to_string(plot_format::min_strength) +
            ", min(" + std::to_string(plot_format::max_strength) + ", k - 3)]");
}

} // namespace pos2gpu
