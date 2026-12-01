// The PoS2 1.0 strength limit and the four-section match layout used by
// all supported plot sizes. Keep admission and generation on the same bounds.
#pragma once

#include <cstdint>
#include <stdexcept>

namespace pos2gpu {

constexpr bool supported_plot_k(uint64_t k)
{
    return k >= 18 && k <= 28 && !(k & 1);
}

constexpr bool supported_plot_strength(uint64_t k, uint64_t strength)
{
    return strength >= 2 && strength <= 17 && strength + 3 <= k;
}

constexpr bool supported_plot_parameters(uint64_t k, uint64_t strength)
{
    return supported_plot_k(k) && supported_plot_strength(k, strength);
}

inline void validate_plot_parameters(uint64_t k, uint64_t strength)
{
    if (!supported_plot_k(k)) throw std::invalid_argument("k must be even in [18, 28]");
    if (!supported_plot_strength(k, strength))
        throw std::invalid_argument("strength must be in [2, min(17, k - 3)]");
}

} // namespace pos2gpu
