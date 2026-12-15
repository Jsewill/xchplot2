// Byte accounting and cancellation shared by the group controller and its admission checks.
#pragma once
#include "host/GroupEngine.hpp"
#include "host/GroupOptions.hpp"
#include <iomanip>
#include <sstream>

namespace group_grow::controller
{
namespace fs = std::filesystem;
using Arguments = pos2gpu::GroupOptions;
using Interrupted = ConstructionInterrupted;
inline void check_cancel(Arguments const& args)
{
    if (args.cancelled && args.cancelled()) throw Interrupted{};
}

inline constexpr uint64_t mib = 1024 * 1024;

inline uint64_t sum(uint64_t left, uint64_t right)
{
    require(right <= UINT64_MAX - left, "byte count overflow");
    return left + right;
}
inline uint64_t product(uint64_t left, uint64_t right)
{
    require(!right || left <= UINT64_MAX / right, "byte count overflow");
    return left * right;
}

inline std::string farming_count(uint64_t count, char const* singular, char const* plural)
{
    return std::to_string(count) + ' ' + (count == 1 ? singular : plural);
}

inline std::string farming_size(uint64_t bytes)
{
    constexpr char const* units[]{"B", "KiB", "MiB", "GiB", "TiB", "PiB"};
    long double value = bytes; unsigned unit = 0;
    while (value >= 1024 && unit + 1 < std::size(units)) { value /= 1024; ++unit; }
    std::ostringstream out; out << std::fixed << std::setprecision(unit ? 2 : 0) << value << ' ' << units[unit];
    return out.str();
}
} // namespace group_grow::controller
