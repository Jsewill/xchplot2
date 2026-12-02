// Published PoS2 names. The group header and job record establish identity.
#pragma once
#include <array>
#include <cstdint>
#include <ctime>
#include <iomanip>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>

namespace pos2gpu {

inline std::string plot_id_hex(std::array<uint8_t, 32> const& id)
{
    constexpr char digits[] = "0123456789abcdef";
    std::string result;
    result.reserve(64);
    for (auto byte : id) {
        result += digits[byte >> 4];
        result += digits[byte & 15];
    }
    return result;
}

// Chia's create_plots.py names a singleton by its group ID and member index.
inline std::string singleton_plot_basename(std::array<uint8_t, 32> const& group_id, unsigned k, unsigned index)
{
    auto name = "plot-k" + std::to_string(k) + '-' + plot_id_hex(group_id);
    if (index) name += '-' + std::to_string(index);
    return name + ".gplot";
}

inline std::string raw_plot_basename(std::array<uint8_t, 32> const& group_id, unsigned strength,
    unsigned collection, unsigned index)
{
    std::ostringstream name;
    name.imbue(std::locale::classic());
    name << "plot-" << plot_id_hex(group_id) << "-s" << std::setfill('0') << std::setw(2) << strength
         << "-m" << std::setw(3) << collection << "-i" << std::setw(5) << index << ".plot2";
    return name.str();
}

// CNI cpos labels a combined group with its collection, actual size and minute.
inline std::string group_plot_basename(std::array<uint8_t, 32> const& group_id, unsigned strength,
    unsigned collection, unsigned members, std::time_t timestamp)
{
    std::tm utc{};
#ifdef _WIN32
    if (::gmtime_s(&utc, &timestamp))
#else
    if (!::gmtime_r(&timestamp, &utc))
#endif
        throw std::runtime_error("cannot format the plot publication timestamp");
    std::ostringstream name;
    name.imbue(std::locale::classic());
    name << "gplot-" << plot_id_hex(group_id) << "-s" << std::setfill('0') << std::setw(2) << strength
         << "-m" << std::setw(3) << collection << "-x" << std::setw(5) << members << '-'
         << std::put_time(&utc, "%Y-%m-%d-%H-%M") << ".gplot";
    return name.str();
}

} // namespace pos2gpu
