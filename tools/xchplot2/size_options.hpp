#pragma once
#include <cctype>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace pos2gpu
{
// Bare bytes and binary K/M/G/T units. Single-member plotting also accepts "min".
inline bool parse_byte_size(std::string s, std::uint64_t& out_bytes, bool allow_min = false)
{
    for (auto& c : s) c = static_cast<char>(std::tolower((unsigned char)c));
    if (allow_min && s == "min") { out_bytes = 0; return true; }
    if (s.empty()) return false;

    // Split trailing unit suffix (k/m/g/t, optional 'i', optional 'b').
    std::size_t pos = 0;
    long double value = 0.0L;
    try { value = std::stold(s, &pos); }
    catch (...) { return false; }
    if (!std::isfinite(value) || value < 0.0L) return false;

    std::string unit = s.substr(pos);
    std::uint64_t mult = 1;
    if (!unit.empty()) {
        char u = unit[0];
        if      (u == 'k') mult = 1ULL << 10;
        else if (u == 'm') mult = 1ULL << 20;
        else if (u == 'g') mult = 1ULL << 30;
        else if (u == 't') mult = 1ULL << 40;
        else if (unit == "b") mult = 1;
        else return false;
        // Allow "gib"/"gb"/"g"; reject anything else.
        std::string rest = unit.substr(1);
        if (!(rest.empty() || rest == "b" || rest == "ib")) return false;
    }
    value *= static_cast<long double>(mult);
    if (!std::isfinite(value) || value >= std::ldexp(1.0L, 64)) return false;
    out_bytes = static_cast<std::uint64_t>(value);
    return true;
}

inline bool parse_scratch_write_limit(std::string const& value, uint64_t& bytes, bool& daily)
{
    daily = value.ends_with("/day");
    if (value == "unlimited") { bytes = UINT64_MAX; return true; }
    return parse_byte_size(daily ? value.substr(0, value.size() - 4) : value, bytes);
}

inline uint64_t compute_byte_size(std::string const& value, std::string const& option)
{
    uint64_t bytes = 0;
    if (!parse_byte_size(value, bytes)) throw std::invalid_argument(option + " requires a byte count or a size such as 8G");
    return bytes;
}
}
