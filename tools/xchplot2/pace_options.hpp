#pragma once
#include "host/GroupFarmPace.hpp"
#include "size_options.hpp"
#include <charconv>
#include <string_view>

namespace pos2gpu
{
inline group_grow::FillPace parse_fill_pace(std::string_view value)
{
    using namespace std::chrono;
    using Kind = group_grow::FillPace::Kind;
    auto invalid = [] { return std::invalid_argument(
        "--pace expects unlimited, transition, a positive rate (120/day or 2TiB/day), "
        "a duration (30d), or a UTC deadline (YYYY-MM-DD or YYYY-MM-DDTHH:MMZ)"); };
    if (value == "unlimited") return {};
    if (value == "transition") return {Kind::transition, 0, "transition"};
    if (value.empty() || value.size() > 40) throw invalid();
    if (value.size() >= 10 && value[4] == '-' && value[7] == '-')
    {
        auto part = [&](size_t start, size_t count) {
            unsigned result = 0;
            auto const first = value.data() + start;
            auto const parsed = std::from_chars(first, first + count, result);
            if (parsed.ec != std::errc{} || parsed.ptr != first + count) throw invalid();
            return result;
        };
        auto const date = year(int(part(0, 4))) / month(part(5, 2)) / day(part(8, 2));
        if (!date.ok() || int(date.year()) < 1) throw invalid();
        sys_seconds end = sys_days(date);
        if (value.size() == 10) end += days(1); // The named day is inclusive.
        else
        {
            if (value.size() != 17 || value[10] != 'T' || value[13] != ':' || value[16] != 'Z') throw invalid();
            auto const h = part(11, 2), m = part(14, 2);
            if (h > 23 || m > 59) throw invalid();
            end += hours(h) + minutes(m);
        }
        return {Kind::deadline, static_cast<long double>(end.time_since_epoch().count()), std::string(value)};
    }
    auto number = [&](std::string_view& part) -> long double {
        auto const end = part.find_first_not_of("0123456789.");
        auto const digits = part.substr(0, end);
        if (digits.empty() || digits.front() == '.' || digits.back() == '.') throw invalid();
        double n = 0;
        auto const parsed = std::from_chars(digits.data(), digits.data() + digits.size(), n, std::chars_format::fixed);
        if (parsed.ec != std::errc{} || parsed.ptr != digits.data() + digits.size() || !(n > 0)) throw invalid();
        part.remove_prefix(digits.size());
        return n;
    };
    auto interval = [&](std::string_view part) {
        long double total = 0;
        unsigned previous = 0;
        while (!part.empty())
        {
            auto const n = part.front() >= '0' && part.front() <= '9' ? number(part) : 1.L;
            auto unit = part.substr(0, part.find_first_of("0123456789."));
            part.remove_prefix(unit.size());
            if (unit.size() > 2 && unit.ends_with('s')) unit.remove_suffix(1);
            unsigned const scale = unit == "s" || unit == "sec" || unit == "second" ? 1 :
                unit == "m" || unit == "min" || unit == "minute" ? 60 :
                unit == "h" || unit == "hr" || unit == "hour" ? 3600 :
                unit == "d" || unit == "day" ? 86400 :
                unit == "w" || unit == "week" ? 604800 : 0;
            if (!scale || (previous && scale >= previous)) throw invalid();
            total += n * scale;
            previous = scale;
        }
        if (!total) throw invalid();
        return total;
    };
    auto const slash = value.find('/');
    auto const quantity = value.substr(0, slash);
    auto suffix = quantity;
    auto const n = number(suffix);
    if (slash == value.npos) return {Kind::duration, interval(quantity), std::string(value)};
    auto const period = value.substr(slash + 1);
    if (period == "member") return {Kind::members, interval(quantity), std::string(value)};
    auto const seconds = interval(period);
    if (suffix.empty() || suffix == "member" || suffix == "members")
        return {Kind::members, seconds / n, std::string(value)};
    // Only the quantity before a slash can be a size. Keep the binary
    // suffixes and case rules shared with the other size options.
    if (suffix.find_first_of("0123456789.+-") != suffix.npos) throw invalid();
    uint64_t bytes = 0;
    if (!parse_byte_size(std::string(quantity), bytes) || !bytes) throw invalid();
    return {Kind::bytes, seconds / bytes, std::string(value)};
}
}
