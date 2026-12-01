#pragma once

#include "host/Utf8.hpp"
#include <ostream>
#include <stdexcept>
#include <string_view>

namespace pos2gpu
{
inline void write_json_text(std::ostream& out, std::string_view value)
{
    static constexpr char hex[] = "0123456789abcdef";
    if (!valid_utf8(value)) {
        // A native pathname can contain bytes that have no JSON string representation.
        out << "{\"bytes_hex\":\"";
        for (unsigned char c : value) out << hex[c >> 4] << hex[c & 15];
        out << "\"}";
        return;
    }
    out << '"';
    for (unsigned char c : value) {
        if (c == '"' || c == '\\') out << '\\' << c;
        else if (c < 0x20) out << "\\u00" << hex[c >> 4] << hex[c & 15];
        else out << c;
    }
    out << '"';
}

inline void write_json_key(std::ostream& out, std::string_view key)
{
    if (!valid_utf8(key)) throw std::invalid_argument("JSON object keys must be UTF-8");
    write_json_text(out, key);
    out << ':';
}
}
