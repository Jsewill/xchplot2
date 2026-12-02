#pragma once

#include <filesystem>
#include <string>
#include <string_view>

namespace pos2gpu {
inline std::string powershell_literal(std::string value)
{
    // PowerShell accepts typographic apostrophes as single-quote delimiters.
    for (std::string_view quote : {"'", "‘", "’", "‚", "‛"})
        for (size_t i = value.find(quote); i != value.npos; i = value.find(quote, i + 2 * quote.size()))
            value.insert(i, quote);
    return "'" + value + "'";
}

inline std::string shell_argument(std::string_view text)
{
#ifdef _WIN32
    return powershell_literal(std::string(text));
#else
    std::string result = "'";
    for (char c : text)
    {
        if (c == '\'') result += "'\\'";
        result += c;
    }
    return result + '\'';
#endif
}

inline std::string shell_path(std::filesystem::path const& path)
{
    auto const text = path.u8string();
    return shell_argument({reinterpret_cast<char const*>(text.data()), text.size()});
}
} // namespace pos2gpu
