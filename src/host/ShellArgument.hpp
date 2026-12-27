#pragma once

#include "host/GroupFile.hpp"
#include "host/PlotRuntimeOptions.hpp"
#include "host/Utf8.hpp"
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
    // Keep terminal controls and invalid filename bytes off the screen while
    // preserving the argument a user pastes into Bash or PowerShell.
    for (size_t i = 0; i < text.size();)
    {
        auto const size = utf8_sequence_size(text, i);
        unsigned char const c = text[i];
        if (!size || c < 32 || c == 127 || (c == 0xc2 && static_cast<unsigned char>(text[i + 1]) < 0xa0))
        {
#ifdef _WIN32
            std::string bytes;
            for (unsigned char byte : text)
            {
                if (!bytes.empty()) bytes += ',';
                bytes += std::to_string(byte);
            }
            return "([Text.Encoding]::UTF8.GetString([byte[]](" + bytes + ")))";
#else
            std::string word = "$'";
            for (unsigned char byte : text)
            {
                if (byte >= 32 && byte < 127 && byte != '\'' && byte != '\\') word += char(byte);
                else
                {
                    word += '\\';
                    word += char('0' + (byte >> 6));
                    word += char('0' + ((byte >> 3) & 7));
                    word += char('0' + (byte & 7));
                }
            }
            return word + '\'';
#endif
        }
        i += size;
    }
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

inline std::string shell_program(std::string_view program = plot_runtime_options().program)
{
    if (program == "xchplot2" || program == "xchplot2.exe" ||
        program == "xchplot2-cuda" || program == "xchplot2-cuda.exe") return std::string(program);
    namespace io = group_grow::file_io;
    try
    {
        auto path = io::native_path(std::string(program));
        if (path.has_parent_path()) path = io::normalized_absolute(path);
#ifdef _WIN32
        return "& " + shell_path(path);
#else
        return shell_path(path);
#endif
    }
    // If the invocation directory is gone, keep the selected executable.
    catch (std::filesystem::filesystem_error const&)
    {
#ifdef _WIN32
        return "& " + shell_argument(program);
#else
        return shell_argument(program);
#endif
    }
}
} // namespace pos2gpu
