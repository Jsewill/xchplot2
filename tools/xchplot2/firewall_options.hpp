#pragma once
#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#ifdef interface
#undef interface
#endif
#else
#include <arpa/inet.h>
#endif
#include <array>
#include <charconv>
#include <stdexcept>
#include <string>
#include <string_view>

namespace pos2gpu
{
inline void validate_firewall_source(std::string const& source)
{
    auto const slash = source.find('/');
    auto const host = source.substr(0, slash);
    auto const family = host.find(':') == host.npos ? AF_INET : AF_INET6;
    std::array<unsigned char, 16> address{};
    if (host.find('%') != host.npos || host.find('\0') != host.npos || ::inet_pton(family, host.c_str(), address.data()) != 1)
        throw std::invalid_argument("--from requires a numeric IPv4 or IPv6 address");
    if (slash == source.npos) return;
    unsigned prefix = 0;
    auto const end = source.data() + source.size();
    auto parsed = std::from_chars(source.data() + slash + 1, end, prefix);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::invalid_argument("--from prefix requires a nonnegative integer");
    if (prefix > (family == AF_INET ? 32u : 128u))
        throw std::invalid_argument("--from prefix exceeds its address family");
}
inline bool valid_windows_firewall_interface(std::string_view name)
{
    return name.find_first_of("\r\n*?[]`") == name.npos;
}
}
