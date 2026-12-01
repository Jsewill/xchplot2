// Numeric routes for a bound compute listener and its discovery interface.
#pragma once
#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#endif
#include <array>
#include <string>

namespace group_grow::pool
{
inline std::string numeric_address(sockaddr_storage const& value, unsigned index)
{
    std::array<char, INET6_ADDRSTRLEN> result{};
    if (value.ss_family == AF_INET)
    {
        auto const& ip = reinterpret_cast<sockaddr_in const&>(value);
        if (!::inet_ntop(AF_INET, &ip.sin_addr, result.data(), result.size())) return {};
        return result.data();
    }
    auto const& ip = reinterpret_cast<sockaddr_in6 const&>(value);
    if (IN6_IS_ADDR_V4MAPPED(&ip.sin6_addr))
    {
        if (!::inet_ntop(AF_INET, ip.sin6_addr.s6_addr + 12, result.data(), result.size())) return {};
        return result.data();
    }
    if (!::inet_ntop(AF_INET6, &ip.sin6_addr, result.data(), result.size())) return {};
    std::string output = result.data();
    if (IN6_IS_ADDR_LINKLOCAL(&ip.sin6_addr)) output += '%' + std::to_string(index);
    return output;
}
}
