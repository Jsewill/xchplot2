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
#include <string_view>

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

inline bool private_route_address(std::string const& host)
{
    if (host.find('\0') != host.npos || host.find('%') != host.npos) return false;
    std::array<unsigned char, 16> ip{};
    if (::inet_pton(AF_INET, host.c_str(), ip.data()) == 1)
        return ip[0] == 10 || (ip[0] == 172 && ip[1] >= 16 && ip[1] < 32) ||
            (ip[0] == 192 && ip[1] == 168) || (ip[0] == 100 && ip[1] >= 64 && ip[1] < 128);
    return ::inet_pton(AF_INET6, host.c_str(), ip.data()) == 1 && (ip[0] & 0xfe) == 0xfc;
}

// A command copied to another machine cannot use this host's loopback,
// wildcard listener or interface scope. A reported route still requires
// the worker's normal connection and authentication.
inline bool worker_route_host(std::string host)
{
    if (host.find('\0') != host.npos) return false;
    in_addr v4{};
    in6_addr v6{};
    if (::inet_pton(AF_INET6, host.c_str(), &v6) == 1)
    {
        if (IN6_IS_ADDR_V4MAPPED(&v6))
        {
            auto first = v6.s6_addr[12];
            return first && first != 127 && first < 224;
        }
        return !IN6_IS_ADDR_UNSPECIFIED(&v6) && !IN6_IS_ADDR_LOOPBACK(&v6) &&
            !IN6_IS_ADDR_LINKLOCAL(&v6) && !IN6_IS_ADDR_MULTICAST(&v6);
    }
    if (::inet_pton(AF_INET, host.c_str(), &v4) == 1)
    {
        auto first = ntohl(v4.s_addr) >> 24;
        return first && first != 127 && first < 224;
    }
    for (auto& c : host) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    if (host.ends_with('.')) host.pop_back();
    if (host.empty() || host.ends_with('.') || host.size() > 253 || host == "localhost" || host.starts_with("localhost.") || host.ends_with(".localhost") ||
        host.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789.-") != host.npos) return false;
    bool numeric = true;
    for (std::string_view labels(host); !labels.empty();)
    {
        auto const dot = labels.find('.');
        auto const label = labels.substr(0, dot);
        if (label.empty() || label.size() > 63 || label.front() == '-' || label.back() == '-') return false;
        numeric &= label.starts_with("0x") ? label.substr(2).find_first_not_of("0123456789abcdef") == label.npos :
            label.find_first_not_of("0123456789") == label.npos;
        if (dot == labels.npos) break;
        labels.remove_prefix(dot + 1);
    }
    return !numeric;
}
}
