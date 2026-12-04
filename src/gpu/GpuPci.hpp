#pragma once

#include <array>
#include <charconv>
#include <iomanip>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace pos2gpu {
inline std::string gpu_pci_identity(std::array<unsigned, 4> const& fields)
{
    if (fields[0] > 65535 || fields[1] > 255 || fields[2] > 31 || fields[3] > 7) return {};
    std::ostringstream out;
    out << "pci:" << std::hex << std::setfill('0') << std::setw(4) << fields[0] << ':'
        << std::setw(2) << fields[1] << ':' << std::setw(2) << fields[2] << '.' << fields[3];
    return out.str();
}

inline std::string pci_identity(std::string_view address)
{
    // CUDA and HIP use domain:bus:device.function. Normalize optional wider
    // domain padding and reject incomplete/overflowed responses.
    std::array<unsigned, 4> fields{};
    for (size_t i = 0; i < fields.size(); ++i) {
        auto const separator = i < 2 ? ':' : '.';
        auto const end = i == 3 ? address.size() : address.find(separator);
        if (end == address.npos || !end) return {};
        auto const result = std::from_chars(address.data(), address.data() + end, fields[i], 16);
        if (result.ec != std::errc{} || result.ptr != address.data() + end) return {};
        address.remove_prefix(end + (i != 3));
    }
    return address.empty() ? gpu_pci_identity(fields) : std::string{};
}

// One PCI function may expose a native backend and an OpenCL alias, or
// multiple partitions on the same backend. Only the former has a unique
// automatic choice. Never turn a missing physical selection into GPU zero.
template<class Devices>
int gpu_at_pci(std::string const& identity, Devices const& devices)
{
    int match = -1, preferred = -1;
    unsigned matches = 0, preferred_count = 0;
    std::set<std::string> backends;
    bool partitions = false;
    for (auto const& device : devices) {
        if (device.physical_identity != identity) continue;
        match = int(device.id);
        ++matches;
        if (!backends.insert(device.backend).second) partitions = true;
        if (device.auto_dispatchable) { preferred = match; ++preferred_count; }
    }
    if (matches == 1) return match;
    if (!partitions && preferred_count == 1) return preferred;
    if (!matches) throw std::invalid_argument("GPU " + identity +
        " is unavailable. Run xchplot2 devices -v to see the visible GPUs and PCI addresses.");
    throw std::invalid_argument("GPU " + identity +
        " has multiple visible devices. Use xchplot2 devices -v and select the required gpuN.");
}
} // namespace pos2gpu
