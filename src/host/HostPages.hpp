#pragma once
#include <bit>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>

namespace pos2gpu {

// Free bytes alone do not tell us whether a large-page fault has to compact
// memory. Count only already contiguous blocks big enough for a PMD mapping.
inline bool large_pages_available(std::istream& buddy, uint64_t page, uint64_t pmd, uint64_t bytes)
{
    if (!bytes || !std::has_single_bit(page) || !std::has_single_bit(pmd) || pmd <= page) return false;
    std::string line;
    while (std::getline(buddy, line)) {
        std::istringstream row(line);
        std::string node, id, zone, name;
        if (!(row >> node >> id >> zone >> name) || node != "Node" || zone != "zone" ||
            (name != "Normal" && name != "Movable")) continue;
        uint64_t count;
        for (uint64_t block = page; block && row >> count; block *= 2) {
            if (block < pmd) continue;
            if (count > (bytes - 1) / block) return true;
            bytes -= count * block;
        }
    }
    return false;
}

#ifdef __linux__
inline bool large_pages_available(uint64_t page, uint64_t bytes)
{
    std::ifstream buddy("/proc/buddyinfo");
    std::ifstream size("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size");
    uint64_t pmd;
    return size >> pmd && large_pages_available(buddy, page, pmd, bytes);
}
#endif

} // namespace pos2gpu
