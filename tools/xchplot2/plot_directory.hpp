// Shared read-only walk for local proof checks and Chia's loaded-path comparison.
#pragma once
#include "host/Cancel.hpp"
#include "host/GroupFile.hpp"
#include "host/GroupFarmMetadata.hpp"
#include "host/WindowsFile.hpp"
#include <algorithm>
#include <filesystem>
#include <map>
#include <sstream>
#include <utility>
#include <vector>

namespace pos2gpu::plot_directory {
namespace io = group_grow::file_io;
namespace fs = std::filesystem;

inline io::Stat inspect(fs::path const& path)
{
    io::Stat result{};
    if (io::inspect_link(path, &result, io::FileUse::ordinary))
        throw fs::filesystem_error("inspect plot directory entry", path, {errno, std::generic_category()});
    return result;
}

inline std::string identity(io::Stat const& stat)
{
    std::ostringstream key;
    key << std::hex << stat.st_dev << '-' << stat.st_ino;
#ifdef _WIN32
    key << '-' << stat.st_ino_high;
#endif
    return key.str();
}

// A check can end the walk without marking an unavailable device or an
// interrupted check as a bad file. Return the first directory whose entries
// changed after enumeration began. A move from a later directory to an
// earlier one can otherwise look like a missing plot.
template<class Check, class Report>
fs::path walk(std::vector<fs::path> const& roots, bool include_pos1, Check check, Report report,
              io::Stat const* own_writes = nullptr)
{
    // A drive can be unmounted while a sibling is being checked, either
    // before or after its turn. Keep the native spelling without a second
    // copy of the path components. Explicit roots can be separate drives.
    using Directory = std::pair<std::string, fs::path::string_type>;
    struct Visited {
        fs::path::string_type name;
        decltype(io::modified_time(io::Stat{})) modified;
    };
    std::multimap<std::string, Visited> visited;
    std::vector<Directory> pending;
    constexpr size_t max_bytes = 256 * 1024 * 1024;
    size_t retained = 0;
    constexpr auto changed = "Directory changed while scanning. Check the mount and repeat the scan.";
    constexpr auto too_large = "Directory list exceeds the scan memory budget. Scan smaller directories separately.";
    auto strings = [](auto const& id, auto const& name) {
        return id.capacity() + 1 + (name.capacity() + 1) * sizeof(fs::path::value_type);
    };
    auto queue = [&](fs::path const& path, std::string id) {
        Directory child{std::move(id), path.native()};
        auto const bytes = strings(child.first, child.second);
        // Both arrays are live while the queue grows.
        auto const next = pending.size() == pending.capacity() ? std::max<size_t>(32, pending.capacity() * 2) : 0;
        if (bytes + (pending.capacity() + next) * sizeof(Directory) > max_bytes - retained) {
            report(path, too_large);
            return false;
        }
        if (next) pending.reserve(next);
        pending.push_back(std::move(child));
        retained += bytes;
        return true;
    };
    for (auto const& root : roots) {
        if (cancel_requested()) return {};
        try {
            if (!queue(root, identity(inspect(root)))) return {};
        } catch (std::exception const& error) {
            report(root, error.what());
        }
    }
    while (!pending.empty() && !cancel_requested()) {
        auto [expected, name] = std::move(pending.back()); pending.pop_back();
        retained -= strings(expected, name);
        fs::path const dir(name);
        try {
            auto const current = inspect(dir);
            auto id = identity(current);
            if (!io::is_directory(current.st_mode) || expected != id)
                throw std::runtime_error(changed);
            if (current.st_ino && visited.contains(id)) continue;
            auto const bytes = strings(id, name) + sizeof(typename decltype(visited)::value_type) + 8 * sizeof(void*);
            if (bytes + pending.capacity() * sizeof(Directory) > max_bytes - retained) {
                report(dir, too_large);
                return {};
            }
            visited.emplace(std::move(id), Visited{std::move(name), io::modified_time(current)});
            retained += bytes;
            // Use the same long-path enumeration as the saved-job index.
            if (any_private_entry(dir, [&](fs::path const& filename) {
                if (cancel_requested()) return true;
                auto const path = dir / filename;
                try {
                    auto const info = inspect(path);
                    if (io::is_directory(info.st_mode)) {
                        using namespace group_grow::farm_metadata_detail;
                        if (group_work_kind(path, true) == GroupWork::none && !queue(path, identity(info))) return true;
                    } else if (io::is_regular(info.st_mode)) {
                        auto extension = io::path_text(path.extension());
                        for (char& ch : extension) if (ch >= 'A' && ch <= 'Z') ch += 'a' - 'A';
                        if ((extension == ".gplot" || (include_pos1 && extension == ".plot")) && !check(path, info))
                            return true;
                    }
                } catch (std::exception const& error) {
                    if (cancel_requested()) return true;
                    report(path, error.what());
                }
                return false;
            })) return {};
        } catch (std::exception const& error) {
            report(dir, error.what());
        }
    }
    fs::path modified;
    for (auto const& [id, entry] : visited) {
        if (cancel_requested()) return {};
        fs::path const dir(entry.name);
        try {
            auto const current = inspect(dir);
            if (!io::is_directory(current.st_mode) || identity(current) != id) report(dir, changed);
            else if (modified.empty()) {
                auto const expected = own_writes && current.st_ino && io::same_file(*own_writes, current)
                    ? io::modified_time(*own_writes) : entry.modified;
                if (!io::same_time(io::modified_time(current), expected)) modified = dir;
            }
        } catch (std::exception const& error) {
            report(dir, error.what());
        }
    }
    return modified;
}
}
