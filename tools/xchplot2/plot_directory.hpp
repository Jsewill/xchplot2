// Shared read-only walk for local proof checks and Chia's loaded-path comparison.
#pragma once
#include "host/Cancel.hpp"
#include "host/GroupFile.hpp"
#include "host/GroupFarmMetadata.hpp"
#include <filesystem>
#include <set>
#include <sstream>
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
// interrupted check as a bad file.
template<class Check, class Report>
void walk(std::vector<fs::path> pending, bool include_pos1, Check check, Report report)
{
    std::set<std::string> visited;
    while (!pending.empty() && !cancel_requested()) {
        auto dir = std::move(pending.back()); pending.pop_back();
        try {
            auto const current = inspect(dir);
            if (!io::is_directory(current.st_mode)) throw std::runtime_error("Directory changed while scanning.");
            if (current.st_ino && !visited.insert(identity(current)).second) continue;
            for (auto const& entry : fs::directory_iterator(dir)) {
                if (cancel_requested()) break;
                auto const& path = entry.path();
                try {
                    auto const info = inspect(path);
                    if (io::is_directory(info.st_mode)) {
                        using namespace group_grow::farm_metadata_detail;
                        if (group_work_kind(path, true) == GroupWork::none) pending.push_back(path);
                    } else if (io::is_regular(info.st_mode)) {
                        auto extension = io::path_text(path.extension());
                        for (char& ch : extension) if (ch >= 'A' && ch <= 'Z') ch += 'a' - 'A';
                        if ((extension == ".gplot" || (include_pos1 && extension == ".plot")) && !check(path, info))
                            return;
                    }
                } catch (std::exception const& error) {
                    if (cancel_requested()) break;
                    report(path, error.what());
                }
            }
        } catch (std::exception const& error) {
            report(dir, error.what());
        }
    }
}
}
