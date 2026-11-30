// Linux mount records used by destination discovery, exclusions and recovery.
#pragma once
#include "host/GroupFarmFile.hpp"
#include <array>
#include <fstream>
#include <functional>
#include <limits>
#include <optional>
#include <sstream>

namespace group_grow
{
inline constexpr size_t farming_mount_record_bytes = 65536;
template<typename Visit>
inline void visit_farming_mounts(std::istream& mounts, Visit visit, std::function<void()> const& check = {})
{
    auto decode = [](std::string const& mount)
    {
        std::string decoded;
        for (size_t i = 0; i < mount.size(); ++i)
        {
            if (mount[i] == '\\' && i + 3 < mount.size() &&
                mount[i + 1] >= '0' && mount[i + 1] <= '7' && mount[i + 2] >= '0' && mount[i + 2] <= '7' &&
                mount[i + 3] >= '0' && mount[i + 3] <= '7')
            {
                decoded.push_back(char((mount[i + 1] - '0') * 64 + (mount[i + 2] - '0') * 8 + mount[i + 3] - '0'));
                i += 3;
            }
            else decoded.push_back(mount[i]);
        }
        return file_io::native_path(decoded);
    };
    // The identifying fields include two octal-escaped Linux paths. The
    // trailing filesystem-specific options can be much larger (e.g. overlay).
    std::array<char, farming_mount_record_bytes> line;
    while (mounts.good())
    {
        if (check) check();
        mounts.getline(line.data(), line.size());
        if (!mounts.gcount()) break;
        bool continued = mounts.fail() && !mounts.eof() && !mounts.bad();
        std::istringstream row(line.data());
        uint64_t id, parent; std::string device, root, mount, options;
        farm::inventory_detail::require(bool(row >> id >> parent >> device >> root >> mount >> options) && !(continued && row.eof()),
            "cannot parse mounted filesystem list");
        visit(id, parent, device, decode(root), decode(mount), options);
        while (continued)
        {
            if (check) check();
            mounts.clear(); mounts.getline(line.data(), line.size());
            continued = mounts.fail() && !mounts.eof() && !mounts.bad();
        }
    }
    farm::inventory_detail::require(mounts.eof() && !mounts.bad(), "cannot read mounted filesystem list");
}

#ifdef __linux__
inline std::filesystem::path farming_path_on_mount(std::filesystem::path const& path, std::filesystem::path const& mount,
                                                   std::filesystem::path const& origin)
{
    auto const suffix = path.lexically_relative(mount);
    farm::inventory_detail::require(!suffix.empty() && *suffix.begin() != "..", "farm mount changed while resolving a destination");
    auto result = suffix == "." ? origin : origin / suffix;
    if (result != result.root_path() && result.filename().empty()) result = result.parent_path();
    return result;
}

inline std::optional<uint64_t> farming_mount_id(int fd)
{
#ifdef STATX_MNT_ID
    struct statx native{};
    if (!::statx(fd, "", AT_EMPTY_PATH, STATX_MNT_ID, &native) && (native.stx_mask & STATX_MNT_ID))
        return native.stx_mnt_id;
#endif
    std::ifstream info("/proc/self/fdinfo/" + std::to_string(fd));
    for (std::string field; info >> field;) {
        if (field == "mnt_id:") {
            uint64_t id;
            if (info >> id) return id;
            break;
        }
        info.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    }
    return {};
}
#endif
} // namespace group_grow
