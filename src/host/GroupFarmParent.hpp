// A path that previously selected mounted farm members must still select their
// job when none of the original volumes currently occupies that path.
#pragma once
#include "host/GroupFarmState.hpp"
#include "host/GroupStorage.hpp"
#include "host/ShellArgument.hpp"

namespace group_grow
{
inline std::string farming_next_command(std::vector<std::string> const& arguments)
{
    std::string result;
#ifdef _WIN32
    result = "& ";
#endif
    for (auto const& argument : arguments)
    {
        if (!result.empty() && result.back() != ' ') result += ' ';
        result += pos2gpu::shell_argument(argument);
    }
    return result;
}

namespace farming_parent_detail
{
namespace fs = std::filesystem;
struct Selection
{
    std::string parent, identity, job, member, members;
    bool pending = false;
};
inline std::string member_digest(std::set<std::string> const& identities)
{
    std::ostringstream out;
    for (auto const& identity : identities) out << std::quoted(identity) << '\n';
    return stream_state::digest(out.str());
}
inline std::string parent_key(fs::path const& parent)
{
#ifdef _WIN32
    auto const& name = parent.native();
    auto const length = ::LCMapStringEx(LOCALE_NAME_INVARIANT, LCMAP_UPPERCASE, name.c_str(), -1,
        nullptr, 0, nullptr, nullptr, 0);
    require(length > 0, "cannot identify the mounted-drive parent path");
    std::wstring folded(size_t(length), L'\0');
    require(::LCMapStringEx(LOCALE_NAME_INVARIANT, LCMAP_UPPERCASE, name.c_str(), -1,
        folded.data(), length, nullptr, nullptr, 0) == length, "cannot identify the mounted-drive parent path");
    folded.pop_back();
    return stream_state::digest(file_io::path_text(fs::path(folded)));
#else
    return stream_state::digest(file_io::path_text(parent));
#endif
}
inline fs::path record_directory(fs::path const& parent, bool create)
{ return farm_metadata_detail::account_state_directory(fs::path("farm-parents") / parent_key(parent), create); }
inline std::optional<Selection> load(fs::path const& directory, fs::path const& parent, uint64_t memory_limit)
{
    if (directory.empty()) return {};
    Selection saved;
    auto const pending = directory / "selection.next", published = directory / "selection";
    auto present = [](auto const& path) { return farm_metadata_detail::present(path, file_io::FileUse::ordinary); };
    saved.pending = present(pending);
    if (!saved.pending && !present(published))
    {
        saved.pending = present(pending);
        if (!saved.pending) return {};
    }
    auto const budget = std::min<uint64_t>(memory_limit, 8 * 1024 * 1024);
    FarmingStateFile file;
    try { file = read_farming_state(saved.pending ? pending : published, budget); }
    catch (std::runtime_error const&)
    {
        if (!saved.pending || present(pending)) throw;
        // The owner completed the atomic rename between inspection and open.
        saved.pending = false;
        file = read_farming_state(published, budget);
    }
    std::istringstream in(file.body);
    std::string version;
    std::getline(in, version);
    in >> std::quoted(saved.parent) >> std::quoted(saved.identity) >> std::quoted(saved.job) >> std::quoted(saved.member);
    if (version == "ordinary-farming-parent-v2") in >> std::quoted(saved.members);
    auto const root = file_io::native_path(saved.parent), member = file_io::native_path(saved.member);
    auto hex = [](std::string const& value) { return value.size() == 64 && value.find_first_not_of("0123456789abcdef") == std::string::npos; };
    require(in && ((version == "ordinary-farming-parent-v1" && !saved.pending) ||
        (version == "ordinary-farming-parent-v2" && hex(saved.members))) && root.is_absolute() && !saved.identity.empty() && hex(saved.job) &&
        farming_mount_within(root, parent) && farming_mount_within(parent, root) && farming_mount_below(member, parent),
        "invalid saved mounted-drive selection for " + file_io::path_text(parent));
    in >> std::ws;
    require(in.eof(), "unexpected data in saved mounted-drive selection for " + file_io::path_text(parent));
    return saved;
}
enum class Member { absent, active, detached, unclaimed };
struct Membership
{
    std::string digest;
    uint64_t revision = 0;
    std::map<std::string, Member> native;
    Member get(std::string const& identity) const
    {
        auto const found = native.find(identity);
        return found == native.end() ? Member::absent : found->second;
    }
};
inline Member inspect(FarmingMetadataDirectory const& metadata, std::string const& identity,
    std::string const& job, uint64_t memory_limit, Membership& known)
{
    if (!metadata.recorded) return Member::unclaimed;
    for (auto const* name : {"grow-farm.plan", "grow-farm.plan.next"})
    {
        auto const path = metadata.path / name;
        if (!farm_metadata_detail::present(path)) continue;
        auto const file = read_farming_state(path, memory_limit);
        if (known.digest == file.digest)
        {
            auto const role = known.get(identity);
            require(stream_state::stamp(path) == file.stamp, "farming plan changed while loading");
            if (role != Member::absent) return role;
            continue;
        }
        auto const state = parse_farming_state(file.body, memory_limit, FarmingStateLoad::metadata_only);
        require(stream_state::stamp(path) == file.stamp, "farming plan changed while loading");
        if (!job.empty() && state.job_id != job) continue;
        auto const member = std::find_if(state.directories.begin(), state.directories.end(),
            [&](auto const& drive) { return drive.directory_identity == identity; });
        if (member == state.directories.end()) continue;
        if (state.revision >= known.revision)
        {
            known.native.clear();
            for (auto const& drive : state.directories)
                known.native[drive.directory_identity] = farming_member(drive) ? Member::active : Member::detached;
            known.digest = file.digest;
            known.revision = state.revision;
        }
        return farming_member(*member) ? Member::active : Member::detached;
    }
    return Member::absent;
}
} // namespace farming_parent_detail

inline std::optional<farming_parent_detail::Selection> saved_farming_parent(std::filesystem::path const& root, uint64_t memory_limit)
{
    try { return farming_parent_detail::load(farming_parent_detail::record_directory(root, false), root, memory_limit); }
    catch (std::exception const& error)
    {
        auto const text = file_io::path_text(root);
        throw std::runtime_error("Cannot read the private mounted-drive selection for " + text + ". " + error.what() +
            ". Restore the account state or select the intended directory explicitly with " +
            farming_next_command({"xchplot2", "plan", "--directory-only", "--", text}));
    }
}
inline std::optional<std::vector<std::filesystem::path>> remembered_farming_parent(std::filesystem::path const& root,
    farming_parent_detail::Selection const& selection, std::span<std::filesystem::path const> candidates, uint64_t memory_limit,
    std::span<std::filesystem::path const> alternate_candidates, bool existing_only)
{
    namespace fs = std::filesystem;
    auto const text = file_io::path_text(root);
    // A deliberately initialized job at the original parent takes precedence.
    // A job on a different directory mounted at the same path cannot claim it.
    using farming_parent_detail::Member;
    farming_parent_detail::Membership known;
    if (farm_metadata_detail::native_directory_identity(root) == selection.identity)
    {
        FarmingMetadataDirectory exact(root);
        if (exact.recorded && (farm_metadata_detail::present(exact.path / "grow-replot.review") ||
            farm_metadata_detail::present(exact.path / "grow-replot.plan") || farm_metadata_detail::present(exact.path / "grow-replot.plan.next") ||
            farming_parent_detail::inspect(exact, exact.directory_identity(), {}, memory_limit, known) != Member::absent)) return {};
    }
    std::map<fs::path, std::pair<Member, std::string>> inspected;
    std::string rejected;
    auto inspect = [&](std::span<fs::path const> paths)
    {
        for (auto const& path : paths)
        {
            auto [at, fresh] = inspected.try_emplace(path);
            if (!fresh) continue;
            try
            {
                FarmingMetadataDirectory metadata(file_io::resolved_path(path));
                if (!metadata.root_pin) continue;
                auto& [role, identity] = at->second;
                identity = metadata.directory_identity();
                role = farming_parent_detail::inspect(metadata, identity, selection.job, memory_limit, known);
            }
            catch (std::runtime_error const& error) { if (rejected.empty()) rejected = error.what(); }
        }
    };
    auto matching = [&](std::span<fs::path const> paths, Member role)
    {
        std::vector<fs::path> result;
        for (auto const& path : paths) if (inspected.at(path).first == role) result.push_back(path);
        return result;
    };
    // Select at least one authenticated policy. Its member list can also
    // bind an original native directory whose own policy replica is missing.
    inspect(candidates);
    auto matches = matching(candidates, Member::active);
    if (matches.empty())
    {
        inspect(alternate_candidates);
        matches = matching(alternate_candidates, Member::active);
        if (matches.empty()) matches = matching(candidates, Member::detached);
        if (matches.empty()) matches = matching(alternate_candidates, Member::detached);
    }
    if (!matches.empty())
    {
        for (auto const& path : candidates)
        {
            auto const& [role, identity] = inspected.at(path);
            if (role == Member::unclaimed && known.get(identity) != Member::absent) matches.push_back(path);
        }
        return matches;
    }
    // No drive-side revision exists yet. Only the complete, unchanged set of
    // unclaimed native directories can restart that first publication.
    if (selection.pending && !existing_only)
    {
        auto complete = [&](std::span<fs::path const> paths, bool omit_containers) -> std::optional<std::vector<fs::path>>
        {
            std::set<std::string> identities;
            std::vector<fs::path> originals;
            for (auto const& path : paths)
            {
                if (omit_containers && std::any_of(paths.begin(), paths.end(), [&](auto const& other) { return farming_mount_below(other, path); })) continue;
                auto const& [role, identity] = inspected.at(path);
                if (role == Member::unclaimed && identities.insert(identity).second) originals.push_back(path);
            }
            if (!originals.empty() && farming_parent_detail::member_digest(identities) == selection.members) return originals;
            return {};
        };
        if (auto unchanged = complete(candidates, false)) return unchanged;
        if (auto unchanged = complete(alternate_candidates, false)) return unchanged;
        // Positional inputs can contain both the container paths and the
        // actual mounted members below them. The admission digest decides.
        if (auto unchanged = complete(alternate_candidates, true)) return unchanged;
    }
    if (selection.pending && existing_only)
        throw std::runtime_error("No saved policy from the first mounted-drive selection is available for " + text +
            ". Reconnect the original drives and retry the original fill before inspecting or controlling this job");
    if (existing_only) throw std::runtime_error("No original mounted member of the saved farming job is available for " + text +
        ". Reconnect an original drive (previously " + selection.member + "), or select the job through an original member directory or its manifest" +
        (rejected.empty() ? "" : ". A candidate could not be read: " + rejected));
    throw std::runtime_error("No original mounted member of the saved farming job is available for " + text +
        (selection.pending ? ". Its first policy publication was interrupted" : "") +
        ". Reconnect an original drive (previously " + selection.member + ") and retry. To review a new set of mounted drives, run " +
        farming_next_command({"xchplot2", "plan", "--discover-drives", text}) + ". To use the parent directory itself, run " +
        farming_next_command({"xchplot2", "plan", "--directory-only", "--", text}) +
        (rejected.empty() ? "" : ". A candidate could not be read: " + rejected));
}

class FarmingParentBindings
{
    struct Entry
    {
        std::filesystem::path root, directory;
        std::optional<farming_parent_detail::Selection> previous;
        std::unique_ptr<stream_state::WorkLock> lock;
        bool refresh = false, staged = false;
    };
    std::vector<Entry> entries_;
    std::vector<std::pair<std::filesystem::path, std::string>> mounts_;
public:
    // Probe private writable storage before the first farm record is created.
    // Explicit discovery only updates an existing association.
    FarmingParentBindings(std::span<std::filesystem::path const> implicit, std::span<std::filesystem::path const> explicit_roots,
        uint64_t memory_limit, std::string_view selected_job, std::map<std::filesystem::path, std::string> const& implicit_mounts,
        std::map<std::filesystem::path, std::string> const& explicit_mounts)
    {
        namespace fs = std::filesystem;
        std::map<fs::path, bool> roots;
        for (auto const& path : implicit) roots[farming_mount_path(file_io::resolved_path(path))] = false;
        for (auto const& path : explicit_roots) roots[farming_mount_path(file_io::resolved_path(path))] = true;
        for (auto const& [root, refresh] : roots)
        {
            auto const text = file_io::path_text(root);
            try
            {
                auto directory = farming_parent_detail::record_directory(root, false);
                auto saved = farming_parent_detail::load(directory, root, memory_limit);
                if (refresh && !saved) continue;
                if (saved && !saved->pending && (!refresh || saved->job == selected_job))
                {
                    require(saved->job == selected_job, "the original mounted-drive selection changed. Preview the parent and retry");
                    continue;
                }
                if (directory.empty()) directory = farming_parent_detail::record_directory(root, true);
                auto lock = std::make_unique<stream_state::WorkLock>(directory);
                saved = farming_parent_detail::load(directory, root, memory_limit);
                require(refresh || !saved || saved->job == selected_job || (saved->pending && selected_job.empty()),
                    "another fill established a different mounted-drive selection. Preview the parent and retry");
                entries_.push_back({root, directory, std::move(saved), std::move(lock), refresh});
            }
            catch (std::exception const& error)
            {
                throw std::runtime_error("Cannot reserve private account state for mounted-drive selection at " + text + ". " +
                    error.what() + ". Check the account state permissions or another active fill and retry. "
                    "To select an individual drive explicitly, use xchplot2 plan --directory-only DRIVE");
            }
        }
        // Preserve the mounted name. On Windows its canonical scheduler
        // destination can instead be the drive letter of the mounted volume.
        for (auto const* observed : {&implicit_mounts, &explicit_mounts})
            for (auto const& [path, identity] : *observed)
                if (std::any_of(entries_.begin(), entries_.end(), [&](auto const& entry) { return farming_mount_below(path, entry.root); }))
                    mounts_.emplace_back(path, identity);
    }
    void stage(FarmingState const& state)
    {
        if (entries_.empty()) return;
        std::set<std::string> admitted;
        for (auto const& drive : state.directories) if (farming_member(drive)) admitted.insert(drive.directory_identity);
        auto const digest = farming_parent_detail::member_digest(admitted);
        for (auto& entry : entries_)
        {
            if (entry.previous && entry.previous->job == state.job_id)
            { entry.staged = entry.previous->pending; continue; }
            require(entry.refresh || !entry.previous || (entry.previous->pending && entry.previous->members == digest),
                "the complete original drive set is required to retry an interrupted mounted-drive selection");
            for (auto const& [path, identity] : mounts_)
            {
                if (!admitted.contains(identity) || !farming_mount_below(path, entry.root)) continue;
                require(farming_directory_identity(file_io::resolved_path(path)) == identity,
                    "selected mounted farm drive changed before its policy was recorded: " + file_io::path_text(path));
                std::ostringstream out;
                out << "ordinary-farming-parent-v2\n" << std::quoted(file_io::path_text(entry.root)) << ' ' <<
                    std::quoted(farm_metadata_detail::native_directory_identity(entry.root)) << ' ' << std::quoted(state.job_id) <<
                    ' ' << std::quoted(file_io::path_text(path)) << ' ' << std::quoted(digest) << '\n';
                auto const body = out.str();
                try
                {
                    stream_state::atomic_save(entry.directory / "selection.next", body + stream_state::digest(body) + '\n',
                        entry.previous && entry.previous->pending);
                    entry.staged = true;
                }
                catch (std::exception const& error)
                {
                    throw std::runtime_error("Cannot save the mounted-drive selection for " + file_io::path_text(entry.root) +
                        ". Check free space and permissions in " + file_io::path_text(entry.directory) + " and retry. "
                        "To preview this drive directly, run " + farming_next_command({"xchplot2", "plan", "--directory-only", "--",
                            file_io::path_text(path)}) + ". " + error.what());
                }
                break;
            }
        }
        grow_failpoint("farm-parent-selection-staged");
    }
    void publish()
    {
        for (auto const& entry : entries_) if (entry.staged)
        {
            auto const path = entry.directory / "selection";
            try
            {
                rename_farming_record(entry.directory / "selection.next", path, farm_metadata_detail::present(path, file_io::FileUse::ordinary));
                stream_state::sync_path(entry.directory, true);
            }
            catch (std::exception const& error)
            {
                throw std::runtime_error("The farming policy was saved. Check private account storage and resume with " +
                    farming_next_command({"xchplot2", "fill", "--", file_io::path_text(entry.root)}) + ". " + error.what());
            }
        }
        entries_.clear();
        mounts_.clear();
    }
};
} // namespace group_grow
