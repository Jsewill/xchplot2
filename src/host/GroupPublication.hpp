// The requested name stays stable in checkpoints. Private construction and
// publication share its filesystem and never copy the plot payload.
#pragma once
#include "host/GroupFarmMetadata.hpp"
#include <map>
#include <stdexcept>
#include <utility>

namespace group_grow::publication
{
namespace fs = std::filesystem;
inline void require(bool value, std::string const& message)
{ if (!value) throw std::runtime_error(message); }

// Manifest preflight also runs before new output directories exist. Their
// nearest existing parent supplies the volume's native component limit.
inline size_t component_limit(fs::path directory)
{
    directory = file_io::absolute_path(directory.empty() ? fs::path(".") : directory);
    for (;; directory = directory.parent_path())
    {
#ifdef _WIN32
        HANDLE handle = ::CreateFileW(pos2gpu::private_storage_path(directory, true).c_str(), FILE_READ_ATTRIBUTES,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
        if (handle != INVALID_HANDLE_VALUE)
        {
            DWORD limit = 0;
            bool const ok = ::GetVolumeInformationByHandleW(handle, nullptr, 0, nullptr, &limit, nullptr, nullptr, 0);
            ::CloseHandle(handle);
            require(ok && limit, "cannot determine output filename limit");
            return limit;
        }
        file_io::failed();
#else
        errno = 0;
        long const limit = ::pathconf(directory.c_str(), _PC_NAME_MAX);
        if (limit > 0) return size_t(limit);
        if (limit == -1 && !errno) return SIZE_MAX;
#endif
        require(errno == ENOENT && directory != directory.parent_path(), "cannot determine output filename limit");
    }
}

struct UnreadableLegacyWork : std::runtime_error { using std::runtime_error::runtime_error; };
inline fs::path work_directory(fs::path const& target)
{
    auto const legacy = target.parent_path() / farm_metadata_detail::group_work_directory / target.filename();
    file_io::Stat value{};
    if (!file_io::inspect_link(legacy, &value, file_io::FileUse::ordinary)) return legacy;
    if (errno == EACCES) throw UnreadableLegacyWork("cannot rule out an older private group checkpoint for " +
        file_io::path_text(target) + ". Ask its owner to inspect " + file_io::path_text(legacy.parent_path()));
    require(errno == ENOENT, "cannot rule out an older private group checkpoint for " + file_io::path_text(target) +
        ". Ask its owner to inspect " + file_io::path_text(legacy.parent_path()));
    return target.parent_path() / farm_metadata_detail::group_index_name() / target.filename();
}

inline fs::path destination_path(fs::path const& target)
{
    auto const name = file_io::normalized_absolute(target);
    return file_io::resolved_path(name.parent_path()) / name.filename();
}

// Compare an existing directory entry without following a final symlink.
// The parent and the native entry together bind a name to this destination.
inline bool same_entry(fs::path const& left, fs::path const& right)
{
    if (left == right) return true;
    file_io::Stat a{}, b{};
    return !file_io::inspect_link(left, &a) && !file_io::inspect_link(right, &b) &&
        file_io::same_file(a, b) && (file_io::is_directory(a.st_mode) ||
            (file_io::is_regular(a.st_mode) && a.st_nlink == 1));
}

inline bool traditional_sibling(fs::path const& target, std::string_view suffix)
{
    auto const parent = target.parent_path();
    return target.filename().native().size() + suffix.size() <= component_limit(parent) &&
        !farm_metadata_detail::casefold_directory(parent);
}

inline std::optional<farm::inventory_detail::RootHandle> private_child(farm::inventory_detail::RootHandle const& owner,
    fs::path const& name, bool create, bool* created = nullptr)
{
    using namespace farm_metadata_detail;
    auto const path = owner.path / name;
    if (create) {
        bool const made = create_directory(owner, file_io::path_text(name));
        if (created) *created = made;
    }
    else if (!present(path)) return {};
    farm::inventory_detail::RootHandle result(pos2gpu::private_storage_path(path, true));
    private_directory(owner, result);
    return result;
}

// Only the index of requested names is public. Each account controls its own
// index, and every target and its contents retain the original private access.
inline farm::inventory_detail::RootHandle open_index(farm::inventory_detail::RootHandle const& destination, bool create)
{
    auto const name = farm_metadata_detail::group_index_name();
    auto const path = pos2gpu::private_storage_path(destination.path / name, true);
    auto const parent = farm::inventory_detail::stat(destination.handle);
#ifndef _WIN32
    // Some mounts enforce one owner and permission mask for every directory.
    // A private index is sufficient when its destination is itself private.
    bool const private_destination = parent.st_uid == ::geteuid() && !(parent.st_mode & 0077);
#endif
    if (create && !farm_metadata_detail::present(path)) {
#ifdef _WIN32
        pos2gpu::PrivateFileSecurity security(true);
        require(::CreateDirectoryW(path.c_str(), &security.attributes) || ::GetLastError() == ERROR_ALREADY_EXISTS,
            "cannot create group filename index");
#else
        // The caller's umask may remove search permission. Publish only a
        // completely initialized index so concurrent readers can look up names.
        auto pattern = file_io::path_text(destination.path / (std::string(farm_metadata_detail::group_index_staging_prefix) + "XXXXXX"));
        require(::mkdtemp(pattern.data()), "cannot create group filename index");
        farm::inventory_detail::RootHandle staged(pattern);
        auto const held = farm::inventory_detail::stat(staged.handle);
        auto discard = [&] {
            file_io::Stat current{};
            return !file_io::inspect_link(pattern, &current) && file_io::same_file(held, current) &&
                !file_io::remove_directory(pattern);
        };
        try {
            farm_metadata_detail::private_directory(destination, staged);
            if (::fchmod(staged.handle.fd, 0755))
                require(private_destination && (errno == EPERM || errno == EOPNOTSUPP), "cannot make group filename index searchable");
            require(!file_io::flush(staged.handle.fd), "cannot sync group filename index");
            if (file_io::rename_file(fs::path(pattern), path, false)) {
                require(errno == EEXIST, "cannot publish group filename index");
                require(discard(), "cannot remove unused group filename index");
            }
        } catch (...) { (void)discard(); throw; }
#endif
    }
    farm::inventory_detail::RootHandle index(path);
    auto const held = farm::inventory_detail::stat(index.handle);
    require(held.st_dev == parent.st_dev,
        "group filename index must remain on its destination filesystem");
#ifdef _WIN32
    pos2gpu::validate_private_file_handle(file_io::handle(index.handle.fd), true, true);
#else
    require(held.st_uid == ::geteuid() && ((held.st_mode & 0777) == 0755 ||
        (private_destination && (held.st_mode & 0777) == 0700)),
        "group filename index must be owned by this user and searchable in a shared destination");
#endif
    if (create) require(!file_io::flush(destination.handle.fd), "cannot sync group filename index");
    return index;
}

// Manifest name comparison can share one discovery pass per destination.
// Creating a claim and opening a writer always recheck the live directory.
using ManifestIndexes = std::map<fs::path, std::vector<fs::path>>;
inline void check_other_indexes(fs::path const& target, fs::path const& selected, ManifestIndexes* manifest = nullptr)
{
    auto const parent = target.has_parent_path() ? target.parent_path() : fs::path(".");
    if (!farm_metadata_detail::present(parent, file_io::FileUse::ordinary)) return;
    auto check = [&](fs::path const& index) {
        if (same_entry(index, selected)) return;
        auto const key = index / target.filename();
        file_io::Stat info{};
        require(file_io::inspect_link(key, &info, file_io::FileUse::ordinary) && errno == ENOENT,
            "another group workspace may own this output: " + file_io::path_text(key));
    };
    auto list = [&](auto&& visit) {
        pos2gpu::for_each_private_entry(parent, [&](fs::path const& name) {
            auto const index = parent / name;
            if (farm_metadata_detail::group_work_kind(index, true) == farm_metadata_detail::GroupWork::index) visit(index);
        });
    };
    if (!manifest) { list(check); return; }
    auto [at, fresh] = manifest->try_emplace(parent);
    if (fresh) list([&](fs::path const& index) { at->second.push_back(index); });
    for (auto const& index : at->second) check(index);
}

// Open each private component without following links. Use the original
// filename as a directory key so aliases follow the destination filesystem's
// own lookup rules even when the final file is absent.
inline std::optional<farm::inventory_detail::RootHandle> pin_work_directory(fs::path const& target, bool create,
    ManifestIndexes* manifest = nullptr)
{
    using namespace farm_metadata_detail;
    auto const work = work_directory(target);
    check_other_indexes(target, work.parent_path(), create ? nullptr : manifest);
    if (!create && !present(work, file_io::FileUse::ordinary)) return {};
    auto parent = target.parent_path();
    if (parent.empty()) parent = ".";
    farm::inventory_detail::RootHandle destination(pos2gpu::private_storage_path(file_io::resolved_path(parent), true));
    if (work.parent_path().filename() == group_work_directory) {
        // Continue a saved operation in its original private layout.
        auto root = private_child(destination, group_work_directory, false);
        require(root.has_value(), "older group workspace disappeared");
        return private_child(*root, target.filename(), false);
    }
    auto index = open_index(destination, create);
    bool made = false;
    auto key = private_child(index, target.filename(), create, &made);
    if (create) try {
        // Publish our name before checking again. Two accounts racing on
        // the same native name cannot both pass this second inspection.
        check_other_indexes(target, work.parent_path());
    } catch (...) {
        if (made) {
            auto const held = farm::inventory_detail::stat(key->handle);
            key.reset(); // Release the Windows no-delete pins before removal.
            file_io::Stat current{};
            if (!file_io::inspect_link(work, &current) && file_io::same_file(held, current) &&
                !file_io::remove_directory(work))
                require(!file_io::flush(index.handle.fd), "cannot sync withdrawn group filename claim");
        }
        throw;
    }
    return key;
}

inline bool remove_empty_directory(fs::path const& path)
{
    if (!file_io::remove_directory(path)) return true;
    require(errno == ENOTEMPTY || errno == EEXIST || errno == ENOENT,
        "cannot release group filename claim: " + file_io::path_text(path));
    return false;
}

// Withdraw only an empty, owner-validated claim. A live external checkpoint,
// a retained receipt or a newly opened partial keeps the native name reserved.
inline void release_empty_key(std::optional<farm::inventory_detail::RootHandle>& pin, file_io::Stat const& held)
{
    auto const path = pin->path;
    auto const root = path.parent_path();
    bool const legacy = root.filename() == farm_metadata_detail::group_work_directory;
    if (legacy && remove_empty_directory(path / "retired"))
        file_io::sync_directory(path, "group retirement directory");
    pin.reset(); // Release the Windows no-delete pins before removal.
    file_io::Stat current{};
    if (file_io::inspect_link(path, &current) && errno == ENOENT) return;
    require(file_io::same_file(held, current), "group filename claim changed before cleanup");
    if (remove_empty_directory(path)) file_io::sync_directory(root, "group filename index");
}

inline void sync_private_parent(fs::path const& target, ManifestIndexes* manifest = nullptr)
{
    if (traditional_sibling(target, ".partial")) return;
    if (auto pin = pin_work_directory(target, false, manifest))
    {
        auto const held = farm::inventory_detail::stat(pin->handle);
        file_io::sync_and_close(std::exchange(pin->handle.fd, -1), pin->path, "private group publication directory");
        file_io::Stat current{};
        require(!file_io::inspect_link(pin->path, &current) && file_io::same_file(held, current),
            "private group publication directory changed: " + file_io::path_text(pin->path));
        if (!file_io::inspect_link(target, &current) && file_io::is_regular(current.st_mode)) {
            file_io::sync_directory(target.has_parent_path() ? target.parent_path() : fs::path("."), "group publication directory");
            release_empty_key(pin, held);
        }
    }
}

// ASCII characters retain their order under Unicode decomposition and case
// folding. A literal ASCII mismatch at either end, or an ASCII subsequence
// that cannot fit an all-ASCII name, rules out an unrelated legacy file.
inline bool possible_case_alias(std::string_view a, std::string_view b)
{
    auto fold = [](unsigned char c) { return c >= 'A' && c <= 'Z' ? c + ('a' - 'A') : int(c); };
    auto ascii = [](unsigned char c) { return c < 128; };
    while (!a.empty() && !b.empty() && ascii(a.front()) && ascii(b.front()))
    {
        if (fold(a.front()) != fold(b.front())) return false;
        a.remove_prefix(1); b.remove_prefix(1);
    }
    while (!a.empty() && !b.empty() && ascii(a.back()) && ascii(b.back()))
    {
        if (fold(a.back()) != fold(b.back())) return false;
        a.remove_suffix(1); b.remove_suffix(1);
    }
    if (!std::all_of(b.begin(), b.end(), ascii)) std::swap(a, b);
    if (!std::all_of(b.begin(), b.end(), ascii)) return true;
    for (unsigned char c : a) if (ascii(c))
    {
        auto at = std::find_if(b.begin(), b.end(), [&](unsigned char d) { return fold(c) == fold(d); });
        if (at == b.end()) return false;
        b.remove_prefix(size_t(at - b.begin()) + 1);
    }
    return !a.empty() || b.empty();
}
inline std::optional<std::string> existing_sibling(fs::path const& target, std::string_view suffix,
    std::string_view private_name, file_io::Stat& info, file_io::FileUse use = file_io::FileUse::group,
    ManifestIndexes* manifest = nullptr)
{
    auto ordinary = file_io::path_text(target) + std::string(suffix);
    int old = file_io::inspect_link(ordinary, &info, use);
    auto const old_error = old ? errno : 0;
    bool too_long = old_error == ENAMETOOLONG;
#ifdef _WIN32
    // NTFS may report file-not-found or invalid-name for this lookup.
    if (old && target.filename().native().size() + suffix.size() > 255) too_long = true;
#endif
    require(!old || old_error == ENOENT || too_long, "cannot inspect group working file: " + ordinary);
    // A short sibling on a case-sensitive directory never uses the private
    // namespace, which can belong to another user in a shared destination.
    if (!too_long && traditional_sibling(target, suffix))
        return old ? std::nullopt : std::optional(ordinary);
    auto const key = pin_work_directory(target, false, manifest);
#ifdef __linux__
    // A different spelling on a case-folded volume may exceed NAME_MAX
    // even though a traditional checkpoint of the original spelling fits.
    // Its filename was never recorded in a native key by the old writer.
    if (too_long && farm_metadata_detail::casefold_directory(target.parent_path()))
    {
        auto const parent = target.has_parent_path() ? target.parent_path() : fs::path(".");
        auto const alias = ordinary;
        std::string ambiguous;
        pos2gpu::for_each_private_entry(parent, [&](fs::path const& name) {
            if (!old) return;
            auto const entry = file_io::path_text(name);
            if (!entry.ends_with(suffix)) return;
            auto const stem = entry.substr(0, entry.size() - suffix.size());
            if (!possible_case_alias(file_io::path_text(target.filename()), stem)) return;
            auto const candidate = parent / name;
            if (key)
            {
                // The private target directory gives both spellings a native
                // name to compare, even while the final output is hidden.
                file_io::Stat other{};
                if (file_io::inspect_link(key->path.parent_path() / file_io::native_path(stem), &other)) {
                    require(errno == ENOENT, "cannot inspect private group filename binding");
                    return;
                }
                if (!file_io::same_file(farm::inventory_detail::stat(key->handle), other)) return;
            }
            else
            {
                // Pin the existing spelling before asking the filesystem if
                // it can resolve the alternate spelling to the same entry.
                farm::inventory_detail::Handle saved(::open(candidate.c_str(), O_PATH | O_CLOEXEC | O_NOFOLLOW));
                file_io::Stat held{}, named{};
                require(saved.fd >= 0 && !file_io::inspect_fd(saved.fd, &held), "cannot inspect older group checkpoint");
                if (file_io::inspect_link(alias, &named) || !file_io::same_file(held, named)) {
                    ambiguous = entry;
                    return;
                }
            }
            require(!file_io::inspect_link(candidate, &info, use), "older group checkpoint changed during lookup");
            old = 0;
            ordinary = file_io::path_text(candidate);
        });
        require(!old || ambiguous.empty(),
            "use the original filename to resume a possible older group checkpoint on this case-folded filesystem: " + ambiguous);
    }
#endif
    if (!key) return old ? std::nullopt : std::optional(ordinary);
    auto const work = work_directory(target) / private_name;
    file_io::Stat nested{};
    if (!file_io::inspect_link(work, &nested, use))
    {
        require(old,
            "conflicting group working files; preserve both and resolve the conflict before resuming");
        info = nested;
        return file_io::path_text(work);
    }
    require(errno == ENOENT || errno == ENOTDIR, "cannot inspect private group output: " + file_io::path_text(work));
    if (!old) return ordinary;
    return {};
}

inline std::string sibling(fs::path const& target, std::string_view suffix, std::string_view private_name,
    bool create = false, file_io::FileUse use = file_io::FileUse::group, ManifestIndexes* manifest = nullptr)
{
    file_io::Stat info{};
    if (auto found = existing_sibling(target, suffix, private_name, info, use, create ? nullptr : manifest)) return *found;
    if (traditional_sibling(target, suffix))
        return file_io::path_text(target) + std::string(suffix);
    if (create) (void)pin_work_directory(target, true);
    return file_io::path_text(work_directory(target) / private_name);
}
// An ordinary manifest can reserve the public names of an already visible
// file before determining whether its contents qualify for read-only resume.
// Its private paths are reserved namespaces. Every row that needs a writer
// must still rule out a hidden legacy checkpoint before plotting.
inline std::string reserved_sibling(fs::path const& target, std::string_view suffix, std::string_view private_name,
    file_io::FileUse use, ManifestIndexes& manifest)
{
    try { return sibling(target, suffix, private_name, false, use, &manifest); }
    catch (UnreadableLegacyWork const&) {
        file_io::Stat info{};
        if (use != file_io::FileUse::ordinary || file_io::inspect_link(target, &info, use) ||
            !file_io::is_regular(info.st_mode)) throw;
        check_other_indexes(target, target.parent_path() / farm_metadata_detail::group_work_directory, &manifest);
        return file_io::path_text(target) + std::string(suffix);
    }
}
template<class Path> std::string partial(Path const& value, bool create = false)
{ return sibling(file_io::native_path(value), ".partial", "group.partial", create); }
template<class Path> std::string external(Path const& value, bool create = false)
{ return sibling(file_io::native_path(value), ".external", "external", create); }
inline constexpr std::string_view retired_suffix = ".external.retired-";
inline std::string retired(fs::path const& target, std::string const& token, bool create = false)
{
    require(replot_digest(token), "invalid external retirement token");
    size_t const limit = component_limit(target.parent_path());
    // Keep the entire ownership token even on a volume with short names.
    fs::path relative = "retired";
    for (size_t offset = 0; offset < token.size(); offset += limit)
        relative /= token.substr(offset, limit);
    auto const suffix = std::string(retired_suffix) + token;
    file_io::Stat info{};
    auto found = existing_sibling(target, suffix, file_io::path_text(relative), info);
    if (traditional_sibling(target, suffix)) return found ? *found : file_io::path_text(target) + suffix;
    auto const nested = work_directory(target) / relative;
    if (found && file_io::native_path(*found) != nested) return *found;
    if (!found && !create) return file_io::path_text(nested);
    auto pin = pin_work_directory(target, create);
    for (auto const& name : relative.parent_path()) {
        if (!pin) break;
        pin = private_child(*pin, name, create);
    }
    require(!found || pin.has_value(), "private retirement directory changed during lookup");
    return file_io::path_text(nested);
}
inline bool retired_holder(fs::path const& target, fs::path const& holder)
{
    std::string token;
    if (same_entry(file_io::resolved_path(holder.parent_path()), file_io::resolved_path(target.parent_path())))
    {
        auto const name = file_io::path_text(holder.filename());
        auto const suffix = name.rfind(retired_suffix);
        if (suffix == name.npos) return false;
        token = name.substr(suffix + retired_suffix.size());
    }
    else
    {
        auto parent = holder;
        while (parent.has_filename() && token.size() < 64) {
            token = file_io::path_text(parent.filename()) + token;
            parent = parent.parent_path();
        }
        if (!same_entry(work_directory(target) / "retired", parent)) return false;
    }
    return replot_digest(token) && same_entry(file_io::native_path(retired(target, token)), holder);
}

// Present the same logical group names to rollover, migration, and external
// recovery scans. Only their data/metadata I/O uses the physical pathname.
template<class Select, class Visit> void for_each_entry(fs::path const& directory, Select select, Visit visit,
    fs::path const& single = {}, bool include_others = false)
{
    pos2gpu::for_each_private_entry(directory, [&](fs::path const& name) {
        auto const entry = directory / name;
        auto const kind = farm_metadata_detail::group_work_kind(entry, true);
        if (kind == farm_metadata_detail::GroupWork::staging || kind == farm_metadata_detail::GroupWork::retirement) return;
        if (kind != farm_metadata_detail::GroupWork::index) { visit(entry, entry); return; }
        auto scan = [&](fs::path const& key) {
            auto const target = directory / key;
            if ((single.empty() || !same_entry(entry / key, entry / single.filename())) && !select(target)) return;
            if (auto pin = pin_work_directory(target, false))
            {
                require(same_entry(pin->path.parent_path(), entry), "conflicting private group workspace");
                pos2gpu::for_each_private_entry(pin->path, [&](fs::path const& child) {
                    auto const part = file_io::path_text(child);
                    auto logical = target;
                    if (part == "group.partial") logical += ".partial";
                    else if (part == "external") logical += ".external";
                    else if (part == "retired")
                    {
                        auto collect = [&](auto&& self, farm::inventory_detail::RootHandle const& owner, fs::path const& physical, std::string const& prefix) -> void {
                            pos2gpu::for_each_private_entry(owner.path, [&](fs::path const& segment) {
                                auto const bytes = file_io::path_text(segment), token = prefix + bytes;
                                require(token.size() <= 64 && bytes.find_first_not_of("0123456789abcdef") == bytes.npos,
                                    "unrecognized external retirement token in private group working directory");
                                auto const next = physical / segment;
                                if (token.size() == 64) visit(file_io::native_path(file_io::path_text(target) + std::string(retired_suffix) + token), next);
                                else if (auto child_pin = private_child(owner, segment, false)) self(self, *child_pin, next, token);
                            });
                        };
                        if (auto retired_pin = private_child(*pin, child, false)) collect(collect, *retired_pin, entry / key / child, {});
                        return;
                    }
                    else throw std::runtime_error("unrecognized file in private group working directory");
                    visit(logical, entry / key / child);
                });
            }
        };
        if (!single.empty() && !include_others) {
            // A short bytewise target cannot have any private working entry.
            // Otherwise ask the filesystem about this exact name, including
            // aliases, without opening another user's workspace.
            if (traditional_sibling(single, std::string(retired_suffix) + std::string(64, '0'))) return;
            if (farm_metadata_detail::present(entry / single.filename(), file_io::FileUse::ordinary)) scan(single.filename());
            return;
        }
        farm::inventory_detail::RootHandle root(pos2gpu::private_storage_path(file_io::resolved_path(directory), true));
        farm::inventory_detail::RootHandle index(pos2gpu::private_storage_path(root.path / name, true));
        if (same_entry(entry, directory / farm_metadata_detail::group_work_directory))
            farm_metadata_detail::private_directory(root, index);
        pos2gpu::for_each_private_entry(index.path, scan);
    });
}

template<class Path> std::string path(Path const& value)
{
    auto const& target = file_io::native_path(value);
    auto const name = file_io::path_text(target);
    file_io::Stat staged{}, final{};
    auto const private_name = existing_sibling(target, ".partial", "group.partial", staged);
    if (!private_name) return name;
    require(file_io::inspect_link(name, &final) && errno == ENOENT,
        "both the group output and its .partial file exist; preserve both and resolve the conflict before resuming");
    return *private_name;
}
template<class Path> bool pending(Path const& value)
{ return path(value) != file_io::path_text(file_io::native_path(value)); }
template<class Path> bool exists(Path const& value)
{
    file_io::Stat info{};
    int const status = file_io::inspect_link(path(value), &info);
    require(!status || errno == ENOENT, "cannot inspect group output");
    return !status;
}

// Keep the syscall-style error contract for cleanup paths, including destructors.
template<class Path> int inspect(Path const& value, file_io::Stat* out) noexcept
{
    try { return file_io::inspect_link(path(value), out); }
    catch (...) { errno = EINVAL; return -1; }
}
template<class Path> int remove(Path const& value) noexcept
{
    try {
        auto const& target = file_io::native_path(value);
        auto const name = file_io::native_path(path(value));
        if (file_io::unlink_file(name)) return -1;
        if (name.parent_path() != target.parent_path()) {
            if (auto pin = pin_work_directory(target, false)) {
                require(!file_io::flush(pin->handle.fd), "cannot sync discarded private group output");
                release_empty_key(pin, farm::inventory_detail::stat(pin->handle));
            }
        }
        return 0;
    }
    catch (...) { errno = EINVAL; return -1; }
}
template<class Path> int open(Path const& value, int flags, bool private_output = false, unsigned mode = 0600)
{
    auto name = path(value);
    if (private_output && (flags & file_io::create))
    {
        file_io::Stat info{};
        if (!file_io::inspect_link(name, &info)) { errno = EEXIST; return -1; }
        if (errno != ENOENT) return -1;
        name = partial(value, true);
    }
    return file_io::open_file(name, flags, mode);
}

inline void rename(std::string const& from, std::string const& to)
{
    // The construction owner retains its exclusive file lock across this
    // operation. A no-replace rename rejects a competing destination name.
    file_io::Stat before{}, after{};
    require(!file_io::inspect_link(from, &before) && file_io::is_regular(before.st_mode) && before.st_nlink == 1,
        "group publication requires its exclusively owned regular file");
    auto parent_of = [](std::string const& name) {
        auto path = file_io::native_path(name).parent_path();
        return path.empty() ? fs::path(".") : path;
    };
    auto pin = [](fs::path const& path) {
        int const fd = file_io::open_file(path, file_io::read_only | file_io::directory | file_io::no_follow | file_io::close_on_exec);
        if (fd < 0) throw fs::filesystem_error("open group publication directory", path, {errno, std::generic_category()});
        return farm::inventory_detail::Handle(fd);
    };
    auto check = [](file_io::Stat const& held, fs::path const& path) {
        file_io::Stat current{};
        require(!file_io::inspect_link(path, &current) && file_io::same_file(held, current),
            "group publication directory changed: " + file_io::path_text(path));
    };
    auto const source = parent_of(from), destination = parent_of(to);
    auto source_pin = pin(source);
    farm::inventory_detail::Handle destination_pin;
    if (destination != source) destination_pin = pin(destination);
    auto const source_id = farm::inventory_detail::stat(source_pin);
    auto const destination_id = destination_pin.fd < 0 ? source_id : farm::inventory_detail::stat(destination_pin);
    check(source_id, source);
    if (destination_pin.fd >= 0) check(destination_id, destination);
    if (file_io::rename_file(from, to, false)) {
        int const error = errno;
        throw fs::filesystem_error("rename group output without replacing an occupied path",
            file_io::native_path(from), file_io::native_path(to), {error, std::generic_category()});
    }
    if (destination_pin.fd >= 0)
        file_io::sync_and_close(std::exchange(destination_pin.fd, -1), destination, "group publication directory");
    file_io::sync_and_close(std::exchange(source_pin.fd, -1), source, "group publication directory");
    check(source_id, source);
    if (source != destination) check(destination_id, destination);
    require(!file_io::inspect_link(to, &after) && file_io::is_regular(after.st_mode) && after.st_nlink == 1 &&
        file_io::same_file(before, after) && before.st_size == after.st_size &&
        before.st_mtim.tv_sec == after.st_mtim.tv_sec && before.st_mtim.tv_nsec == after.st_mtim.tv_nsec,
        "group output changed during publication: " + to);
}
template<class Path> void hide(Path const& value)
{
    auto const target = destination_path(file_io::native_path(value));
    if (pending(target)) return;
    rename(file_io::path_text(target), partial(target, true));
}
template<class Path> void publish(Path const& value)
{
    auto const target = destination_path(file_io::native_path(value));
    if (!pending(target)) return;
    auto const from = partial(target);
    rename(from, file_io::path_text(target));
    if (!traditional_sibling(target, std::string(retired_suffix) + std::string(64, '0')))
        if (auto pin = pin_work_directory(target, false)) release_empty_key(pin, farm::inventory_detail::stat(pin->handle));
}
} // namespace group_grow::publication
