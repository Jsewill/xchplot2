// Destination bookkeeping has one private namespace. Fixed legacy records
// retain their original location; discovery never creates or moves anything.
#pragma once
#include "host/GroupMounts.hpp"
#include "host/GroupMergerfsFile.hpp"
#include "host/PlotOutputTemp.hpp"
#include "host/Random.hpp"
#include "host/WindowsFile.hpp"
#include <atomic>
#include <charconv>
#include <iomanip>
#include <memory>
#include <optional>
#include <span>
#include <sstream>

namespace pos2gpu { struct BatchEntry; }

namespace group_grow
{
namespace farm_metadata_detail
{
namespace fs = std::filesystem;
using farm::inventory_detail::require;
inline bool present(fs::path const& path, file_io::FileUse use = file_io::FileUse::group)
{
    file_io::Stat info{};
    if (!file_io::inspect_link(path, &info, use)) return true;
    if (errno != ENOENT) throw fs::filesystem_error("cannot inspect farming metadata", path, {errno, std::generic_category()});
    return false;
}
inline bool records(fs::path const& directory, file_io::FileUse use = file_io::FileUse::group)
{
    bool found = false;
    for (auto const* name : {"grow-farm.plan", "grow-farm.plan.next", "grow-replot.plan", "grow-replot.plan.next", "grow-replot.review"})
        found = present(directory / name, use) || found;
    return found;
}
inline void private_directory(farm::inventory_detail::RootHandle const& parent,
    farm::inventory_detail::RootHandle const& directory)
{
    auto const root = farm::inventory_detail::stat(parent.handle), value = farm::inventory_detail::stat(directory.handle);
    require(value.st_dev == root.st_dev, "farming metadata directory must remain on its destination filesystem");
#ifdef _WIN32
    pos2gpu::validate_private_file_handle(file_io::handle(directory.handle.fd), true);
#else
    require(value.st_uid == ::geteuid() && (value.st_mode & 0777) == 0700,
        "Private job directory " + file_io::path_text(directory.path) +
        " must belong to this account with owner-only permissions (0700). Resume as the account that created the job");
#endif
}
// A fallback record stays in the current account's state directory. Keep the
// lookup read-only for resume/status, and validate every created private child.
inline fs::path account_state_base()
{
    fs::path base;
#ifdef _WIN32
    if (auto const* local = ::_wgetenv(L"LOCALAPPDATA"); local && *local) base = local;
#else
    if (auto const* state = std::getenv("XDG_STATE_HOME"); state && *state) base = state;
    if (!base.is_absolute())
        if (auto const* home = std::getenv("HOME"); home && *home) base = fs::path(home) / ".local" / "state";
#endif
    return base.is_absolute() ? base / "xchplot2" : fs::path{};
}
inline fs::path account_state_directory(fs::path const& relative, bool create)
{
    auto root = account_state_base();
    if (root.empty()) {
        if (!create) return {};
#ifdef _WIN32
        throw std::runtime_error("Cannot locate private job records. Run under an account with a local profile and LOCALAPPDATA set");
#else
        throw std::runtime_error("Cannot locate private job records. Set HOME or XDG_STATE_HOME to an absolute directory owned by this account");
#endif
    }
    if (!present(root, file_io::FileUse::ordinary)) {
        if (!create) return {};
        std::vector<fs::path> missing;
        for (auto current = root; !present(current, file_io::FileUse::ordinary);) {
            auto parent = pos2gpu::storage_parent_path(current);
            require(parent != current, "cannot locate parent of private account state");
            missing.push_back(current);
            current = std::move(parent);
        }
        for (auto entry = missing.rbegin(); entry != missing.rend(); ++entry) {
            if (!file_io::make_directory(*entry, 0700))
                file_io::sync_directory(entry->parent_path(), "private account state", file_io::no_follow, nullptr, file_io::FileUse::ordinary);
            else if (errno != EEXIST) throw fs::filesystem_error("create private account state", *entry, {errno, std::generic_category()});
        }
    }
#ifndef _WIN32
    // The application directory can already contain readable, nonsecret state.
    // Its owner must still control the names of private child directories.
    farm::inventory_detail::RootHandle app(root);
    auto const owner = farm::inventory_detail::stat(app.handle);
    require(owner.st_uid == ::geteuid() && !(owner.st_mode & 0022),
        "private plotting state needs an account-owned directory writable only by its owner. Check " + file_io::path_text(root) +
        " or choose a private XDG_STATE_HOME");
#endif
    for (auto const& part : relative) {
        root /= part;
        if (create) {
            if (!file_io::make_directory(root, 0700))
                file_io::sync_directory(root.parent_path(), "private account state", file_io::no_follow, nullptr, file_io::FileUse::ordinary);
            else if (errno != EEXIST) throw fs::filesystem_error("create private account state", root, {errno, std::generic_category()});
        } else if (!present(root, file_io::FileUse::ordinary)) return {};
#ifdef _WIN32
        ::CloseHandle(pos2gpu::open_private_directory(root));
#else
        farm::inventory_detail::RootHandle pin(root);
        auto const held = farm::inventory_detail::stat(pin.handle);
        require(held.st_uid == ::geteuid() && (held.st_mode & 0777) == 0700,
            "Private job records at " + file_io::path_text(root) + " need an owner-only directory (0700) belonging to this account");
#endif
    }
    return root;
}

inline void same_directory(farm::inventory_detail::RootHandle const& saved)
{
    farm::inventory_detail::RootHandle current(saved.path);
    auto const before = farm::inventory_detail::stat(saved.handle), after = farm::inventory_detail::stat(current.handle);
    require(file_io::same_file(before, after),
        "farming metadata directory changed during the operation");
}
inline bool create_directory(farm::inventory_detail::RootHandle const& root, std::string const& name)
{
    bool created;
#ifdef _WIN32
    try { pos2gpu::create_private_directory(root.path / file_io::native_path(name)); created = true; }
    catch (std::system_error const& error)
    {
        if (error.code().value() != ERROR_ALREADY_EXISTS)
            throw fs::filesystem_error("cannot create the private job directory", root.path / file_io::native_path(name), error.code());
        created = false;
    }
#else
    created = !::mkdirat(root.handle.fd, name.c_str(), 0700);
    if (!created && errno != EEXIST) {
        int const error = errno;
        throw fs::filesystem_error("cannot create the private job directory", root.path / name, {error, std::generic_category()});
    }
#endif
    require(!file_io::flush(root.handle.fd), "cannot sync private farming metadata directory");
    return created;
}
inline uint64_t path_memory(fs::path const& path)
{
    require(path.native().capacity() <= (UINT64_MAX / 4 - sizeof(fs::path)) / sizeof(fs::path::value_type),
        "farming metadata path memory overflow");
    return 4 * (sizeof(fs::path) + path.native().capacity() * sizeof(fs::path::value_type));
}
inline uint64_t handle_memory(fs::path const& path)
{
    uint64_t bytes = sizeof(farm::inventory_detail::RootHandle) + path_memory(path);
#ifdef _WIN32
    // RootHandle retains every no-follow ancestor; vector growth is bounded
    // by twice the number of path components.
    bytes += 2 * (size_t(std::distance(path.begin(), path.end())) + 1) * sizeof(farm::inventory_detail::Handle);
#endif
    return bytes;
}
inline constexpr char group_work_directory[] = ".xchplot2-work";
inline constexpr std::string_view group_index_prefix = ".xchplot2-work-";
inline constexpr std::string_view group_index_staging_prefix = ".xchplot2-index-";
inline constexpr std::string_view replot_retirement_prefix = ".xchplot2-retire-";
inline constexpr std::string_view legacy_replot_prefix = ".xchplot2-replot-";
inline std::string group_index_name()
{
#ifdef _WIN32
    static std::string const name = [] {
        pos2gpu::PrivateFileSecurity security;
        std::wstring_view const sid(security.sid_text);
        return std::string(group_index_prefix) + std::string(sid.begin(), sid.end());
    }();
    return name;
#else
    return std::string(group_index_prefix) + std::to_string(::geteuid());
#endif
}
inline bool reserved_component(fs::path const& component)
{
#ifdef _WIN32
    auto const& value = component.native(); constexpr std::wstring_view name = L".xchplot2";
    return ::CompareStringOrdinal(value.data(), int(value.size()), name.data(), int(name.size()), TRUE) == CSTR_EQUAL;
#else
    return component == ".xchplot2";
#endif
}
inline std::optional<bool> casefold_directory_flag(fs::path const& directory)
{
#ifdef __linux__
    auto parent = directory.empty() ? fs::path(".") : directory;
    int fd;
    while ((fd = ::open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC)) < 0) {
        if (errno != ENOENT || parent == parent.root_path() || parent == ".") return {};
        parent = parent.has_parent_path() ? parent.parent_path() : fs::path(".");
    }
    struct statfs mount{};
    if (!::fstatfs(fd, &mount) && (uint32_t(mount.f_type) == MSDOS_SUPER_MAGIC ||
        uint32_t(mount.f_type) == file_io::exfat_magic)) { ::close(fd); return true; }
    long flags = 0;
    int const result = ::ioctl(fd, FS_IOC_GETFLAGS, &flags);
    ::close(fd);
    if (!result) return bool(flags & FS_CASEFOLD_FL);
    return {};
#else
    (void)directory;
    return {};
#endif
}
inline bool casefold_directory(fs::path const& directory)
{ return casefold_directory_flag(directory).value_or(false); }
#ifdef __linux__
inline bool may_have_short_names(uint32_t type)
{
    return type != EXT4_SUPER_MAGIC && type != F2FS_SUPER_MAGIC && type != BTRFS_SUPER_MAGIC &&
        type != TMPFS_MAGIC && type != XFS_SUPER_MAGIC;
}

#endif
// A DOS alias may have no tilde. Recover the enumerated name before
// deciding whether an explicitly supplied directory is reserved.
inline fs::path native_group_component(fs::path const& path)
{
    auto name = path.filename();
    if (name.native().size() > 12 || name == ".xchplot2") return name;
#ifdef _WIN32
    if (name.native().find_first_of(L"*?") == name.native().npos) {
        WIN32_FIND_DATAW entry{};
        auto const search = ::FindFirstFileW(pos2gpu::private_storage_path(path).c_str(), &entry);
        if (search != INVALID_HANDLE_VALUE) { ::FindClose(search); return fs::path(entry.cFileName); }
    }
#elif defined(__linux__)
    // These reserved names all start with ".xchplot2" and have no other
    // dot. VFAT can use the unnumbered eight-character stem, or a short
    // name with a numeric tail. An unrelated component may be searchable
    // even when its parent cannot be listed.
    auto const& spelling = name.native();
    auto lower = [](char c) { return c >= 'A' && c <= 'Z' ? char(c + ('a' - 'A')) : c; };
    constexpr std::string_view stem = "xchplot2";
    bool const plain = spelling.size() == stem.size() &&
        std::equal(spelling.begin(), spelling.end(), stem.begin(), [&](char a, char b) { return lower(a) == b; });
    if (!plain && (spelling.empty() || lower(spelling.front()) != 'x' || spelling.find('~') == spelling.npos)) return name;
    file_io::Stat lookup{};
    if (file_io::inspect_link(path, &lookup, file_io::FileUse::ordinary) || !file_io::is_directory(lookup.st_mode)) return name;
    struct statfs volume{};
    if (!::statfs(path.c_str(), &volume) && !may_have_short_names(uint32_t(volume.f_type))) return name;
    auto const parent = path.has_parent_path() ? path.parent_path() : fs::path(".");
    pos2gpu::for_each_private_entry(parent, [&](fs::path const& entry) {
        if (entry.native().empty() || entry.native().front() != '.') return;
        file_io::Stat actual{};
        if (!file_io::inspect_link(parent / entry, &actual, file_io::FileUse::ordinary) && file_io::same_file(lookup, actual)) name = entry;
    });
#endif
    return name;
}
inline std::string group_work_spelling(std::string name)
{
#ifdef _WIN32
    while (!name.empty() && (name.back() == '.' || name.back() == ' ')) name.pop_back();
#endif
    auto canonical = std::string(group_work_directory);
    if (auto const pos = name.find('-'); pos != name.npos) {
        auto const owner = name.find('-', pos + 1);
        if (owner != name.npos && owner + 1 < name.size()) {
            auto id = name.substr(owner + 1);
            if ((id.starts_with("s-") || id.starts_with("S-")) && id.find_first_not_of("0123456789-", 2) == id.npos) {
                id[0] = 'S';
                canonical = std::string(group_index_prefix) + id;
            } else if (id.find_first_not_of("0123456789") == id.npos)
                canonical = std::string(group_index_prefix) + id;
        }
    }
    return canonical;
}
enum class GroupWork { none, index, staging, retirement, metadata };
inline GroupWork group_work_kind(fs::path const& path, bool enumerated = false)
{
    auto name = file_io::path_text(enumerated ? path.filename() : native_group_component(path));
#ifdef _WIN32
    while (!name.empty() && (name.back() == '.' || name.back() == ' ')) name.pop_back();
#endif
    auto matches = [&](std::string const& canonical) {
        if (name == canonical) return true;
        auto lower = [](char c) { return c >= 'A' && c <= 'Z' ? char(c + ('a' - 'A')) : c; };
        bool const case_variant = name.size() == canonical.size() && std::equal(name.begin(), name.end(), canonical.begin(),
            [&](char a, char b) { return lower(a) == lower(b); });
#ifdef _WIN32
        if (case_variant) return true;
#else
        if (case_variant && casefold_directory(path.parent_path())) return true;
#endif
        if (!case_variant && std::none_of(name.begin(), name.end(), [](unsigned char c) { return c >= 128; })) return false;
        std::error_code ec;
        return fs::equivalent(pos2gpu::private_storage_path(path), pos2gpu::private_storage_path(path.parent_path() / canonical), ec);
    };
    if (matches(".xchplot2")) return GroupWork::metadata;
    if (matches(group_work_spelling(name))) return GroupWork::index;
    auto const separator = name.rfind('-');
    if (separator == name.npos) return GroupWork::none;
    auto const suffix = std::string_view(name).substr(separator + 1);
    if (suffix.size() == 64 && suffix.find_first_not_of("0123456789abcdefABCDEF") == suffix.npos) {
        std::string id;
        for (auto c : suffix) id += c >= 'A' && c <= 'F' ? char(c + ('a' - 'A')) : c;
        if (matches(std::string(replot_retirement_prefix) + id)) return GroupWork::retirement;
        if (matches(std::string(legacy_replot_prefix) + id)) return GroupWork::metadata;
    }
    constexpr std::string_view alphanumeric = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    auto const generated = [&](std::string_view tail) { return tail.size() == 6 && tail.find_first_not_of(alphanumeric) == tail.npos; };
    bool const ascii_stage = generated(suffix);
    if (!ascii_stage && std::none_of(suffix.begin(), suffix.end(), [](unsigned char c) { return c >= 128; })) return GroupWork::none;
    if (!matches(std::string(group_index_staging_prefix) + std::string(suffix))) return GroupWork::none;
    if (ascii_stage) return GroupWork::staging;
    // A Unicode spelling can fold to an ASCII character in the random
    // suffix. Compare the real entry before classifying that spelling.
    file_io::Stat held{};
    if (file_io::inspect_link(path, &held, file_io::FileUse::ordinary) || !file_io::is_directory(held.st_mode)) return GroupWork::none;
    auto const parent = path.has_parent_path() ? path.parent_path() : fs::path(".");
    bool staging = false;
    pos2gpu::for_each_private_entry(parent, [&](fs::path const& entry) {
        std::string const actual = file_io::path_text(entry);
        if (!actual.starts_with(group_index_staging_prefix) || !generated(std::string_view(actual).substr(group_index_staging_prefix.size()))) return;
        file_io::Stat candidate{};
        if (!file_io::inspect_link(parent / entry, &candidate, file_io::FileUse::ordinary) && file_io::same_file(held, candidate)) staging = true;
    });
    return staging ? GroupWork::staging : GroupWork::none;
}
inline bool reserved_share_name(fs::path const& root, bool include_legacy)
{
#ifdef _WIN32
    auto const& path = root.native();
    if (!pos2gpu::windows_share_root_length(path)) return false;
    auto const end = path.find_last_not_of(L"\\/");
    auto const start = path.find_last_of(L"\\/", end) + 1;
    if (path[start] != L'.') return false;
    auto name = path.substr(start, end + 1 - start);
    // Share names have no 8.3 directory entry. Match the reserved ASCII
    // spellings without opening the server or a different share.
    constexpr std::wstring_view letters = L"ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    for (auto& c : name) if (c > 127) {
        auto const match = std::find_if(letters.begin(), letters.end(), [&](wchar_t ascii) {
            return ::CompareStringOrdinal(&c, 1, &ascii, 1, TRUE) == CSTR_EQUAL;
        });
        if (match == letters.end()) return false;
        c = *match;
    }
    fs::path const share(std::move(name));
    auto const kind = group_work_kind(share, true);
    return reserved_component(share) || (kind != GroupWork::none && (kind != GroupWork::metadata || include_legacy));
#else
    (void)root; (void)include_legacy;
    return false;
#endif
}
inline bool private_work_namespace(fs::path const& path, bool enumerated = false)
{
    auto [current, relative] = pos2gpu::storage_path_parts(path);
    if (reserved_share_name(current, true)) return true;
    for (auto const& part : relative)
    {
        current /= part;
        if (group_work_kind(current, enumerated) != GroupWork::none) return true;
    }
    return false;
}
// A public locator contains only a random account-state key. Establish the
// private binding before publishing the locator with no replacement.
inline std::string state_nonce()
{
    std::array<uint8_t, 32> bytes{};
    pos2gpu::read_random_bytes(bytes.data(), bytes.size());
    return file_io::identity_hex(bytes);
}
inline bool supports_private_records(farm::inventory_detail::RootHandle const& root)
{
#ifdef _WIN32
    auto const directory = file_io::handle(root.handle.fd);
    if (!pos2gpu::persistent_file_acls(directory)) return false;
    if (!pos2gpu::remote_storage_handle(directory)) return true;
    // A redirector may report persistent ACLs while authenticating as a
    // different account. Test without placing any recovery data on the share.
    try { pos2gpu::PlotOutputTemp probe(root.path / ".xchplot2", pos2gpu::OutputAccess::private_record); }
    catch (pos2gpu::PrivateStorageUnavailable const&) { return false; }
    return true;
#else
    // Fixed-mode mounts can set independent masks for regular files and
    // directories. Test both empty objects before writing any private data.
    try { pos2gpu::PlotOutputTemp file(root.path / ".xchplot2", pos2gpu::OutputAccess::private_record); }
    catch (pos2gpu::PrivateStorageUnavailable const&) { return false; }
    std::string pattern = file_io::path_text(root.path / ".xchplot2-index-XXXXXX");
    if (!::mkdtemp(pattern.data()))
        throw fs::filesystem_error("test private farming directory", root.path, {errno, std::generic_category()});
    auto const name = file_io::native_path(pattern).filename();
    file_io::Stat held{};
    bool private_records = false;
    int probe_error = 0;
    {
        farm::inventory_detail::Handle pin(::openat(root.handle.fd, name.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
        held = farm::inventory_detail::stat(pin);
        if (held.st_uid == ::geteuid() && (held.st_mode & 0777) == 0700) {
            // The first plan, control, progress and locked owner records must
            // appear with one name and must never replace a competing record.
            int const fd = ::openat(pin.fd, "source", O_CREAT | O_EXCL | O_RDWR | O_NOFOLLOW | O_CLOEXEC, 0600);
            if (fd < 0) probe_error = errno;
            else {
                farm::inventory_detail::Handle file(fd);
                private_records = !file_io::rename_no_replace_at(pin.fd, "source", pin.fd, "published");
                int const error = errno;
                if (!private_records && error != EINVAL && error != ENOTSUP && error != EOPNOTSUPP && error != ENOSYS)
                    probe_error = error;
                require(!::unlinkat(pin.fd, private_records ? "published" : "source", 0), "cannot remove farming publication probe");
                // Drain directory-entry writes before these blocks can be
                // reused for farm records, including on a non-journaled volume.
                if (file_io::flush(pin.fd, file_io::FileUse::ordinary)) {
                    int const error = errno;
                    if (!probe_error && (error == EINVAL || error == ENOTSUP || error == ENOSYS)) return false;
                    throw fs::filesystem_error("cannot sync the farming probe before removing it", root.path / name,
                        {probe_error ? probe_error : error, std::generic_category()});
                }
            }
        }
    }
    file_io::Stat named{};
    require(!::fstatat(root.handle.fd, name.c_str(), &named, AT_SYMLINK_NOFOLLOW) && file_io::same_file(held, named) &&
        !::unlinkat(root.handle.fd, name.c_str(), AT_REMOVEDIR), "private directory probe changed before cleanup");
    if (probe_error) throw fs::filesystem_error("test exclusive farming record publication", root.path, {probe_error, std::generic_category()});
    return private_records;
#endif
}
inline std::string read_held_record(int fd, fs::path const& path, size_t limit, file_io::Stat* locator = nullptr)
{
    auto const use = file_io::FileUse::ordinary;
    file_io::Stat held{}, named{};
    require(!file_io::inspect_publication_fd(fd, &held, use) && file_io::is_regular(held.st_mode) &&
        (held.st_nlink == 1 || (locator && held.st_nlink == 2)) && held.st_size >= 0 &&
        uint64_t(held.st_size) <= limit, "invalid farming account-state record");
    std::string content(size_t(held.st_size), '\0');
    size_t offset = 0;
    while (offset < content.size()) {
        auto const count = file_io::read_at(fd, content.data() + offset, content.size() - offset, file_io::Offset(offset));
        if (count < 0 && errno == EINTR) continue;
        require(count > 0, "cannot read farming account-state record");
        offset += size_t(count);
    }
    require(!file_io::inspect_publication_link(path, &named, use) && file_io::same_file(held, named) &&
        (named.st_nlink == 1 || (locator && named.st_nlink == 2)) &&
        held.st_size == named.st_size && file_io::modified_time(held).tv_sec == file_io::modified_time(named).tv_sec &&
        file_io::modified_time(held).tv_nsec == file_io::modified_time(named).tv_nsec,
        "farming account-state record changed during lookup");
    if (locator) *locator = named;
    return content;
}
inline std::string read_location_record(fs::path const& path, size_t limit, file_io::Stat* locator = nullptr)
{
    auto const use = file_io::FileUse::ordinary;
    int flags = file_io::read_only | file_io::no_follow | file_io::close_on_exec;
#ifndef _WIN32
    flags |= O_NONBLOCK;
#endif
    farm::inventory_detail::Handle file(file_io::open_file(path, flags, 0600, use), path);
    return read_held_record(file.fd, path, limit, locator);
}
inline bool publish_new_record(pos2gpu::PlotOutputTemp& temporary, fs::path const& path, std::string const& content)
{
    require(std::fwrite(content.data(), 1, content.size(), temporary.file) == content.size(), "cannot write farming record " + file_io::path_text(path));
    temporary.sync_and_close();
    if (file_io::publish_temporary_file(file_io::native_path(temporary.path), path)) {
        if (errno == EEXIST) return false;
        throw fs::filesystem_error("publish farming record", path, {errno, std::generic_category()});
    }
    temporary.renamed = true;
    file_io::sync_directory(path.parent_path(), "farming record directory", file_io::no_follow, nullptr, file_io::FileUse::ordinary);
    return true;
}
inline bool publish_new_record(fs::path const& path, std::string const& content, pos2gpu::OutputAccess permissions)
{
    pos2gpu::PlotOutputTemp temporary(path, permissions);
    return publish_new_record(temporary, path, content);
}
inline constexpr std::string_view location_header = "xchplot2 private farm state 1\n";
// Paths and Linux device numbers can change across boots. Pair the persistent
// filesystem identity with the directory's native file ID when recovering a job.
inline std::string native_directory_identity(std::filesystem::path const& path)
{
    file_io::Stat info{};
    require(!file_io::inspect_path(path.c_str(), &info) && file_io::is_directory(info.st_mode),
        "cannot identify farming destination directory");
    std::ostringstream value;
#ifdef __linux__
    struct statfs filesystem{};
    if (::statfs(path.c_str(), &filesystem))
        throw fs::filesystem_error("cannot identify the destination filesystem", path, {errno, std::generic_category()});
    value << std::hex << uint64_t(filesystem.f_type) << ':';
    bool native_subvolume = false;
    if (uint32_t(filesystem.f_type) == BTRFS_SUPER_MAGIC)
    {
        // Btrfs statfs IDs can include the current device number. Its UUID and
        // subvolume ID retain the directory identity across mount cycles.
        int const fd = file_io::open_file(path.c_str(), file_io::read_only | file_io::directory | file_io::close_on_exec);
        if (fd < 0) throw fs::filesystem_error("cannot open the destination directory", path, {errno, std::generic_category()});
        struct Close { int fd; ~Close() { file_io::close_file(fd); } } close{fd};
        struct btrfs_ioctl_fs_info_args btrfs{};
        struct btrfs_ioctl_get_subvol_info_args subvolume{};
        if (!::ioctl(fd, BTRFS_IOC_FS_INFO, &btrfs) && !::ioctl(fd, BTRFS_IOC_GET_SUBVOL_INFO, &subvolume)) {
            for (auto byte : btrfs.fsid) value << std::setw(2) << std::setfill('0') << unsigned(byte);
            value << ':' << subvolume.treeid;
            native_subvolume = true;
        } else {
            // A file server can report its backing Btrfs type without exposing
            // Btrfs ioctls to the client. Use the mounted share's own identity.
            int const error = errno;
            if (error != ENOTTY && error != EOPNOTSUPP && error != ENOSYS && error != EINVAL)
                throw fs::filesystem_error("identify farming destination subvolume", path, {error, std::generic_category()});
        }
    }
    if (!native_subvolume) for (auto byte : std::as_bytes(std::span(&filesystem.f_fsid, 1)))
        value << std::setw(2) << std::setfill('0') << std::to_integer<unsigned>(byte);
#elif defined(_WIN32)
    std::wstring mount(32768, L'\0');
    std::array<wchar_t, 64> name{};
    require(::GetVolumePathNameW(path.c_str(), mount.data(), DWORD(mount.size())), "cannot identify farming destination volume");
    if (::GetVolumeNameForVolumeMountPointW(mount.c_str(), name.data(), DWORD(name.size())))
        value << file_io::path_text(std::filesystem::path(name.data()));
    else {
        std::wstring prefix(mount.c_str());
        if (prefix.empty() || pos2gpu::windows_share_root_length(prefix) != prefix.size()) {
            // A mapped drive returns its letter (and no volume GUID). Bind
            // it to the same share and native IDs as its direct UNC spelling.
            farm::inventory_detail::Handle held(file_io::open_file(path, file_io::read_only | file_io::directory | file_io::no_follow), path);
            file_io::Stat pinned{};
            require(held.fd >= 0 && !file_io::inspect_fd(held.fd, &pinned) && file_io::same_file(pinned, info),
                "farming destination changed while identifying its network share");
            auto const share = pos2gpu::remote_storage_root(file_io::handle(held.fd));
            require(!share.empty(), "cannot identify farming destination volume or network share");
            prefix = share.native() + L'\\';
        }
        value << file_io::path_text(std::filesystem::path(prefix)) << ':' << uint64_t(info.st_dev);
    }
#else
    value << uint64_t(info.st_dev);
#endif
    value << ':' << uint64_t(info.st_ino);
    return value.str();
}

// The volume and directory IDs remain exact. Windows accepts case variants
// and a verbatim prefix for the same server/share name stored in older jobs.
inline bool same_directory_identity(std::string_view saved, std::string_view observed)
{
    if (saved == observed) return true;
#ifdef _WIN32
    auto const first = saved.find(':'), second = observed.find(':');
    if (first == saved.npos || second == observed.npos || saved.substr(first) != observed.substr(second)) return false;
    auto const numbers = observed.substr(second + 1);
    auto const split = numbers.find(':');
    if (split == numbers.npos || !split || split + 1 == numbers.size() ||
        numbers.substr(0, split).find_first_not_of("0123456789") != numbers.npos ||
        numbers.substr(split + 1).find_first_not_of("0123456789") != numbers.npos) return false;
    auto root = [](std::string_view name) {
        return pos2gpu::windows_dos_share_root(file_io::native_path(std::string(name)).native());
    };
    auto const a = root(saved.substr(0, first)), b = root(observed.substr(0, second));
    return !a.empty() && !b.empty() && ::CompareStringOrdinal(a.c_str(), -1, b.c_str(), -1, TRUE) == CSTR_EQUAL;
#else
    return false;
#endif
}

#ifdef __linux__
inline fs::path marker_volume_path(farm::inventory_detail::RootHandle const& root, std::string const& saved = {})
{
    auto const absolute = file_io::resolved_path(root.path);
    auto const mount_id = farming_mount_id(root.handle.fd);
    std::ifstream mounts("/proc/self/mountinfo");
    if (!mount_id || !mounts) return absolute;
    fs::path location;
    visit_farming_mounts(mounts, [&](auto id, auto, auto const&, fs::path const& origin, fs::path const& mount, auto const&) {
        if (id != *mount_id) return;
        location = farming_path_on_mount(absolute, mount, origin);
        if (saved.empty() || file_io::path_text(location) == saved) return;
        // Let the mounted filesystem resolve alternate case and DOS spelling.
        // Only accept the saved name when it opens this same pinned directory.
        auto const alias = file_io::native_path(saved).lexically_relative(origin);
        if (alias.empty() || *alias.begin() == "..") return;
        file_io::Stat candidate{};
        if (!file_io::inspect_path(mount / alias, &candidate) && file_io::same_file(candidate, farm::inventory_detail::stat(root.handle)))
            location = file_io::native_path(saved);
    });
    require(!location.empty(), "farming mount changed while identifying its recovery file");
    return location;
}
#endif
inline std::string destination_binding(farm::inventory_detail::RootHandle const& root, fs::path const& marker,
                                       std::string const& saved_path = {}, std::string const& saved_location = {})
{
    std::ostringstream binding;
#ifdef __linux__
    struct statfs filesystem{};
    require(!::fstatfs(root.handle.fd, &filesystem), "cannot identify farming locator filesystem");
    if (uint32_t(filesystem.f_type) == MSDOS_SUPER_MAGIC || uint32_t(filesystem.f_type) == file_io::exfat_magic) {
        // FAT assigns inode numbers on lookup. A regular marker keeps its
        // creation time across writes, publication and remount. On exFAT,
        // renaming an entry can change the parent directory's creation time.
        struct statx attributes{};
        int const result = ::statx(AT_FDCWD, marker.c_str(), AT_SYMLINK_NOFOLLOW, STATX_BTIME | STATX_TYPE, &attributes);
        if (result && errno != EINVAL && errno != ENOSYS && errno != EOPNOTSUPP)
            throw fs::filesystem_error("identify farming recovery file", marker, {errno, std::generic_category()});
        if (!result && (attributes.stx_mask & STATX_BTIME) && S_ISREG(attributes.stx_mode)) {
            auto const path = file_io::path_text(file_io::resolved_path(root.path));
            // Most checks use the same path. Read the mount table only for
            // initial publication or when the drive reappears elsewhere.
            auto const location = path == saved_path ? saved_location : file_io::path_text(marker_volume_path(root, saved_location));
            binding << std::quoted(saved_path.empty() ? path : saved_path) << ' ' << std::quoted(location) << " fat "
                    << uint32_t(filesystem.f_type) << ' ' << attributes.stx_btime.tv_sec << ' '
                    << attributes.stx_btime.tv_nsec / 10000000;
            return binding.str();
        }
    }
#else
    (void)marker;
    (void)saved_path;
    (void)saved_location;
#endif
    return "native " + native_directory_identity(root.path);
}
inline std::string read_bound_identity(farm::inventory_detail::RootHandle const& root, fs::path const& marker, fs::path const& binding,
    std::string* unmatched = nullptr)
{
    auto const record = read_location_record(binding, 256 * 1024);
    auto const split = record.rfind('\n');
    std::string original_path, original_location;
    if (record.starts_with('"')) {
        std::istringstream location(record.substr(0, split));
        require(bool(location >> std::quoted(original_path) >> std::quoted(original_location)), "invalid farming recovery location");
    }
    require(split != record.npos && split + 1 < record.size(), "invalid farming recovery binding");
    auto const saved = std::string_view(record).substr(0, split);
    auto const current = destination_binding(root, marker, original_path, original_location);
    bool const matches = saved.starts_with("native ") && current.starts_with("native ") ?
        same_directory_identity(saved.substr(7), std::string_view(current).substr(7)) : saved == current;
    if (!matches) {
        require(unmatched, "farming state does not match " + file_io::path_text(root.path) +
            ". Restore the original destination and its saved state to resume");
        auto const original = record.substr(split + 1);
        bool recognized = original.size() <= 256 && record.substr(0, split) == "native " + original;
#ifdef __linux__
        if (!original_path.empty() && !original_location.empty() && original.size() <= 256) {
            std::istringstream value(record.substr(0, split));
            std::string path, location, format; uint32_t type; int64_t seconds; unsigned fraction;
            recognized = bool(value >> std::quoted(path) >> std::quoted(location) >> format >> type >> seconds >> fraction) &&
                (value >> std::ws).eof() && format == "fat" && (type == MSDOS_SUPER_MAGIC || type == file_io::exfat_magic) &&
                fraction < 100 && file_io::native_path(path).is_absolute() && file_io::native_path(location).is_absolute();
        }
#endif
        require(recognized, "unrecognized original farming relocation binding; preserve the farm and its protected recovery records");
        *unmatched = record;
    }
    return record.substr(split + 1);
}
inline constexpr char directory_binding_name[] = "grow-farm.directory";
inline constexpr char locator_receipt_name[] = "locator-publication";
// mergerfs can derive a virtual inode from the pathname. Hold the native
// object across a rename and verify each actual alias before authorizing it.
struct PublicationFile
{
    file_io::Stat observed;
#ifdef __linux__
    std::optional<farm::inventory_detail::Handle> backing;
    fs::path branch;
#endif
    PublicationFile(int fd, file_io::Stat const& initial) : observed(initial)
    {
#ifdef __linux__
        struct statfs filesystem{};
        require(!::fstatfs(fd, &filesystem), "cannot identify the publication filesystem");
        if (uint32_t(filesystem.f_type) != file_io::fuse_magic) return;
        auto const mount = farming_mount_info(fd);
        if (mount && is_mergerfs_mount(*mount)) {
            backing = pin_mergerfs_file(fd, &branch);
            require(bool(backing), "cannot identify a unique mergerfs backing file for publication; preserve all entries");
        }
#else
        (void)fd;
#endif
    }
    static PublicationFile writer(FILE* stream)
    {
#ifdef _WIN32
        auto const fd = ::_fileno(stream);
#else
        auto const fd = ::fileno(stream);
#endif
        file_io::Stat held{};
        require(!file_io::inspect_fd(fd, &held, file_io::FileUse::ordinary), "cannot identify the open publication writer");
        return {fd, held};
    }
    bool matches_fd(int fd, file_io::Stat const& named) const
    {
#ifdef __linux__
        if (!backing) return file_io::same_file(observed, named);
        auto other = pin_mergerfs_file(fd);
        return other && file_io::same_file(farm::inventory_detail::stat(*backing), farm::inventory_detail::stat(*other));
#else
        (void)fd; return file_io::same_file(observed, named);
#endif
    }
#ifndef _WIN32
    bool matches_name(int directory, char const* name, file_io::Stat const& named) const
    {
#ifdef __linux__
        if (!backing) return file_io::same_file(observed, named);
        farm::inventory_detail::Handle candidate(::openat(directory, name, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC));
        file_io::Stat held{};
        return candidate.fd >= 0 && !file_io::inspect_publication_fd(candidate.fd, &held) &&
            file_io::same_file(held, named) && matches_fd(candidate.fd, held);
#else
        (void)directory; (void)name; return file_io::same_file(observed, named);
#endif
    }
#endif
    std::string backing_id() const
    {
#ifdef __linux__
        if (!backing) return {};
        struct statfs volume{};
        require(!::fstatfs(backing->fd, &volume), "cannot identify the backing publication filesystem");
        auto const held = farm::inventory_detail::stat(*backing);
        std::ostringstream value;
        value << "mergerfs " << std::hex << uint64_t(volume.f_type) << ':';
        auto const fsid = std::as_bytes(std::span(&volume.f_fsid, 1));
        for (auto byte : fsid) value << std::setw(2) << std::setfill('0') << std::to_integer<unsigned>(byte);
        if (std::all_of(fsid.begin(), fsid.end(), [](std::byte b) { return b == std::byte{}; }))
            value << ':' << uint64_t(held.st_dev);
        value << ':' << uint64_t(held.st_ino);
        return value.str();
#else
        return {};
#endif
    }
};
#ifndef _WIN32
inline std::string locator_receipt(fs::path const& name, file_io::Stat const& file, std::string identity = {})
{
    // The private destination binding identifies the volume across remounts.
    // Its current kernel device number does not identify a persistent inode.
    auto const modified = file_io::modified_time(file);
    if (identity.empty()) identity = std::to_string(file.st_ino);
    return name.string() + '\n' + identity + ' ' +
        std::to_string(file.st_size) + ' ' + std::to_string(modified.tv_sec) + ' ' + std::to_string(modified.tv_nsec);
}
inline void require_locator_owner(file_io::Stat const& root, file_io::Stat const& file)
{
    require((root.st_uid == ::geteuid() || root.st_uid == 0) && (!(root.st_mode & 0022) || (root.st_mode & S_ISVTX)) &&
        file.st_uid == ::geteuid() && !(file.st_mode & 0022),
        "publishing a farming locator without exclusive rename requires an owner-controlled or sticky destination and an owner-writable locator");
}
#endif
inline std::string location_key(fs::path const& locator, bool finish = false)
{
    file_io::Stat observed{};
    auto const record = read_location_record(locator, location_header.size() + 64, &observed);
    require(record.starts_with(location_header), "unrecognized .xchplot2 file; preserve it and restore the farming owner");
    auto key = record.substr(location_header.size());
    require(key.size() == 64 && key.find_first_not_of("0123456789abcdef") == key.npos, "invalid private farming state locator");
#ifndef _WIN32
    if (observed.st_nlink == 1 && !finish) return key;
    require(observed.st_nlink == 1 || observed.st_nlink == 2, "unexpected farming locator hard links; preserve all entries");
    auto const account = account_state_directory(fs::path("farms") / key, false);
    require(!account.empty(), "restore the original private account state to recover the farming locator");
    auto const receipt = account / locator_receipt_name;
    if (!present(receipt)) {
        require(observed.st_nlink == 1, "this farming locator has an unrecorded hard link; preserve both names "
            "and restore its original single-link locator and protected account state");
        return key; // Native rename needs no receipt.
    }
    farm::inventory_detail::RootHandle root(locator.parent_path());
    (void)read_bound_identity(root, locator, account / "destination");
    farm::inventory_detail::Handle guard(file_io::open_file(receipt, (finish ? file_io::read_write : file_io::read_only) |
        file_io::no_follow | file_io::close_on_exec), receipt);
    require(!file_io::lock_file(guard.fd, finish ? file_io::lock_exclusive : file_io::lock_shared),
        "cannot lock the private farming locator receipt");
    auto const saved = read_location_record(receipt, 256);
    file_io::Stat current{}, sibling{};
    require(!file_io::inspect_publication_at(root.handle.fd, locator.filename().c_str(), &current) &&
        file_io::same_file(current, observed), "farming locator changed during recovery");
    if (current.st_nlink == 1 && (!finish || saved.empty())) return key;
    auto const split = saved.find('\n');
    auto const name = saved.substr(0, split);
    constexpr std::string_view prefix = "plot.partial.";
    farm::inventory_detail::Handle marker(::openat(root.handle.fd, locator.filename().c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK), locator);
    file_io::Stat held{};
    require(marker.fd >= 0 && !file_io::inspect_publication_fd(marker.fd, &held) && file_io::same_file(held, current),
        "farming locator changed before opening its publication receipt");
    PublicationFile const publication(marker.fd, held);
    auto const identity = saved.substr(split == saved.npos ? saved.size() : split + 1).starts_with("mergerfs ") ?
        publication.backing_id() : std::string{};
    require(name.size() == prefix.size() + 6 && name.starts_with(prefix) &&
        name.find_first_not_of("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ", prefix.size()) == name.npos &&
        saved == locator_receipt(name, observed, identity), "the private publication receipt does not match this farming locator; preserve both names");
    if (current.st_nlink != 1) {
        require_locator_owner(farm::inventory_detail::stat(root.handle), current);
        require(current.st_nlink == 2 && !file_io::inspect_publication_at(root.handle.fd, name.c_str(), &sibling) &&
            publication.matches_name(root.handle.fd, name.c_str(), sibling) && sibling.st_nlink == 2,
            "unexpected hard link to the farming locator; preserve all entries");
        if (!finish) return key;
        require(!file_io::flush(root.handle.fd), "cannot sync the published farming locator");
        require(!::unlinkat(root.handle.fd, name.c_str(), 0), "cannot remove the previous farming locator name; resume the farm");
    }
    if (finish) {
        require(!file_io::flush(root.handle.fd), "cannot sync the recovered farming locator");
        // Consume the authorization after the single surviving name is durable.
        // Recreating the same two links later cannot replay the publication.
        file_io::Stat survivor{};
        require(!file_io::inspect_publication_at(root.handle.fd, locator.filename().c_str(), &survivor) &&
            survivor.st_nlink == 1 && publication.matches_name(root.handle.fd, locator.filename().c_str(), survivor),
            "the recovered farming locator changed before consuming its publication receipt; preserve all entries");
        require(!file_io::resize_file(guard.fd, 0) && !file_io::flush(guard.fd), "cannot consume the farming locator receipt");
    }
#else
    (void)finish;
    require(observed.st_nlink == 1, "unexpected hard link to the farming locator; preserve all entries");
#endif
    return key;
}
inline bool publish_locator(pos2gpu::PlotOutputTemp& temporary, fs::path const& marker, fs::path const& account,
    farm::inventory_detail::RootHandle const& root, file_io::Stat const& original, PublicationFile const& writer, std::string& created_receipt)
{
    auto const named = file_io::native_path(temporary.path);
    if (file_io::rename_file(named, marker, false)) {
        int const error = errno;
        if (error == EEXIST) return false;
#ifndef _WIN32
        if (error == EINVAL || error == ENOSYS || error == ENOTSUP || error == EOPNOTSUPP) {
            require_locator_owner(farm::inventory_detail::stat(root.handle), original);
            auto const record = locator_receipt(named.filename(), original, writer.backing_id());
            require(publish_new_record(account / locator_receipt_name, record,
                pos2gpu::OutputAccess::private_record), "private farming locator publication receipt already exists");
            created_receipt = record;
            file_io::Stat source{};
            require(!file_io::inspect_publication_at(root.handle.fd, named.filename().c_str(), &source) &&
                writer.matches_name(root.handle.fd, named.filename().c_str(), source) && source.st_nlink == 1,
                "farming locator source changed before publication");
            if (::linkat(root.handle.fd, named.filename().c_str(), root.handle.fd, marker.filename().c_str(), 0)) {
                if (errno == EEXIST) return false;
                throw fs::filesystem_error("publish farming locator; select a destination with exclusive rename or regular-file hard links",
                    marker, {errno, std::generic_category()});
            }
            temporary.renamed = true;
            (void)location_key(marker, true);
            return true;
        }
#else
        (void)account; (void)root; (void)original; (void)writer; (void)created_receipt;
#endif
        throw fs::filesystem_error("publish farming locator", marker, {error, std::generic_category()});
    }
    temporary.renamed = true;
    file_io::sync_directory(marker.parent_path(), "farming locator directory", file_io::no_follow, nullptr, file_io::FileUse::ordinary);
    return true;
}
inline std::pair<fs::path, std::string> farm_account_binding(fs::path const& destination)
{
    auto const marker = destination / ".xchplot2";
    auto const key = location_key(marker);
    auto account = account_state_directory(fs::path("farms") / key, false);
    require(!account.empty(), "this farm requires its original private account state. Restore it and resume");
    farm::inventory_detail::RootHandle root(destination);
    auto identity = read_bound_identity(root, marker, account / "destination");
    return {std::move(account), std::move(identity)};
}
} // namespace farm_metadata_detail

struct FarmingMetadataDirectory
{
    std::filesystem::path root, path;
    bool legacy = false, recorded = false;
    std::unique_ptr<farm::inventory_detail::RootHandle> root_pin, private_pin, account_pin;
    std::string account_key, on_volume_identity;
    struct Relocation
    {
        std::filesystem::path source, marker, binding;
        std::string original, source_identity, target_identity, target_marker;
        file_io::Stat marker_file{}, binding_file{};
    };
    std::unique_ptr<Relocation> relocation;
    bool journal_checked = false;
    std::string bind(std::filesystem::path const& marker, std::filesystem::path const& binding,
        std::filesystem::path const& source)
    {
        using namespace farm_metadata_detail;
        std::string unmatched;
        auto const previous = read_bound_identity(*root_pin, marker, binding, source.empty() ? nullptr : &unmatched);
        if (unmatched.empty()) return previous;
        require(!present(source, file_io::FileUse::ordinary), "old destination is still present; take it offline before relocating its job");
        auto target = native_directory_identity(root);
        relocation = std::make_unique<Relocation>(Relocation{source, marker, binding, std::move(unmatched), previous, target, destination_binding(*root_pin, marker)});
        require(!file_io::inspect_link(marker, &relocation->marker_file, file_io::FileUse::ordinary) &&
            !file_io::inspect_link(binding, &relocation->binding_file, file_io::FileUse::ordinary) &&
            file_io::is_regular(relocation->marker_file.st_mode) && relocation->marker_file.st_nlink == 1 &&
            file_io::is_regular(relocation->binding_file.st_mode) && relocation->binding_file.st_nlink == 1,
            "farming relocation requires its original single-link records");
        return target;
    }
    void open_account_state(std::filesystem::path const& source = {})
    {
        using namespace farm_metadata_detail;
        account_key = location_key(root / ".xchplot2");
        auto const account = account_state_directory(fs::path("farms") / account_key, false);
        require(!account.empty(), "this farm requires its original private account state. Restore it and resume");
        account_pin = std::make_unique<farm::inventory_detail::RootHandle>(account);
        path = account / ".xchplot2";
        private_pin = std::make_unique<farm::inventory_detail::RootHandle>(path);
        private_directory(*account_pin, *private_pin);
        (void)bind(root / ".xchplot2", account / "destination", source);
    }
    explicit FarmingMetadataDirectory(std::filesystem::path directory, std::optional<bool> selected = {}, bool available = true,
        std::filesystem::path const& relocation_source = {}) :
        root(std::move(directory)), path(root / ".xchplot2")
    {
        using namespace farm_metadata_detail;
        if (!available || !present(root)) { legacy = selected.value_or(false); if (legacy) path = root; return; }
        root_pin = std::make_unique<farm::inventory_detail::RootHandle>(root);
        file_io::Stat metadata{};
        if (!file_io::inspect_link(path, &metadata, file_io::FileUse::ordinary)) {
            if (file_io::is_regular(metadata.st_mode)) open_account_state(relocation_source);
            else {
                private_pin = std::make_unique<farm::inventory_detail::RootHandle>(path);
                private_directory(*root_pin, *private_pin);
#ifdef __linux__
                auto const binding = path / directory_binding_name;
                if (present(binding)) on_volume_identity = bind(binding, binding, relocation_source);
#endif
            }
        } else if (errno != ENOENT)
            throw fs::filesystem_error("cannot inspect the job directory", path, {errno, std::generic_category()});
        bool const old = records(root), current = private_pin && records(path);
        require(!old || !current, "destination contains both legacy and private farming metadata; preserve both and resolve the conflict");
        recorded = old || current; legacy = selected.value_or(old);
        require((!recorded || legacy == old) && (!account_pin || !legacy),
            "farming destinations contain conflicting metadata layouts");
        if (legacy) path = root;
        if (relocation)
            require(!legacy && !present(path / "grow-replot.plan") && !present(path / "grow-replot.plan.next") &&
                !present(path / "grow-replot.review"),
                "a copied migration binding cannot authorize source retirement; restore its original destination");
    }
    std::string directory_identity() const
    {
        using namespace farm_metadata_detail;
        if (relocation) { check(); return relocation->target_identity; }
        if (account_pin) return farm_account_binding(root).second;
        if (!on_volume_identity.empty()) {
            auto const binding = path / directory_binding_name;
            return read_bound_identity(*root_pin, binding, binding);
        }
        return native_directory_identity(root);
    }
    void check() const
    {
        using namespace farm_metadata_detail;
        if (!root_pin) { require(!present(root), "unavailable farming metadata destination appeared"); return; }
        same_directory(*root_pin);
        if (private_pin)
        {
            if (account_pin) {
                same_directory(*account_pin);
                require(location_key(root / ".xchplot2") == account_key &&
                    (relocation || farm_account_binding(root).first == account_pin->path),
                    "private farming account state changed during the operation");
            }
            same_directory(*private_pin); private_directory(account_pin ? *account_pin : *root_pin, *private_pin);
            if (relocation) {
                auto const& move = *relocation;
                file_io::Stat marker{}, binding{};
                require(!present(move.source, file_io::FileUse::ordinary) && read_location_record(move.binding, 256 * 1024) == move.original &&
                    !file_io::inspect_link(move.marker, &marker, file_io::FileUse::ordinary) && marker.st_nlink == 1 &&
                    file_io::same_file(marker, move.marker_file) && !file_io::inspect_link(move.binding, &binding, file_io::FileUse::ordinary) &&
                    binding.st_nlink == 1 && file_io::same_file(binding, move.binding_file) &&
                    destination_binding(*root_pin, move.marker) == move.target_marker && native_directory_identity(root) == move.target_identity,
                    "farming relocation binding changed during review; preserve the saved job and repeat the relocation");
            } else if (!on_volume_identity.empty()) {
                auto const binding = path / directory_binding_name;
                require(read_bound_identity(*root_pin, binding, binding) == on_volume_identity,
                    "farming destination binding changed during the operation");
            }
        }
        else require(!present(root / ".xchplot2"), "private farming metadata directory appeared during the operation");
        require(!records(legacy ? root / ".xchplot2" : root), "a conflicting farming metadata layout appeared during the operation");
    }
    farm::inventory_detail::Handle lock_relocation() const
    {
        farm::inventory_detail::Handle guard(file_io::open_file(relocation->binding, file_io::read_write |
            file_io::no_follow | file_io::close_on_exec), relocation->binding);
        farm_metadata_detail::require(file_io::same_file(farm::inventory_detail::stat(guard), relocation->binding_file),
            "farming relocation binding changed before its lock was acquired");
        farm_metadata_detail::require(!file_io::lock_file(guard.fd, file_io::lock_exclusive | file_io::lock_nonblocking),
            "another coordinator is relocating this farming binding");
        check(); return guard;
    }
    // Both writer locks are held, the replacement output was audited, and
    // every successor plan is durable before updating this binding.
    void publish_relocation()
    {
        using namespace farm_metadata_detail;
        if (!relocation) return;
        auto const& move = *relocation;
        check();
        pos2gpu::PlotOutputTemp file(move.binding, pos2gpu::OutputAccess::private_record);
        auto const sibling = file_io::native_path(file.path);
        auto const body = destination_binding(*root_pin, account_pin ? move.marker : sibling) + '\n' + move.target_identity;
        require(std::fwrite(body.data(), 1, body.size(), file.file) == body.size(), "cannot write reviewed farming relocation");
        file.sync_and_close(); check();
        if (file_io::rename_file(sibling, move.binding))
            throw fs::filesystem_error("publish reviewed farming relocation", move.binding, {errno, std::generic_category()});
        file.renamed = true;
        file_io::sync_directory(move.binding.parent_path(), "relocated farming binding", file_io::no_follow, nullptr, file_io::FileUse::ordinary);
        relocation.reset(); check();
    }
    void create()
    {
        using namespace farm_metadata_detail;
        check(); require(bool(root_pin), "farming metadata destination is unavailable");
        if (!journal_checked && (legacy || private_pin)) {
            require(supports_private_records(legacy ? *root_pin : *private_pin),
                "this saved farm needs private records with atomic exclusive rename; preserve its records and restore "
                "the record filesystem with exclusive rename support before resuming");
            journal_checked = true;
        }
        if (legacy) return;
        if (account_pin) {
            require(location_key(root / ".xchplot2", !relocation) == account_key, "farm locator changed before resuming");
            return;
        }
        if (private_pin || supports_private_records(*root_pin)) {
            if (!private_pin) {
                create_directory(*root_pin, ".xchplot2");
                private_pin = std::make_unique<farm::inventory_detail::RootHandle>(path);
                private_directory(*root_pin, *private_pin);
            }
#ifdef __linux__
            struct statfs volume{};
            require(!::fstatfs(root_pin->handle.fd, &volume), "cannot inspect farming destination filesystem");
            if (on_volume_identity.empty() && (uint32_t(volume.f_type) == MSDOS_SUPER_MAGIC || uint32_t(volume.f_type) == file_io::exfat_magic)) {
                auto const binding = path / directory_binding_name;
                auto const original = native_directory_identity(root);
                pos2gpu::PlotOutputTemp temporary(binding, pos2gpu::OutputAccess::private_record);
                auto const record = destination_binding(*root_pin, file_io::native_path(temporary.path)) + '\n' + original;
                (void)publish_new_record(temporary, binding, record);
                on_volume_identity = read_bound_identity(*root_pin, binding, binding);
                require(on_volume_identity == original, "another farming destination owns this directory binding");
            }
#endif
        } else {
            auto const key = state_nonce();
            auto const relative = fs::path("farms") / key;
            farm::inventory_detail::RootHandle farms(account_state_directory("farms", true));
            require(supports_private_records(farms),
                "the account state filesystem must support private files and atomic exclusive rename for farming recovery; "
                "select a protected local account state directory before starting this farm");
            require(create_directory(farms, key), "private farming account-state key already exists");
            auto const records = account_state_directory(relative / ".xchplot2", true);
            auto const account = records.parent_path(), binding = account / "destination";
            file_io::Stat account_id{}, records_id{};
            require(!file_io::inspect_link(account, &account_id) && !file_io::inspect_link(records, &records_id),
                "cannot identify the new private farming account directories");
            auto const marker = root / ".xchplot2";
            pos2gpu::PlotOutputTemp temporary(marker, pos2gpu::OutputAccess::destination);
            std::string const content = std::string(location_header) + key;
            require(std::fwrite(content.data(), 1, content.size(), temporary.file) == content.size(), "cannot write farming locator");
            file_io::Stat original{};
            auto const writer = PublicationFile::writer(temporary.file);
            temporary.sync_and_close(&original);
            auto const named = file_io::native_path(temporary.path);
            auto const record = destination_binding(*root_pin, named) + '\n' + native_directory_identity(root);
            require(publish_new_record(binding, record, pos2gpu::OutputAccess::private_record),
                "private farming account-state key already exists");
            std::string created_receipt;
            auto discard_unpublished = [&] {
                auto matches = [](fs::path const& path, file_io::Stat const& expected) {
                    file_io::Stat observed{};
                    return !file_io::inspect_link(path, &observed) && file_io::same_file(observed, expected);
                };
                require(matches(account, account_id) && matches(records, records_id) && read_location_record(binding, 256 * 1024) == record,
                    "unpublished farming account state changed before cleanup");
#ifndef _WIN32
                if (!created_receipt.empty()) {
                    auto const receipt = account / locator_receipt_name;
                    require(read_location_record(receipt, 256) == created_receipt,
                        "unpublished farming locator receipt changed before cleanup");
                    fs::remove(receipt);
                }
#endif
                fs::remove(binding); fs::remove(records);
                file_io::Stat synced{};
                file_io::sync_directory(account, "unpublished farming account", file_io::no_follow, &synced, file_io::FileUse::ordinary);
                require(file_io::same_file(account_id, synced) && matches(account, account_id), "unpublished farming account was replaced");
                fs::remove(account);
                if (file_io::flush(farms.handle.fd, file_io::FileUse::ordinary))
                    throw fs::filesystem_error("sync private farming account directory", farms.path, {errno, std::generic_category()});
            };
            bool published;
            try { published = publish_locator(temporary, marker, records.parent_path(), *root_pin, original, writer, created_receipt); }
            catch (...) {
                if (!temporary.renamed) try { discard_unpublished(); } catch (...) { /* Preserve the publication error. */ }
                throw;
            }
            if (!published) discard_unpublished(); // A competing locator won the exclusive publication.
            open_account_state();
        }
        journal_checked = true;
        check();
    }
    void require_fresh() const
    {
        check();
        if (!legacy && !recorded && private_pin) {
            for (auto const& entry : std::filesystem::directory_iterator(path))
                farm_metadata_detail::require(!on_volume_identity.empty() && entry.path().filename() == farm_metadata_detail::directory_binding_name,
                    "reserved .xchplot2 directory contains bookkeeping without its saved job; preserve it and recover that job first");
        }
    }
    std::filesystem::path const& record_volume() const { return account_pin ? path : root; }
    bool separate_record_volume() const
    {
        return account_pin && farm::inventory_detail::stat(account_pin->handle).st_dev != farm::inventory_detail::stat(root_pin->handle).st_dev;
    }
    static uint64_t blocks(file_io::Stat const& value)
    {
        farm_metadata_detail::require(value.st_blocks >= 0 && uint64_t(value.st_blocks) <= UINT64_MAX / 512,
            "invalid farming metadata allocation");
        return uint64_t(value.st_blocks) * 512;
    }
    uint64_t file_allocation(std::filesystem::path const& name) const
    {
        file_io::Stat current{};
        farm_metadata_detail::require(!file_io::inspect_link(name, &current, file_io::FileUse::ordinary) &&
            file_io::is_regular(current.st_mode) && (current.st_nlink == 1 || (account_pin && name == root / ".xchplot2" &&
            farm_metadata_detail::location_key(name) == account_key)), "cannot inspect farming metadata allocation");
        return blocks(current);
    }
    uint64_t allocation() const
    {
        if (legacy || !private_pin) return 0;
        check();
        uint64_t total = blocks(farm::inventory_detail::stat(private_pin->handle));
        auto add = [&](uint64_t bytes) {
            farm_metadata_detail::require(bytes <= UINT64_MAX - total, "farming metadata allocation overflow");
            total += bytes;
        };
        if (!on_volume_identity.empty()) add(file_allocation(path / farm_metadata_detail::directory_binding_name));
        if (account_pin) {
            add(file_allocation(root / ".xchplot2"));
            add(file_allocation(account_pin->path / "destination"));
            auto const receipt = account_pin->path / farm_metadata_detail::locator_receipt_name;
            if (farm_metadata_detail::present(receipt)) add(file_allocation(receipt));
            add(blocks(farm::inventory_detail::stat(account_pin->handle)));
        }
        return total;
    }
    // Logical allowance includes all records. Free space on a destination may
    // add back only blocks that actually reside on that filesystem.
    uint64_t destination_allocation(uint64_t all_records) const
    { return separate_record_volume() ? file_allocation(root / ".xchplot2") : all_records; }
    void admit_account_bytes(uint64_t bytes) const
    {
        if (!separate_record_volume()) return;
        file_io::Space space{};
        farm_metadata_detail::require(!file_io::space_path(path, &space) && space.f_frsize &&
            bytes / space.f_frsize + bool(bytes % space.f_frsize) <= space.f_bavail, "private account storage cannot hold the next farming records");
    }
};
inline bool farming_metadata_legacy(std::span<std::filesystem::path const> directories, bool existing = false)
{
    std::optional<bool> selected;
    for (auto const& path : directories)
    {
        FarmingMetadataDirectory directory(path);
        if (!directory.recorded) continue;
        farm_metadata_detail::require(!selected || *selected == directory.legacy,
            "farming destinations contain conflicting metadata layouts");
        selected = directory.legacy;
    }
    return selected.value_or(existing);
}
inline std::filesystem::path farming_metadata_path(std::filesystem::path const& directory,
    std::string const& name, std::optional<bool> legacy = {})
{
    return FarmingMetadataDirectory(directory, legacy).path / name;
}
inline bool replot_digest(std::string_view value)
{ return value.size() == 64 && value.find_first_not_of("0123456789abcdef") == value.npos; }
inline std::string writer_filename(std::filesystem::path const& path)
{
    auto name = file_io::path_text(path.filename());
#ifdef _WIN32
    // Ordinary Win32 paths also resolve case variants and trailing dots/spaces.
    while (!name.empty() && (name.back() == '.' || name.back() == ' ')) name.pop_back();
    for (auto& c : name) if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
#endif
    return name;
}
inline bool farming_control_filename(std::string_view name)
{
    if (name == ".xchplot2.directory.lock") return true;
    return name.starts_with("grow-farm.") || name.starts_with("grow-replot.");
}
inline bool farming_metadata_namespace(std::filesystem::path const& directory, bool standalone_writer = false)
{
    auto reserved = [&](std::filesystem::path const& path)
    {
        auto [current, relative] = pos2gpu::storage_path_parts(path);
        if (farm_metadata_detail::reserved_share_name(current, standalone_writer)) return true;
        for (auto const& component : relative)
        {
            current /= component;
            auto const native = farm_metadata_detail::native_group_component(current);
            auto const parent = pos2gpu::storage_parent_path(current);
            auto const kind = farm_metadata_detail::group_work_kind(parent / native, true);
            if (farm_metadata_detail::reserved_component(native) || (kind != farm_metadata_detail::GroupWork::none &&
                (kind != farm_metadata_detail::GroupWork::metadata || standalone_writer))) return true;
            auto const spelling = file_io::path_text(native);
            if (spelling.find('~') != spelling.npos || spelling.starts_with('.')) {
                std::error_code ec;
                if (std::filesystem::equivalent(pos2gpu::private_storage_path(current),
                    pos2gpu::private_storage_path(parent / ".xchplot2"), ec)) return true;
            }
        }
        return false;
    };
    auto const path = file_io::absolute_path(directory);
#ifdef _WIN32
    // Windows keeps .. at an ordinary UNC share root. STL lexical
    // normalization knows only the server and can remove the share name.
    if (pos2gpu::windows_namespace_path(path))
        return reserved(pos2gpu::full_windows_path(path)) || reserved(file_io::resolved_path(path));
#endif
    return reserved(path.lexically_normal()) || reserved(file_io::resolved_path(path));
}
// An ordinary group can share its family with other collections. Its first
// member identifies both. A keyless migration review instead binds the batch
// across the entire job before the farmer supplies keys.
struct FarmingPublicationName
{
    uint64_t ordinal = 0;
    std::string member, job;
    std::optional<uint64_t> batch;
    bool legacy_plot2 = false;

    std::string filename() const
    {
        std::ostringstream name;
        name << "grow-group-" << std::setfill('0') << std::setw(20) << ordinal;
        if (!member.empty()) name << "-p" << member;
        if (!job.empty()) name << '-' << job;
        if (batch) name << '-' << std::setw(20) << *batch;
        name << (legacy_plot2 ? ".plot2" : ".gplot");
        return name.str();
    }
};
inline std::optional<FarmingPublicationName> farming_publication_name(std::string_view name)
{
    constexpr std::string_view prefix = "grow-group-";
    if (!name.starts_with(prefix) || (!name.ends_with(".gplot") && !name.ends_with(".plot2"))) return {};
    FarmingPublicationName result; result.legacy_plot2 = name.ends_with(".plot2");
    name.remove_prefix(prefix.size()); name.remove_suffix(6);
    auto ordinal = [](std::string_view digits, uint64_t& value)
    {
        if (digits.size() != 20) return false;
        auto const end = digits.data() + digits.size();
        auto const parsed = std::from_chars(digits.data(), end, value);
        return parsed.ec == std::errc{} && parsed.ptr == end;
    };
    if (!ordinal(name.substr(0, 20), result.ordinal)) return {};
    name.remove_prefix(20);
    if (name.starts_with("-p"))
    {
        result.member = std::string(name.substr(2));
        if (result.legacy_plot2 || !replot_digest(result.member)) return {};
    }
    else if (name.starts_with('-'))
    {
        name.remove_prefix(1); result.job = std::string(name.substr(0, 64));
        if (!replot_digest(result.job)) return {};
        name.remove_prefix(64);
        if (!name.empty())
        {
            uint64_t number = 0;
            if (result.legacy_plot2 || !name.starts_with('-') || !ordinal(name.substr(1), number)) return {};
            result.batch = number;
        }
    }
    else if (!name.empty() || result.legacy_plot2) return {};
    return result;
}
inline std::optional<std::string> migration_publication_job(std::filesystem::path const& path)
{
    auto const parsed = farming_publication_name(file_io::path_text(path.filename()));
    if (parsed && !parsed->job.empty()) return parsed->job;
    return {};
}
// The installed controller supplies the saved key/assignment check. Standalone
// host-library callers have no controller and retain conservative admission.
using StandaloneFarmOutputCheck = void (*)(FarmingMetadataDirectory const&, std::filesystem::path const&,
    pos2gpu::BatchEntry const*);
inline std::atomic<StandaloneFarmOutputCheck> standalone_farm_output_check{};
inline bool require_unmanaged_group_directory(std::filesystem::path const& directory, bool farm_name = false,
    std::filesystem::path const& output = {}, pos2gpu::BatchEntry const* requested = nullptr)
{
    using namespace farm_metadata_detail;
    require(!farming_metadata_namespace(output.empty() ? directory : output, true),
        "standalone group writers cannot change a migration-managed directory or the reserved .xchplot2 metadata or group workspace directories. Use fill with its saved job");
    auto const root = file_io::resolved_path(directory);
    auto const check = standalone_farm_output_check.load(std::memory_order_relaxed);
    bool recorded = false;
    auto const use = file_io::FileUse::ordinary;
    for (auto current = root;;)
    {
        auto const marker = current / ".xchplot2";
        bool managed = records(current, use);
        if (present(marker, use))
        {
            file_io::Stat info{};
            require(!file_io::inspect_link(marker, &info, use), "farming metadata changed while checking the output");
            managed = managed || current == root || file_io::is_regular(info.st_mode) ||
                (file_io::is_directory(info.st_mode) && records(marker, use));
        }
        if (managed)
        {
            if (current != root)
            {
                // The farm's public-file search also stops at child mounts.
                auto existing = root;
                while (existing != current && !present(existing, use)) existing = pos2gpu::storage_parent_path(existing);
                farm::inventory_detail::RootHandle child(existing, use), parent(current, use);
                if (farm::inventory_detail::stat(child.handle, use).st_dev != farm::inventory_detail::stat(parent.handle, use).st_dev) break;
#ifdef __linux__
                auto const mount = farming_mount_id(parent.handle.fd);
                if (mount && farming_mount_id(child.handle.fd) != mount) break;
#endif
            }
            FarmingMetadataDirectory metadata(current);
            for (auto const* name : {"grow-replot.plan", "grow-replot.plan.next", "grow-replot.review"})
                require(!present(metadata.path / name), "standalone group writers cannot change a migration-managed directory. "
                    "Its published migration groups are immutable. Use fill with its saved job");
            if (current == root) recorded = metadata.recorded;
            require(!metadata.recorded || !farm_name || !output.empty(),
                "this directory belongs to a saved farming job; use fill with its saved job");
            if (metadata.recorded && !output.empty())
            {
                if (check) check(metadata, output, requested);
                else require(!farm_name, "this output belongs to a saved farming job; use fill with its saved job");
            }
        }
        // Directory rollover can collide with a parent job even in the
        // standalone writer, where no per-file identity callback is installed.
        if (!farm_name && (!check || output.empty())) break;
        auto parent = pos2gpu::storage_parent_path(current);
        if (parent == current) break;
        current = std::move(parent);
    }
    return recorded;
}
inline bool require_unmanaged_group_output(std::filesystem::path const& path, pos2gpu::BatchEntry const* requested = nullptr)
{
    auto const name = writer_filename(path);
    farm_metadata_detail::require(!farming_control_filename(name), "output filename is reserved for farming job recovery");
    farm_metadata_detail::require(!name.ends_with(".gplot.partial") && !name.ends_with(".plot2.partial"),
        "group construction files belong to their original output; resume its owning job");
    if (!standalone_farm_output_check.load(std::memory_order_relaxed))
        farm_metadata_detail::require(!migration_publication_job(file_io::native_path(name)),
            "published migration groups are immutable; use the original migration plan or ordinary fill for its fixed job");
    return require_unmanaged_group_directory(pos2gpu::storage_parent_path(file_io::absolute_path(path)),
        name.starts_with("grow-group-"), path, requested);
}
struct FarmingOutputLock : farm::inventory_detail::Handle
{
    using Handle::Handle;
    farm::inventory_detail::Handle sentinel;
};
inline void check_farming_directory_lock(int directory, farm::inventory_detail::Handle const& sentinel)
{
#ifdef __linux__
    if (sentinel.fd >= 0) {
        file_io::Stat held{}, named{};
        farm_metadata_detail::require(!::fstat(sentinel.fd, &held) &&
            !::fstatat(directory, ".xchplot2.directory.lock", &named, AT_SYMLINK_NOFOLLOW) &&
            file_io::same_file(held, named) && file_io::is_regular(held.st_mode) && held.st_nlink == 1 && !held.st_size,
            "NFS writer lock changed. Preserve the directory and restore its original .xchplot2.directory.lock");
    }
#endif
}
#ifdef __linux__
inline int lock_nfs_farming_directory(int directory, int flags, file_io::FileUse use, farm::inventory_detail::Handle& sentinel)
{
    using farm_metadata_detail::require;
    file_io::Stat parent{};
    if (::fstat(directory, &parent)) return -1;
    require(!(parent.st_mode & 0022) || (parent.st_mode & S_ISVTX),
        "protect the NFS plotting directory against changes by other accounts, or set its sticky bit before sharing it with writers");
    bool const exclusive = flags & file_io::lock_exclusive;
    int const open_flags = (exclusive ? O_RDWR : O_RDONLY) | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK;
    int fd = ::openat(directory, ".xchplot2.directory.lock", open_flags | O_CREAT | O_EXCL, 0666);
    if (fd < 0 && errno == EEXIST) fd = ::openat(directory, ".xchplot2.directory.lock", open_flags);
    if (fd < 0) throw std::system_error(errno, std::generic_category(),
        "open .xchplot2.directory.lock on the NFS export. Grant the plotting account access to this regular file");
    farm::inventory_detail::Handle held(fd);
    check_farming_directory_lock(directory, held);
    if (file_io::lock_file(fd, flags, use)) { int error = errno; held = {}; errno = error; return -1; }
    check_farming_directory_lock(directory, held);
    sentinel = std::move(held);
    return 0;
}
#endif
inline int lock_farming_directory(int directory, int flags, file_io::FileUse use, farm::inventory_detail::Handle& sentinel)
{
#ifdef __linux__
    using namespace farm_metadata_detail;
    struct statfs filesystem{};
    if (::fstatfs(directory, &filesystem)) return -1;
    if (filesystem.f_type == NFS_SUPER_MAGIC) {
        // Linux keeps directory flock local even on NFSv4 mounts that send
        // regular-file locks to the server. Every controller must use the
        // same persistent regular file on this export.
        auto const mount = farming_mount_id(directory);
        std::ifstream records("/proc/self/mountinfo");
        std::string const id = std::to_string(mount.value_or(0)) + ' ';
        std::array<char, farming_mount_record_bytes> line;
        bool remote = false;
        while (mount && records.good()) {
            records.getline(line.data(), line.size());
            std::string_view row(line.data());
            if (records.fail() && !records.eof()) {
                if (row.starts_with(id)) break;
                records.clear(); records.ignore(std::numeric_limits<std::streamsize>::max(), '\n'); continue;
            }
            if (!row.starts_with(id)) continue;
            auto const sep = row.find(" - ");
            if (sep != row.npos) {
                std::istringstream fields{std::string(row.substr(sep + 3))}; std::string type, device, options;
                if (fields >> type >> device >> options) {
                    options = ',' + options + ',';
                    remote = (type == "nfs" || type == "nfs4") && options.find(",nolock,") == options.npos &&
                        (options.find(",local_lock=none,") != options.npos || options.find(",local_lock=posix,") != options.npos);
                }
            }
            break;
        }
        require(remote, "NFS plotting needs server-managed file locks. Mount the export with local_lock=none or run the writer on the storage server");
        return lock_nfs_farming_directory(directory, flags, use, sentinel);
    }
#endif
    return file_io::lock_file(directory, flags, use);
}
inline FarmingOutputLock lock_unmanaged_group_output(std::filesystem::path const& path, pos2gpu::BatchEntry const* requested = nullptr)
{
    using namespace farm_metadata_detail;
    // A saved ordinary farm already reserves its own names. Independent
    // outputs can coexist with its exclusive coordinator. In a fresh directory
    // keep a coordinator from claiming the namespace during the named write.
    if (require_unmanaged_group_output(path, requested)) return {};
    auto const root = file_io::resolved_path(pos2gpu::storage_parent_path(file_io::absolute_path(path)));
    auto const use = file_io::FileUse::ordinary;
    int const fd = file_io::open_file(root, file_io::read_only | file_io::directory | file_io::no_follow | file_io::close_on_exec, 0600, use);
    require(fd >= 0, "destination directory must exist");
    FarmingOutputLock pin(fd);
    require(!lock_farming_directory(fd, file_io::lock_shared | file_io::lock_nonblocking, use, pin.sentinel),
        "destination directory is in use by a farming coordinator");
    file_io::Stat held{}, current{};
    require(!file_io::inspect_fd(fd, &held, use) && !file_io::inspect_link(root, &current, use) && file_io::same_file(held, current),
        "destination directory changed while acquiring its lock");
    require_unmanaged_group_output(path, requested);
    return pin;
}
inline void require_farming_export_path(std::filesystem::path const& output)
{
    farm_metadata_detail::require(!farming_metadata_namespace(output, true),
        "save plans and profiles outside the reserved .xchplot2 metadata or group workspace directories");
    auto const name = writer_filename(output);
    farm_metadata_detail::require(!farming_control_filename(name) && !farming_publication_name(name) &&
        !name.ends_with(".gplot.partial") && !name.ends_with(".plot2.partial"),
        "export filename is reserved for farming job recovery or outputs");
}
inline std::filesystem::path farming_replot_directory(FarmingMetadataDirectory const& metadata, std::string const& job)
{
    farm_metadata_detail::require(replot_digest(job), "invalid farming metadata job nonce");
    return metadata.legacy ? metadata.root / (std::string(farm_metadata_detail::legacy_replot_prefix) + job) : metadata.path / ("replot-" + job);
}
inline std::filesystem::path farming_replot_directory(std::filesystem::path const& directory,
    std::string const& job, std::optional<bool> legacy = {})
{
    return farming_replot_directory(FarmingMetadataDirectory(directory, legacy), job);
}
struct FarmingReplotDirectory
{
    FarmingMetadataDirectory metadata;
    std::filesystem::path path;
    std::unique_ptr<farm::inventory_detail::RootHandle> pin;
    FarmingReplotDirectory(std::filesystem::path const& root, std::string const& job, bool create,
        std::optional<bool> legacy = {}) : metadata(root, legacy), path(farming_replot_directory(metadata, job))
    {
        using namespace farm_metadata_detail;
        if (create)
        {
            metadata.create();
            path = farming_replot_directory(metadata, job);
            create_directory(metadata.legacy ? *metadata.root_pin : *metadata.private_pin, file_io::path_text(path.filename()));
        }
        if (present(path))
        {
            require(metadata.root_pin && (metadata.legacy || metadata.private_pin), "private migration metadata parent changed");
            pin = std::make_unique<farm::inventory_detail::RootHandle>(path);
            private_directory(metadata.legacy ? *metadata.root_pin : *metadata.private_pin, *pin);
        }
        check();
    }
    void check() const
    {
        using namespace farm_metadata_detail;
        metadata.check();
        if (pin) { same_directory(*pin); private_directory(metadata.legacy ? *metadata.root_pin : *metadata.private_pin, *pin); }
        else require(!present(path), "private migration metadata directory appeared during the operation");
    }
    uint64_t allocation() const
    {
        check(); if (!pin) return 0; auto const info = farm::inventory_detail::stat(pin->handle);
        farm_metadata_detail::require(info.st_blocks >= 0 && uint64_t(info.st_blocks) <= UINT64_MAX / 512,
            "invalid private migration directory allocation");
        return uint64_t(info.st_blocks) * 512;
    }
};
inline uint64_t farming_metadata_memory_bound(std::filesystem::path const& root, std::string const& job = {})
{
    using namespace farm_metadata_detail;
    auto const account = account_state_base() / "farms" / std::string(64, 'f');
    auto const local = root / ".xchplot2", detached = account / ".xchplot2";
    uint64_t bytes = sizeof(FarmingMetadataDirectory) + 3 * sizeof(void*) + path_memory(root) + handle_memory(root) +
        std::max(path_memory(local) + handle_memory(local), path_memory(detached) + handle_memory(detached) + handle_memory(account) + 65);
    // Either kind of binding can retain the original destination identity.
    bytes += path_memory(root) + 512;
    if (!job.empty())
    {
        // A journal replica and its job directory own independent root pins.
        auto const child = root / (".xchplot2-replot-" + job);
        require(bytes <= UINT64_MAX / 2 && path_memory(child) <= UINT64_MAX / 8,
            "migration metadata memory overflow");
        bytes = 2 * bytes + sizeof(FarmingReplotDirectory) + path_memory(child) + handle_memory(child);
    }
    return bytes;
}
} // namespace group_grow
