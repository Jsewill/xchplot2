// Destination bookkeeping has one private namespace. Fixed legacy records
// retain their original location; discovery never creates or moves anything.
#pragma once
#include "host/GroupFarmFile.hpp"
#include "host/WindowsFile.hpp"
#include <charconv>
#include <iomanip>
#include <memory>
#include <optional>
#include <span>
#include <sstream>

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
    require(errno == ENOENT, "cannot inspect farming metadata: " + file_io::path_text(path)); return false;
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
        "farming metadata directory must be owned by this user with owner-only permissions");
#endif
}
inline void same_directory(farm::inventory_detail::RootHandle const& saved)
{
    farm::inventory_detail::RootHandle current(saved.path);
    auto const before = farm::inventory_detail::stat(saved.handle), after = farm::inventory_detail::stat(current.handle);
    require(before.st_dev == after.st_dev && before.st_ino == after.st_ino,
        "farming metadata directory changed during the operation");
}
inline bool create_directory(farm::inventory_detail::RootHandle const& root, std::string const& name)
{
    bool created;
#ifdef _WIN32
    try { pos2gpu::create_private_directory(root.path / file_io::native_path(name)); created = true; }
    catch (std::system_error const& error)
    { require(error.code().value() == ERROR_ALREADY_EXISTS, "cannot create private farming metadata directory"); created = false; }
#else
    created = !::mkdirat(root.handle.fd, name.c_str(), 0700);
    require(created || errno == EEXIST, "cannot create private farming metadata directory");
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
enum class GroupWork { none, index, staging, retirement };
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
    if (matches(group_work_spelling(name))) return GroupWork::index;
    auto const separator = name.rfind('-');
    if (separator == name.npos) return GroupWork::none;
    auto const suffix = std::string_view(name).substr(separator + 1);
    if (suffix.size() == 64 && suffix.find_first_not_of("0123456789abcdefABCDEF") == suffix.npos) {
        std::string canonical(replot_retirement_prefix);
        for (auto c : suffix) canonical += c >= 'A' && c <= 'F' ? char(c + ('a' - 'A')) : c;
        if (matches(canonical)) return GroupWork::retirement;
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
inline bool private_work_namespace(fs::path const& path, bool enumerated = false)
{
    auto current = path.root_path();
    for (auto const& part : path.relative_path())
    {
        current /= part;
        if (group_work_kind(current, enumerated) != GroupWork::none) return true;
    }
    return false;
}
} // namespace farm_metadata_detail

struct FarmingMetadataDirectory
{
    std::filesystem::path root, path;
    bool legacy = false, recorded = false;
    std::unique_ptr<farm::inventory_detail::RootHandle> root_pin, private_pin;
    explicit FarmingMetadataDirectory(std::filesystem::path directory, std::optional<bool> selected = {}, bool available = true) :
        root(std::move(directory)), path(root / ".xchplot2")
    {
        using namespace farm_metadata_detail;
        if (!available || !present(root)) { legacy = selected.value_or(false); if (legacy) path = root; return; }
        root_pin = std::make_unique<farm::inventory_detail::RootHandle>(root);
        if (present(path))
        {
            private_pin = std::make_unique<farm::inventory_detail::RootHandle>(path);
            private_directory(*root_pin, *private_pin);
        }
        bool const old = records(root), current = private_pin && records(path);
        require(!old || !current, "destination contains both legacy and private farming metadata; preserve both and resolve the conflict");
        recorded = old || current; legacy = selected.value_or(old);
        require(!recorded || legacy == old, "farming destinations contain conflicting metadata layouts");
        if (legacy) path = root;
    }
    void check() const
    {
        using namespace farm_metadata_detail;
        if (!root_pin) { require(!present(root), "unavailable farming metadata destination appeared"); return; }
        same_directory(*root_pin);
        if (private_pin)
        {
            same_directory(*private_pin); private_directory(*root_pin, *private_pin);
        }
        else require(!present(root / ".xchplot2"), "private farming metadata directory appeared during the operation");
        require(!records(legacy ? root / ".xchplot2" : root), "a conflicting farming metadata layout appeared during the operation");
    }
    void create()
    {
        using namespace farm_metadata_detail;
        check(); require(bool(root_pin), "farming metadata destination is unavailable");
        if (legacy || private_pin) return;
        create_directory(*root_pin, ".xchplot2");
        private_pin = std::make_unique<farm::inventory_detail::RootHandle>(path);
        private_directory(*root_pin, *private_pin); check();
    }
    void require_fresh() const
    {
        check();
        if (!legacy && !recorded && private_pin)
            farm_metadata_detail::require(std::filesystem::is_empty(path),
                "reserved .xchplot2 directory contains bookkeeping without its saved job; preserve it and recover that job first");
    }
    uint64_t allocation() const
    {
        if (legacy || !private_pin) return 0;
        check(); auto const info = farm::inventory_detail::stat(private_pin->handle);
        farm_metadata_detail::require(info.st_blocks >= 0 && uint64_t(info.st_blocks) <= UINT64_MAX / 512,
            "invalid farming metadata directory allocation");
        return uint64_t(info.st_blocks) * 512;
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
    if (legacy) return (*legacy ? directory : directory / ".xchplot2") / name;
    return FarmingMetadataDirectory(directory).path / name;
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
{ return name.starts_with("grow-farm.") || name.starts_with("grow-replot."); }
inline bool farming_metadata_namespace(std::filesystem::path const& directory, bool standalone_writer = false)
{
    auto reserved = [&](std::filesystem::path const& path)
    {
        auto current = path.root_path();
        for (auto const& component : path.relative_path())
        {
            current /= component;
            auto const native = farm_metadata_detail::native_group_component(current);
            auto const kind = farm_metadata_detail::group_work_kind(current.parent_path() / native, true);
            if (farm_metadata_detail::reserved_component(native) || kind != farm_metadata_detail::GroupWork::none) return true;
            auto const spelling = file_io::path_text(native);
            if (spelling.find('~') != spelling.npos || spelling.starts_with('.')) {
                std::error_code ec;
                if (std::filesystem::equivalent(pos2gpu::private_storage_path(current),
                    pos2gpu::private_storage_path(current.parent_path() / ".xchplot2"), ec)) return true;
            }
            if (standalone_writer)
            {
                auto const name = writer_filename(native);
                if (name == ".xchplot2") return true;
                constexpr std::string_view prefix = ".xchplot2-replot-";
                if (name.starts_with(prefix) && replot_digest(std::string_view(name).substr(prefix.size()))) return true;
            }
        }
        return false;
    };
    auto const path = file_io::absolute_path(directory);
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
inline bool require_unmanaged_group_directory(std::filesystem::path const& directory, bool farm_name = false,
    std::filesystem::path const& output = {})
{
    using namespace farm_metadata_detail;
    require(!farming_metadata_namespace(output.empty() ? directory : output, true),
        "standalone group writers cannot change a migration-managed directory or the reserved .xchplot2 metadata or group workspace directories. Use fill with its saved job");
    auto const root = file_io::resolved_path(directory);
    // Ordinary writers also run on volumes without grouped recovery support.
    // Apply its stricter filesystem and identity checks when bookkeeping exists.
    auto const use = file_io::FileUse::ordinary;
    if (!present(root / ".xchplot2", use) && !records(root, use)) return false;
    FarmingMetadataDirectory metadata(root);
    for (auto const* name : {"grow-replot.plan", "grow-replot.plan.next", "grow-replot.review"})
        require(!present(metadata.path / name), "standalone group writers cannot change a migration-managed directory; use fill with its saved job");
    require(!farm_name || !metadata.recorded, "this output belongs to a saved farming job; use fill with its saved job");
    return metadata.recorded;
}
inline bool require_unmanaged_group_output(std::filesystem::path const& path)
{
    auto const name = writer_filename(path);
    farm_metadata_detail::require(!farming_control_filename(name), "output filename is reserved for farming job recovery");
    farm_metadata_detail::require(!name.ends_with(".gplot.partial") && !name.ends_with(".plot2.partial"),
        "group construction files belong to their original output; resume its owning job");
    farm_metadata_detail::require(!migration_publication_job(file_io::native_path(name)),
        "published migration groups are immutable; use the original migration plan or ordinary fill for its fixed job");
    return require_unmanaged_group_directory(file_io::absolute_path(path).parent_path(),
        name.starts_with("grow-group-"), path);
}
inline farm::inventory_detail::Handle lock_unmanaged_group_output(std::filesystem::path const& path)
{
    using namespace farm_metadata_detail;
    // A saved ordinary farm already reserves its own names. Independent
    // outputs can coexist with its exclusive coordinator. In a fresh directory
    // keep a coordinator from claiming the namespace during the named write.
    if (require_unmanaged_group_output(path)) return {};
    auto const root = file_io::resolved_path(file_io::absolute_path(path).parent_path());
    auto const use = file_io::FileUse::ordinary;
    int const fd = file_io::open_file(root, file_io::read_only | file_io::directory | file_io::no_follow | file_io::close_on_exec, 0600, use);
    require(fd >= 0, "destination directory must exist");
    farm::inventory_detail::Handle pin(fd);
    require(!file_io::lock_file(fd, file_io::lock_shared | file_io::lock_nonblocking, use),
        "destination directory is in use by a farming coordinator");
    file_io::Stat held{}, current{};
    require(!file_io::inspect_fd(fd, &held, use) && !file_io::inspect_link(root, &current, use) && file_io::same_file(held, current),
        "destination directory changed while acquiring its lock");
    require_unmanaged_group_output(path);
    return pin;
}
inline void require_farming_export_path(std::filesystem::path const& output)
{
    farm_metadata_detail::require(!farming_metadata_namespace(output, true),
        "save plans and profiles outside the reserved .xchplot2 metadata or group workspace directories");
    auto const name = writer_filename(output);
    farm_metadata_detail::require(!farming_control_filename(name) && !name.starts_with("grow-group-") &&
        !name.ends_with(".gplot.partial") && !name.ends_with(".plot2.partial"),
        "export filename is reserved for farming job recovery or outputs");
}
inline std::filesystem::path farming_replot_directory(std::filesystem::path const& directory,
    std::string const& job, std::optional<bool> legacy = {})
{
    farm_metadata_detail::require(replot_digest(job), "invalid farming metadata job nonce");
    bool const old = legacy.value_or(false);
    if (legacy) return old ? directory / (".xchplot2-replot-" + job) : directory / ".xchplot2" / ("replot-" + job);
    FarmingMetadataDirectory metadata(directory);
    return farming_replot_directory(directory, job, metadata.legacy);
}
struct FarmingReplotDirectory
{
    FarmingMetadataDirectory metadata;
    std::filesystem::path path;
    std::unique_ptr<farm::inventory_detail::RootHandle> pin;
    FarmingReplotDirectory(std::filesystem::path const& root, std::string const& job, bool create,
        std::optional<bool> legacy = {}) : metadata(root, legacy), path(farming_replot_directory(root, job, metadata.legacy))
    {
        using namespace farm_metadata_detail;
        if (create)
        {
            metadata.create();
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
    auto const metadata = root / ".xchplot2";
    uint64_t bytes = sizeof(FarmingMetadataDirectory) + 2 * sizeof(void*) + path_memory(root) + path_memory(metadata) +
        handle_memory(root) + handle_memory(metadata);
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
