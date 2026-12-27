#include "host/PlotParameters.hpp"
#include "host/BatchPlotter.hpp"
#include "host/Cancel.hpp"
#include "host/PlotFileWriterParallel.hpp"
#include "host/PlotOutputTemp.hpp"
#include "host/PlotNames.hpp"
#include "pos2_keygen.h"
#include "host/GroupFarmMetadata.hpp"
#include "host/GroupPublication.hpp"
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <random>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>

#ifdef _WIN32
#include "host/WindowsFile.hpp"
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#ifdef __linux__
#include <linux/magic.h>
#include <linux/msdos_fs.h>
#include <sys/vfs.h>
#endif
#endif

namespace pos2gpu {

static_assert(plot_format::current == plot_format::pos2_1_0,
    "Assign distinct manifest format names before writing a new plot layout");

void validate_batch_output_name(std::string const& name)
{
    if (name.empty() || name == "." || name == ".." ||
        name.find_first_of("/\\") != std::string::npos || group_grow::file_io::native_path(name).has_root_path())
        throw std::invalid_argument("output name must be a filename within the output directory");
#ifdef _WIN32
    if (name.find_first_of("<>:\"|?*") != std::string::npos || name.back() == '.' || name.back() == ' ')
        throw std::invalid_argument("output name contains characters unsupported by Windows");
#endif
}

void validate_batch_entry(BatchEntry const& e)
{
    validate_plot_parameters(e.k, e.strength);
    if (e.plot_index < 0 || e.plot_index > 65535)
        throw std::invalid_argument("plot index must be in [0, 65535]");
    if (!e.raw && e.plot_index != 0)
        throw std::invalid_argument("single-plot groups must start at plot index 0; use raw-v2 members for group assembly");
    if (e.testnet)
        throw std::invalid_argument("PoS2 1.0 removes testnet-specific plots; omit --testnet");
    if (e.group_members < 1 || e.group_members > 65535 ||
        (!e.grouped && e.group_members != 1) || (e.raw && e.grouped))
        throw std::invalid_argument("group membership must be in [1, 65535] and requires grouped output");
    if (e.collection < 0 || e.collection > 255)
        throw std::invalid_argument("collection number must be in [0, 255]");
    if (e.plot_id != plot_id_for_group(e.group_id, uint16_t(e.plot_index), uint8_t(e.collection)))
        throw std::invalid_argument("plot ID does not match group/index/collection");
    if (e.memo.size() > 255) throw std::invalid_argument("memo exceeds 255 bytes");
    if (e.out_dir.empty()) throw std::invalid_argument("output directory is empty");
    if (group_grow::farming_metadata_namespace(group_grow::file_io::native_path(e.out_dir)))
        throw std::invalid_argument("output directory is in the reserved .xchplot2 metadata or group workspace directories");
    validate_batch_output_name(e.out_name);
}

namespace {

constexpr char plot_job_header[] = "# xchplot2 PoS2 1.0 job manifest; contains private plot keys";
constexpr std::string_view collection_rows_header = "# xchplot2 collection-rows ";
constexpr std::string_view seed_owner_header = "# xchplot2 seed-owner-hex";
constexpr std::string_view local_seed_header = "# xchplot2 seed-scope local";

namespace fs = std::filesystem;
namespace io = group_grow::file_io;

fs::path resolved_batch_path(fs::path const& path)
{
#ifdef _WIN32
    // Compare drive and UNC names consistently across the verbatim boundary.
    return windows_dos_path(io::resolved_path(path).make_preferred());
#else
    return io::resolved_path(path);
#endif
}

#if defined(__linux__) || defined(_WIN32)
// A short name can use a multibyte code page. Count characters only to
// exclude impossible spellings; the destination supplies the actual alias.
bool fits_short_name(std::string_view name)
{
    while (name.ends_with('.')) name.remove_suffix(1);
    auto const dot = name.find('.');
    auto count = [](std::string_view part) {
        return std::count_if(part.begin(), part.end(), [](unsigned char c) { return (c & 0xc0) != 0x80; });
    };
    return !name.empty() && dot != 0 && count(name.substr(0, dot)) <= 8 &&
        (dot == name.npos || (name.find('.', dot + 1) == name.npos && count(name.substr(dot + 1)) <= 3));
}

std::string ascii_lower(std::string name)
{
    for (char& c : name) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    return name;
}

std::string short_extension(std::string_view name)
{
    while (name.ends_with('.')) name.remove_suffix(1);
    auto const dot = name.rfind('.');
    return dot == name.npos ? std::string{} : ascii_lower(std::string(name.substr(dot + 1)));
}

// ASCII letters and digits in a final extension survive DOS translation.
// Simple, uniformly cased 8.3 components already have their primary name.
// Index only ambiguous extensions; unusual characters use the native path.
struct ShortNameExtensions {
    std::set<std::string> extensions;
    bool any = false;

    explicit ShortNameExtensions(std::map<std::string, std::string> const& names) {
        for (auto const& [name, key] : names) {
            constexpr std::string_view letters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
            if (fits_short_name(name) && name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-_.") == name.npos) continue;
            if (fits_short_name(name) && name.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.") == name.npos) continue;
            auto const dot = name.rfind('.');
            if (dot == 0) extensions.insert(""); // A leading dot can become part of a short basename.
            else if (dot != name.npos && (name.find_first_of(letters) >= dot || name.ends_with('.'))) { any = true; break; }
            auto ext = short_extension(name).substr(0, 3);
            if (ext.find_first_not_of(letters) != ext.npos) { any = true; break; }
            extensions.insert(std::move(ext));
        }
    }
    bool includes(std::string const& name) const {
        if (!fits_short_name(name)) return false;
        auto ext = short_extension(name);
        return any || extensions.contains(ext) || (!extensions.empty() &&
            std::any_of(ext.begin(), ext.end(), [](unsigned char c) { return c >= 128; }));
    }
};
// Only a positive decimal tail can be assigned as an 8.3 ordinal.
bool numbered_short_name(std::string_view name)
{
    auto base = name.substr(0, name.find('.'));
    auto const at = base.rfind('~');
    if (at == base.npos) return false;
    auto digits = base.substr(at + 1);
    return !digits.empty() && digits.front() != '0' && digits.find_first_not_of("0123456789") == digits.npos;
}

// Once the native generator starts hashing, which long name receives the
// hash depends on competing workers. VFAT can also use time in that hash.
std::optional<std::string> hashed_short_family(std::string const& name)
{
    if (!numbered_short_name(name)) return {};
    auto const dot = name.find('.');
    auto const at = name.rfind('~', dot);
    if (at < 4 || name.substr(at - 4, 4).find_first_not_of("0123456789abcdefABCDEF") != name.npos) return {};
    return ascii_lower(name.substr(0, at - 4) + (dot == name.npos ? "" : name.substr(dot)));
}

using ProbeId = std::array<uint64_t, 3>;
ProbeId probe_id(io::Stat const& info)
{
#ifdef _WIN32
    return {info.st_dev, info.st_ino, info.st_ino_high};
#else
    return {uint64_t(info.st_dev), uint64_t(info.st_ino), 0};
#endif
}

template<class Project, class Remember, class Lookup> void check_short_names(fs::path const& parent,
    std::map<std::string, std::string> const& missing, Project project, Remember remember, Lookup lookup)
{
    std::vector<std::string const*> candidates;
    std::set<std::string> numbered_extensions;
    bool non_ascii_extension = false;
    for (auto const& [name, key] : missing) if (fits_short_name(name)) {
        candidates.push_back(&name);
        if (numbered_short_name(name)) {
            auto extension = short_extension(name);
            non_ascii_extension |= std::any_of(extension.begin(), extension.end(), [](unsigned char c) { return c >= 128; });
            numbered_extensions.insert(std::move(extension));
        }
    }
    if (candidates.empty() || missing.size() < 2) return;
    std::vector<std::pair<std::string const*, std::string>> sources;
    for (auto const& [name, key] : missing) {
        check_plot_cancelled();
        auto alias = project(name);
        if (!alias.empty() && ascii_lower(alias) != ascii_lower(name) &&
            (non_ascii_extension || numbered_extensions.contains(short_extension(alias)) || !numbered_short_name(alias)))
            sources.emplace_back(&name, std::move(alias));
    }
    // Keep only assigned short entries in the probe. An explicit short
    // output never occupies an ordinal ahead of the workers that can claim
    // it. Import a real occupied ordinal when the native generator reaches it.
    if (sources.empty()) return;
    std::map<ProbeId, std::string const*> owners;
    std::set<std::string> hashed;
    auto reject = [&](std::string const& name) {
        throw std::invalid_argument("duplicate batch output or working path through a native short name: " +
            io::path_text(parent / io::native_path(name)));
    };
    for (auto const& [source, first] : sources) {
        if (auto id = lookup(*source); id && owners.contains(*id)) reject(*source);
        auto alias = first;
        if (non_ascii_extension || numbered_extensions.contains(short_extension(first))) {
            for (;;) {
                check_plot_cancelled();
                if (lookup(alias)) {
                    alias = project(*source);
                    if (alias.empty() || lookup(alias)) throw std::runtime_error("cannot resolve native batch short name: " + *source);
                }
                if (alias != first) {
                    if (auto family = hashed_short_family(alias)) hashed.insert(*family);
                }
                io::Stat info{};
                auto const actual = parent / io::native_path(alias);
                if (io::inspect_link(actual, &info, io::FileUse::ordinary)) {
                    if (errno != ENOENT) throw fs::filesystem_error("inspect occupied batch short name", actual, {errno, std::generic_category()});
                    break;
                }
                remember(alias);
            }
        }
        auto id = lookup(alias);
        if (!id) id = remember(alias);
        owners.try_emplace(*id, source);
    }
    for (auto const* name : candidates) {
        if (auto id = lookup(*name)) {
            auto const owner = owners.find(*id);
            if (owner != owners.end() && *owner->second != *name) reject(*name);
        }
        if (auto family = hashed_short_family(*name); family && hashed.contains(*family)) reject(*name);
    }
}
#endif

#ifdef __linux__
// The kernel's Unicode table and even the treatment of ill-formed names
// depend on the volume. Compare in a directory inheriting its naming rules.
template<class Visit> void with_name_probe(fs::path const& directory, bool folded, bool fat, Visit visit)
{
    auto pattern = io::path_text(directory / ".xchplot2-names-XXXXXX");
    if (!::mkdtemp(pattern.data()))
        throw fs::filesystem_error("compare batch filenames", directory, {errno, std::generic_category()});
    struct Probe {
        std::string const& path;
        int fd = -1;
        struct stat identity{};
        bool active = true;
        std::vector<std::string> created;
        int clear() noexcept {
            active = false;
            int error = 0;
            if (fd >= 0) {
                for (auto const& name : created)
                    if (::unlinkat(fd, name.c_str(), 0) && !error) error = errno;
                bool const flushed = created.empty() || !io::flush(fd, io::FileUse::ordinary);
                if (!flushed && !error) error = errno;
                if (::close(fd) && !error) error = errno;
                fd = -1;
                if (!flushed) return error;
            }
            struct stat current{};
            if (::lstat(path.c_str(), &current)) return errno == ENOENT ? error : errno;
            if (!io::same_file(identity, current)) return ESTALE;
            if (::rmdir(path.c_str()) && !error) error = errno;
            return error;
        }
        ~Probe() { if (active) (void)clear(); }
    } probe{pattern};
    struct stat held{};
    if (::lstat(pattern.c_str(), &probe.identity) || !S_ISDIR(probe.identity.st_mode) ||
        probe.identity.st_uid != ::geteuid() || (probe.identity.st_mode & (fat ? 0022 : 0077)) ||
        (probe.identity.st_mode & 0700) != 0700)
        throw std::runtime_error("invalid native filename comparison directory: " + pattern);
    probe.fd = ::open(pattern.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (probe.fd < 0 || ::fstat(probe.fd, &held) || !io::same_file(held, probe.identity) ||
        (folded && !group_grow::farm_metadata_detail::casefold_directory(pattern)))
        throw std::runtime_error("cannot inspect native filename comparison directory: " + pattern);
    visit(probe);
    if (int const error = probe.clear()) throw fs::filesystem_error("finish batch filename comparison directory", pattern, {error, std::generic_category()});
}

enum class NameProbeOrder { normal, long_first, short_first };

template<class Probe> void probe_missing_names(Probe& probe, fs::path const& directory,
    std::map<std::string, std::string>& names, NameProbeOrder order)
{
    std::map<ino_t, std::string> entries;
    probe.created.reserve(names.size());
    auto compare = [&](std::string const& name, std::string& key) {
        check_plot_cancelled();
        int const fd = ::openat(probe.fd, name.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (fd >= 0) {
            probe.created.push_back(name);
            if (::close(fd)) throw fs::filesystem_error("close batch filename comparison", directory / name, {errno, std::generic_category()});
        } else if (errno != EEXIST) throw fs::filesystem_error("compare batch filename", directory / name, {errno, std::generic_category()});
        struct stat info{};
        if (::fstatat(probe.fd, name.c_str(), &info, AT_SYMLINK_NOFOLLOW))
            throw fs::filesystem_error("inspect batch filename", directory / name, {errno, std::generic_category()});
        key = entries.try_emplace(info.st_ino, name).first->second;
    };
    auto ordered = [&](auto first, auto last, bool compact_first) {
        for (bool compact : {compact_first, !compact_first})
            for (auto it = first; it != last; ++it)
                if (fits_short_name(it->first) == compact) compare(it->first, it->second);
    };
    if (order == NameProbeOrder::long_first) ordered(names.begin(), names.end(), false);
    else if (order == NameProbeOrder::short_first) ordered(names.rbegin(), names.rend(), true);
    else for (auto& [name, key] : names) compare(name, key);
}

// One file at a time gives the native unoccupied short name, even when the
// ultimate directory already contains entries with the same prefix.
template<class Probe> std::string fat_short_name(Probe& probe, std::string const& name)
{
    int const fd = ::openat(probe.fd, name.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) throw fs::filesystem_error("compare batch filename", name, {errno, std::generic_category()});
    probe.created.push_back(name);
    struct stat held{};
    int const inspected = ::fstat(fd, &held);
    if (::close(fd) || inspected || ::lseek(probe.fd, 0, SEEK_SET) < 0)
        throw fs::filesystem_error("inspect batch short name", name, {errno, std::generic_category()});
    std::string alias;
    for (;;) {
        struct __fat_dirent entry[2]{};
        if (::ioctl(probe.fd, VFAT_IOCTL_READDIR_BOTH, entry) < 0)
            throw fs::filesystem_error("inspect batch short name", name, {errno, std::generic_category()});
        if (!entry[0].d_reclen) break;
        if (entry[1].d_reclen) {
            struct stat candidate{};
            if (::fstatat(probe.fd, entry[1].d_name, &candidate, AT_SYMLINK_NOFOLLOW))
                throw fs::filesystem_error("inspect batch short name", name, {errno, std::generic_category()});
            if (io::same_file(held, candidate)) { alias = entry[0].d_name; break; }
        }
    }
    if (::unlinkat(probe.fd, name.c_str(), 0))
        throw fs::filesystem_error("remove batch filename comparison", name, {errno, std::generic_category()});
    probe.created.pop_back();
    return alias;
}
#elif defined(_WIN32)
std::optional<WIN32_FIND_DATAW> windows_entry(fs::path const& path)
{
    WIN32_FIND_DATAW entry{};
    auto const search = ::FindFirstFileW(private_storage_path(path).c_str(), &entry);
    if (search == INVALID_HANDLE_VALUE) {
        auto const error = ::GetLastError();
        if (error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND) return {};
        throw fs::filesystem_error("inspect batch filename", path, {int(error), std::system_category()});
    }
    ::FindClose(search);
    return entry;
}

void windows_names(fs::path const& directory, fs::path const& parent, std::map<std::string, std::string>& names,
    bool sensitive, bool compare_missing)
{
    auto less = [sensitive](fs::path const& a, fs::path const& b) {
        return ::CompareStringOrdinal(a.c_str(), -1, b.c_str(), -1, !sensitive) == CSTR_LESS_THAN;
    };
    std::set<fs::path, decltype(less)> spellings(less);
    std::map<std::string, std::string> missing;
    auto const limit = group_grow::publication::component_limit(directory);
    for (auto& [name, key] : names) {
        auto part = io::native_path(name);
        if (part.native().find(L':') != part.native().npos)
            throw std::invalid_argument("alternate data streams are not supported: " + name);
        validate_batch_output_name(name); // FindFirstFile interprets wildcards.
        if (part.native().size() > limit) { key = name; continue; }
        auto const entry = parent == directory ? windows_entry(parent / part) : std::nullopt;
        if (entry) part = entry->cFileName;
        else missing.emplace(name, name);
        key = io::path_text(*spellings.insert(std::move(part)).first);
    }
    if (!compare_missing || missing.size() < 2) return;
    ShortNameExtensions const possible(missing);
    if (std::none_of(missing.begin(), missing.end(), [&](auto const& entry) { return possible.includes(entry.first); })) return;

    // The long probe directory itself reveals whether this volume currently
    // assigns short names. A volume can retain old aliases after disabling
    // new ones, so existing entries above always used the native lookup.
    std::random_device random;
    auto const probe = directory / ("xchplot2-names-" + std::to_string(random()) + "-" + std::to_string(random()));
    auto const storage = private_storage_path(probe, true);
    group_grow::farm::inventory_detail::Handle volume(io::open_file(directory, io::read_only | io::directory | io::no_follow, 0600, io::FileUse::ordinary));
    DestinationStorageOwner owner(directory);
    PrivateFileSecurity security(false, owner.sid() != nullptr);
    if (!::CreateDirectoryW(storage.c_str(), persistent_file_acls(io::handle(volume.fd)) ? &security.attributes : nullptr))
        throw fs::filesystem_error("create batch filename comparison", probe, {int(::GetLastError()), std::system_category()});
    HANDLE pin = ::CreateFileW(storage.c_str(), DELETE | FILE_READ_ATTRIBUTES | READ_CONTROL,
        FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
        FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
    if (pin == INVALID_HANDLE_VALUE) {
        auto const error = ::GetLastError(); ::RemoveDirectoryW(storage.c_str());
        throw fs::filesystem_error("open batch filename comparison directory", probe, {int(error), std::system_category()});
    }
    struct Close { HANDLE file; ~Close() { ::CloseHandle(file); } } guard{pin};
    validate_private_file_handle(pin, true, false, OutputAccess::destination, owner.sid());
    auto const witness = windows_entry(probe);
    if (!witness) throw std::runtime_error("cannot identify batch filename comparison directory: " + io::path_text(probe));
    if (!*witness->cAlternateFileName) return;
    std::vector<HANDLE> markers;
    struct Markers { std::vector<HANDLE>& files; ~Markers() { for (auto file : files) ::CloseHandle(file); } } cleanup{markers};
    auto lookup = [&](std::string const& name) -> std::optional<ProbeId> {
        io::Stat info{};
        auto const path = probe / io::native_path(name);
        if (!io::inspect_link(path, &info, io::FileUse::ordinary)) return probe_id(info);
        if (errno == ENOENT) return {};
        throw fs::filesystem_error("inspect batch filename comparison", path, {errno, std::generic_category()});
    };
    check_short_names(parent, missing, [&](std::string const& name) {
        auto const file = probe / io::native_path(name);
        Close temporary{create_storage_file_handle(file, FILE_READ_ATTRIBUTES | DELETE, CREATE_NEW, FILE_FLAG_DELETE_ON_CLOSE,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, OutputAccess::destination)};
        auto const entry = windows_entry(file);
        if (!entry) throw std::runtime_error("cannot identify batch filename comparison: " + io::path_text(file));
        return io::path_text(entry->cAlternateFileName);
    }, [&](std::string const& name) {
        markers.push_back(create_storage_file_handle(probe / io::native_path(name), FILE_READ_ATTRIBUTES | DELETE,
            CREATE_NEW, FILE_FLAG_DELETE_ON_CLOSE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, OutputAccess::destination));
        return lookup(name).value();
    }, lookup);
}
#endif


#ifdef __linux__
void native_names(fs::path const& directory, fs::path const& parent, std::map<std::string, std::string>& names,
    bool folded, bool compare_missing, bool fat, bool opaque)
{
    std::map<std::pair<dev_t, ino_t>, std::string> existing;
    std::map<std::string, std::string> missing;
    bool unicode = false, probe = false;
    std::set<std::string> ascii_names;
    auto ascii = [](std::string const& name) { return std::all_of(name.begin(), name.end(), [](unsigned char c) { return c < 128; }); };
    size_t const limit = group_grow::publication::component_limit(directory);
    for (auto& [name, key] : names) {
        // A reserved traditional suffix may itself exceed the component limit.
        if (name.size() > limit) { key = name; continue; }
        struct stat info{};
        if (parent == directory && !::lstat((directory / name).c_str(), &info)) {
            if (S_ISDIR(info.st_mode) || info.st_nlink == 1) {
                key = existing.try_emplace(std::pair{info.st_dev, info.st_ino}, name).first->second;
                continue;
            }
        } else if (parent == directory && errno != ENOENT) throw fs::filesystem_error("inspect batch filename", directory / name, {errno, std::generic_category()});
        auto& key_name = missing[name]; key_name = name;
        if (name.ends_with('.')) probe = true;
        if (ascii(name)) {
            for (char& c : key_name) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
            if (!folded) {
                if (!ascii_names.insert(key_name).second) probe = true;
                key_name = name;
            }
        } else unicode = true;
    }
    if (unicode && compare_missing) {
        // Most jobs need only the in-memory ASCII comparison. Bound the
        // candidate search for large Unicode manifests by indexing their
        // distinct missing components once using native lookup.
        size_t comparisons = 0;
        for (auto it = missing.begin(); it != missing.end() && !probe; ++it) if (!ascii(it->first)) {
            for (auto const& [other, key] : missing) {
                if (it->first == other) continue;
                if (++comparisons / missing.size() >= 4 || group_grow::publication::possible_case_alias(it->first, other)) {
                    probe = true; break;
                }
            }
        }
    }
    if (!compare_missing) {
        for (auto& [name, key] : missing) names.at(name) = std::move(key);
        return;
    }
    std::optional<ShortNameExtensions> possible;
    if ((fat || opaque) && missing.size() > 1) possible.emplace(missing);
    bool const short_names = possible && std::any_of(missing.begin(), missing.end(),
        [&](auto const& entry) { return possible->includes(entry.first); });
    if (probe || short_names) with_name_probe(directory, folded, fat, [&](auto& files) {
        files.created.reserve(missing.size());
        auto reset = [&] {
            for (auto const& name : files.created)
                if (::unlinkat(files.fd, name.c_str(), 0)) throw fs::filesystem_error("remove batch filename comparison", name, {errno, std::generic_category()});
            files.created.clear();
        };
        bool enumerates = fat;
        if (opaque && short_names) {
            struct __fat_dirent entry[2]{};
            enumerates = ::ioctl(files.fd, VFAT_IOCTL_READDIR_BOTH, entry) >= 0;
            if (!enumerates && errno != ENOTTY && errno != EOPNOTSUPP && errno != EINVAL && errno != ENOSYS)
                throw fs::filesystem_error("inspect native short-name support", directory, {errno, std::generic_category()});
        }
        if (short_names && enumerates) {
            auto lookup = [&](std::string const& name) -> std::optional<ProbeId> {
                struct stat info{};
                if (!::fstatat(files.fd, name.c_str(), &info, AT_SYMLINK_NOFOLLOW)) return probe_id(info);
                if (errno == ENOENT) return {};
                throw fs::filesystem_error("inspect batch filename comparison", parent / name, {errno, std::generic_category()});
            };
            check_short_names(parent, missing, [&](auto const& name) { return fat_short_name(files, name); },
                [&](std::string const& name) {
                    int fd = ::openat(files.fd, name.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW | O_CLOEXEC, 0600);
                    if (fd < 0) throw fs::filesystem_error("reserve batch short name", parent / name, {errno, std::generic_category()});
                    files.created.push_back(name);
                    if (::close(fd)) throw fs::filesystem_error("close batch filename comparison", parent / name, {errno, std::generic_category()});
                    return lookup(name).value();
                }, lookup);
            reset();
        }
        if (probe || (short_names && !enumerates)) probe_missing_names(files, directory, missing,
            short_names && !enumerates ? NameProbeOrder::long_first : NameProbeOrder::normal);
        if (short_names && !enumerates) {
            // Even a compact primary can acquire another compact spelling
            // (e.g. ab+c.txt -> AB_C.TXT). Try compact names in the opposite
            // order and reject matches that depended on which name came first.
            reset();
            auto reversed = missing;
            probe_missing_names(files, directory, reversed, NameProbeOrder::short_first);
            for (auto const& [name, key] : reversed) if (missing.at(name) != missing.at(key) || key != reversed.at(missing.at(name)))
                throw std::invalid_argument("duplicate batch output or working path through a native short name: " + io::path_text(parent / name));
            // A remote or userspace driver can hide its secondary directory
            // entries. Native lookup above tests the long-first order. An
            // occupied ordinal or a hashed tail may still depend on history
            // that this driver cannot enumerate in a comparison directory.
            for (auto const& [name, key] : missing) if (name.find('~') != name.npos && key == name && possible->includes(name))
                throw std::invalid_argument("the destination does not expose its generated short names. "
                    "Choose a filename without '~' for " + io::path_text(parent / name));
        }
    });
    for (auto& [name, key] : missing) names.at(name) = std::move(key);
}
#endif

// The deepest existing parent supplies lookup semantics for new subdirectories.
// Intern its components together, including aliases reached through mount paths.
struct BatchPathNames {
    std::map<fs::path, fs::path> keys;
    BatchPathNames(std::set<fs::path> const& paths, std::set<fs::path> const& requested)
    {
#if defined(__linux__) || defined(_WIN32)
        struct Scope {
            fs::path directory;
            std::vector<std::pair<fs::path, fs::path>> members;
            bool compare_missing = false;
            bool folded = false;
            bool bytewise = false;
            bool fat = false;
            bool opaque = false;
        };
        std::map<std::array<uint64_t, 3>, Scope> scopes;
        std::map<fs::path, Scope*> parents;
        auto scope = [&](fs::path const& parent) -> Scope* {
            auto [cached, fresh] = parents.try_emplace(parent, nullptr);
            if (!fresh) return cached->second;
            io::Stat info{};
            bool bytewise = false;
#ifdef __linux__
            {
                auto const folded = group_grow::farm_metadata_detail::casefold_directory_flag(parent);
                struct statfs volume{};
                if (::statfs(parent.c_str(), &volume)) throw fs::filesystem_error("inspect batch filesystem", parent, {errno, std::generic_category()});
                auto const type = uint32_t(volume.f_type);
                if (folded && !*folded) {
                    // These local filesystems expose directory folding via
                    // FS_CASEFOLD_FL or use bytewise names. Other drivers
                    // have different flags or can defer lookup to a server.
                    bytewise = type == EXT4_SUPER_MAGIC || type == F2FS_SUPER_MAGIC || type == BTRFS_SUPER_MAGIC ||
                        type == TMPFS_MAGIC;
                }
                if (io::inspect_path(parent, &info)) throw fs::filesystem_error("inspect batch directory", parent, {errno, std::generic_category()});
                auto& result = scopes[{uint64_t(info.st_dev), uint64_t(info.st_ino), 0}];
                result.folded = folded.value_or(false);
                result.fat = type == MSDOS_SUPER_MAGIC;
                // exFAT stores a single long filename. OverlayFS uses ordinary
                // or Unicode-casefolded lookups for new entries. Both can still
                // need the native case and trailing-dot comparisons above.
                result.opaque = !result.fat && type != io::exfat_magic && type != OVERLAYFS_SUPER_MAGIC &&
                    group_grow::farm_metadata_detail::may_have_short_names(type);
#else
            {
                HANDLE const file = ::CreateFileW(private_storage_path(parent, true).c_str(), FILE_READ_ATTRIBUTES,
                    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
                if (file == INVALID_HANDLE_VALUE) throw fs::filesystem_error("inspect batch directory", parent, {int(::GetLastError()), std::system_category()});
                struct Close { HANDLE file; ~Close() { ::CloseHandle(file); } } close{file};
                FILE_CASE_SENSITIVE_INFO sensitive{};
                if (::GetFileInformationByHandleEx(file, FILE_INFO_BY_HANDLE_CLASS(23), &sensitive, sizeof(sensitive))) {
                    bytewise = sensitive.Flags & FILE_CS_FLAG_CASE_SENSITIVE_DIR;
                } else {
                    auto const error = ::GetLastError();
                    if (error != ERROR_INVALID_FUNCTION && error != ERROR_NOT_SUPPORTED && error != ERROR_INVALID_PARAMETER)
                        throw fs::filesystem_error("inspect batch directory case sensitivity", parent, {int(error), std::system_category()});
                }
                if (io::inspect_handle(file, &info, io::FileUse::ordinary))
                    throw fs::filesystem_error("inspect batch directory", parent, {errno, std::generic_category()});
                auto& result = scopes[{info.st_dev, info.st_ino, info.st_ino_high}];
#endif
                if (result.directory.empty()) result.directory = parent;
                result.bytewise = bytewise;
                cached->second = &result;
            }
            return cached->second;
        };
        for (auto const& path : paths) {
            auto parent = storage_parent_path(path), relative = path.filename();
            if (parent == path) continue;
            for (;;) {
                auto next = storage_parent_path(parent);
                if (parent == next || fs::exists(private_storage_path(parent, true))) break;
                relative = parent.filename() / relative; parent = std::move(next);
            }
            if (auto* group = scope(parent)) {
                // Even a bytewise directory can be reached through multiple
                // mount paths or through a case-folded ancestor.
#ifdef __linux__
                if (group->bytewise) {
                    if (parent != group->directory) keys.emplace(path, group->directory / relative);
                    continue;
                }
#endif
                group->members.emplace_back(path, std::move(relative));
                // With every requested entry present, an absent working name
                // cannot overlap it. Equal names with the same reserved suffix
                // already have equal targets. Keep completed-job resume read-only.
                if (!group->compare_missing && requested.contains(path)) {
                    io::Stat info{};
                    group->compare_missing = io::inspect_link(path, &info, io::FileUse::ordinary) != 0;
                }
            }
        }
        for (auto& [id, group] : scopes) {
            // Each projected directory starts empty and has its own short
            // names. Merge its possible spellings before comparing children.
            struct Cursor { fs::path const* path; fs::path::iterator part, end; };
            std::map<fs::path, std::vector<Cursor>> parents;
            for (auto const& [path, relative] : group.members)
                parents[group.directory].push_back({&path, relative.begin(), relative.end()});
            while (!parents.empty()) {
                auto node = parents.extract(parents.begin());
                auto const& parent = node.key();
                std::map<std::string, std::string> components;
                for (auto const& cursor : node.mapped()) components.try_emplace(io::path_text(*cursor.part));
#ifdef __linux__
                native_names(group.directory, parent, components, group.folded, group.compare_missing, group.fat, group.opaque);
#else
                windows_names(group.directory, parent, components, group.bytewise, group.compare_missing);
#endif
                for (auto cursor : node.mapped()) {
                    auto key = parent / io::native_path(components.at(io::path_text(*cursor.part)));
                    if (++cursor.part == cursor.end) keys.emplace(*cursor.path, std::move(key));
                    else parents[std::move(key)].push_back(cursor);
                }
            }
        }
#else
        (void)paths; (void)requested;
#endif
    }
    fs::path const& operator()(fs::path const& path) const
    {
        auto const found = keys.find(path);
        return found == keys.end() ? path : found->second;
    }
};

void check_batch_paths(std::vector<BatchEntry> const& entries, fs::path const& manifest = {})
{
    std::set<fs::path> names, directories, requested;
    group_grow::publication::ManifestIndexes indexes;
#ifdef __linux__
    std::map<fs::path, bool> uncertain_directories;
#endif
    std::vector<std::pair<fs::path, fs::path>> outputs;
    std::vector<fs::path> retired_prefixes;
    auto add_parents = [&](fs::path path) {
        while (!path.empty() && directories.insert(path).second) path = storage_parent_path(path);
    };
    auto output_pair = [&](fs::path const& named, fs::path const& resolved) {
        names.insert(named); names.insert(resolved);
        outputs.emplace_back(named, resolved);
    };
    for (auto const& entry : entries) {
        check_plot_cancelled();
        auto const directory = resolved_batch_path(io::native_path(entry.out_dir));
        auto const named = (directory / io::native_path(entry.out_name)).make_preferred();
        auto const output = resolved_batch_path(named);
        requested.insert(named); requested.insert(output);
        add_parents(directory);
        output_pair(named, output);
#ifdef __linux__
        auto [uncertain, first] = uncertain_directories.try_emplace(directory, false);
        if (first && !fs::exists(directory))
            uncertain->second = !group_grow::farm_metadata_detail::casefold_directory_flag(directory).has_value();
#endif
        // Ordinary writers also check this sibling before replacing a plot.
        auto reserve_work = [&](std::string_view suffix, std::string_view private_name) {
            auto legacy = named;
            legacy += suffix;
#ifdef __linux__
            // A writable, search-only ancestor can create a directory while
            // denying the flag lookup. Reserve both possible inherited layouts.
            if (uncertain->second) {
                auto const selected = group_grow::publication::work_directory(named) / private_name;
                output_pair(legacy, selected);
                auto const old = directory / group_grow::farm_metadata_detail::group_work_directory / named.filename() / private_name;
                if (old != selected) output_pair(old, old);
                return;
            }
#endif
            auto const use = entry.grouped ? io::FileUse::group : io::FileUse::ordinary;
            output_pair(legacy, io::native_path(group_grow::publication::reserved_sibling(named, suffix, private_name, use, indexes)));
        };
        reserve_work(".partial", "group.partial");
        if (entry.grouped) {
            reserve_work(".external", "external");
            auto prefix = named;
            prefix += group_grow::publication::retired_suffix;
            retired_prefixes.push_back(std::move(prefix));
        }
    }
    if (!manifest.empty()) { names.insert(manifest); requested.insert(manifest); add_parents(manifest.parent_path()); }
    names.insert(directories.begin(), directories.end());
    requested.insert(directories.begin(), directories.end());
    // Compare whole native components at the retirement delimiter. Unicode
    // folding can change the byte length of the target portion of the name.
    std::vector<std::pair<fs::path, fs::path>> candidates;
    auto retired_candidates = [&](fs::path const& path, std::string const& name) {
        for (auto pos = name.find('-'); pos != name.npos; pos = name.find('-', pos + 1)) {
            auto const part = std::string_view(name).substr(0, pos + 1);
            auto const last = part.rfind('.');
            if (last == part.npos || !last) continue;
            auto const start = part.rfind('.', last - 1);
            if (start != part.npos && group_grow::publication::possible_case_alias(part.substr(start), group_grow::publication::retired_suffix))
                candidates.emplace_back(path.parent_path() / io::native_path(name.substr(0, pos + 1)), path);
        }
    };
#ifdef __linux__
    std::map<fs::path, std::map<ProbeId, fs::path>> short_holders;
#endif
    if (!retired_prefixes.empty()) for (auto const& path : names) {
        auto const name = io::path_text(path.filename());
        retired_candidates(path, name);
#if defined(__linux__) || defined(_WIN32)
        if (fits_short_name(name) && short_extension(name) == "ret") {
#ifdef _WIN32
            validate_batch_output_name(name);
            if (auto entry = windows_entry(path)) retired_candidates(path, io::path_text(entry->cFileName));
#else
            io::Stat info{};
            if (!io::inspect_link(path, &info)) short_holders[path.parent_path()].try_emplace(probe_id(info), path);
#endif
        }
#endif
    }
#ifdef __linux__
    for (auto const& [parent, aliases] : short_holders) {
        struct statfs volume{};
        if (::statfs(parent.c_str(), &volume)) throw fs::filesystem_error("inspect batch filesystem", parent, {errno, std::generic_category()});
        if (!group_grow::farm_metadata_detail::may_have_short_names(uint32_t(volume.f_type))) continue;
        for_each_private_entry(parent, [&](fs::path const& file) {
            auto const name = io::path_text(file);
            if (name.find('-') == name.npos) return;
            io::Stat info{};
            if (io::inspect_link(parent / file, &info)) throw fs::filesystem_error("inspect retired batch filename", parent / file, {errno, std::generic_category()});
            if (auto alias = aliases.find(probe_id(info)); alias != aliases.end()) retired_candidates(alias->second, name);
        });
    }
#endif
    if (!candidates.empty()) {
        for (auto const& [prefix, path] : candidates) { names.insert(prefix); requested.insert(prefix); }
        names.insert(retired_prefixes.begin(), retired_prefixes.end());
        requested.insert(retired_prefixes.begin(), retired_prefixes.end());
    }
    // Every retirement token has the same length and short extension. Include
    // a physical spelling when asking the volume which short name it assigns.
    for (auto holder : retired_prefixes) {
        holder += std::string(64, '0');
        names.insert(std::move(holder));
    }
    BatchPathNames key(names, requested);
    std::set<fs::path> occupied, prefixes;
    auto reserve = [&](fs::path const& path) {
        std::error_code ec;
        if (!manifest.empty() && (key(path) == key(manifest) ||
            fs::equivalent(private_storage_path(path), private_storage_path(manifest), ec)))
            throw std::invalid_argument("plot output and job manifest share a path: " + io::path_text(path));
        if (!occupied.insert(key(path)).second)
            throw std::invalid_argument("duplicate batch output or working path: " + io::path_text(path));
    };
    for (auto const& [named, resolved] : outputs) {
        reserve(named);
        if (key(named) != key(resolved)) reserve(resolved);
    }
    if (!manifest.empty()) occupied.insert(key(manifest));
    for (auto const& directory : directories) if (occupied.contains(key(directory)))
        throw std::invalid_argument("batch output or working path is also a required directory: " + io::path_text(directory));
    for (auto const& prefix : retired_prefixes) prefixes.insert(key(prefix));
    for (auto const& [prefix, path] : candidates) if (prefixes.contains(key(prefix)))
        throw std::invalid_argument("batch output overlaps a retired group checkpoint: " + io::path_text(path));
}

bool parse_hex(std::string_view s, std::vector<uint8_t>& out)
{
    if (s.size() % 2) return false;
    auto val = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    out.clear();
    out.reserve(s.size() / 2);
    for (size_t i = 0; i < s.size(); i += 2) {
        int hi = val(s[i]), lo = val(s[i + 1]);
        if (hi < 0 || lo < 0) return false;
        out.push_back(uint8_t((hi << 4) | lo));
    }
    return true;
}

bool parse_hex_array32(std::string const& s, std::array<uint8_t, 32>& out)
{
    std::vector<uint8_t> tmp;
    if (!parse_hex(s, tmp) || tmp.size() != 32) return false;
    std::copy(tmp.begin(), tmp.end(), out.begin());
    return true;
}

using ManifestHandle = group_grow::farm::inventory_detail::Handle;

ManifestHandle open_owned_manifest(fs::path const& path, bool require_private = false)
{
    auto fail = [&] { throw std::runtime_error("cannot open manifest: " + io::path_text(path)); };
#ifdef _WIN32
    // The owner of a generated manifest can read its owner SID even when
    // denied file data. Its protected DACL denies READ_CONTROL to other users.
    auto const name = private_storage_path(path);
    auto open_owned = [&](DWORD flags) -> ManifestHandle {
        flags |= FILE_FLAG_BACKUP_SEMANTICS;
        HANDLE metadata = ::CreateFileW(name.c_str(), READ_CONTROL, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr, OPEN_EXISTING, flags, nullptr);
        if (metadata == INVALID_HANDLE_VALUE) {
            if (::GetLastError() == ERROR_ACCESS_DENIED) return {};
            fail();
        }
        struct Close { HANDLE file; ~Close() { ::CloseHandle(file); } } close{metadata};
        PSID owner = nullptr; PSECURITY_DESCRIPTOR descriptor = nullptr;
        DWORD const result = ::GetSecurityInfo(metadata, SE_FILE_OBJECT, OWNER_SECURITY_INFORMATION, &owner, nullptr, nullptr, nullptr, &descriptor);
        struct Release { PSECURITY_DESCRIPTOR value; ~Release() { if (value) ::LocalFree(value); } } release{descriptor};
        if (result != ERROR_SUCCESS || !owner) fail();
        static PrivateFileSecurity const user;
        if (!::EqualSid(owner, user.sid())) return {};
        HANDLE file = ::ReOpenFile(metadata, GENERIC_READ, FILE_SHARE_READ, flags | FILE_FLAG_OVERLAPPED);
        if (file == INVALID_HANDLE_VALUE) fail();
        int const fd = ::_open_osfhandle(reinterpret_cast<intptr_t>(file), _O_RDONLY | _O_BINARY);
        if (fd < 0) { ::CloseHandle(file); fail(); }
        return ManifestHandle(fd);
    };
    auto held = open_owned(FILE_FLAG_OPEN_REPARSE_POINT);
    if (held.fd >= 0) {
        FILE_ATTRIBUTE_TAG_INFO attributes{};
        if (!::GetFileInformationByHandleEx(io::handle(held.fd), FileAttributeTagInfo, &attributes, sizeof(attributes))) fail();
        // The owned entry stays pinned against replacement while opening its target.
        if (attributes.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) held = open_owned(0);
    }
    if (held.fd < 0) return {};
#else
    io::Stat entry{};
    if (io::inspect_link(path, &entry)) fail();
    if (entry.st_uid != ::geteuid()) return {};
    if (S_ISLNK(entry.st_mode) && io::inspect_path(path, &entry)) fail();
    if (entry.st_uid != ::geteuid()) return {};
    if (!io::is_regular(entry.st_mode)) fail();
    int const fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) fail();
    ManifestHandle held(fd);
#endif
    io::Stat actual{};
    if (io::inspect_fd(held.fd, &actual, io::FileUse::ordinary) || !io::is_regular(actual.st_mode)) fail();
#ifdef _WIN32
    if (require_private) validate_private_file_handle(io::handle(held.fd), false);
#else
    if (actual.st_uid != ::geteuid()) return {};
    if (!io::same_file(entry, actual)) fail();
    if (require_private && (actual.st_mode & 0077))
        throw PrivateStorageUnavailable("existing private job manifest is accessible to other users: " + io::path_text(path));
#endif
    return held;
}

// Keep the owner-checked file open throughout parsing in a shared directory.
class ManifestInput : public std::streambuf
{
    int fd_;
    io::Offset offset_ = 0;
    char buffer_[8192];
    int_type underflow() override
    {
        io::Count count;
        do { count = io::read_at(fd_, buffer_, sizeof(buffer_), offset_); } while (count < 0 && errno == EINTR);
        if (count < 0) throw std::runtime_error("failed to read job manifest");
        if (!count) return traits_type::eof();
        offset_ += count; setg(buffer_, buffer_, buffer_ + count);
        return traits_type::to_int_type(*gptr());
    }
public:
    explicit ManifestInput(int fd) : fd_(fd) {}
};

} // namespace

void check_unique_batch_outputs(std::vector<BatchEntry> const& entries)
{
    check_batch_paths(entries);
}

static std::vector<BatchEntry> read_manifest(std::istream& in, std::string const& path, bool* saved_plot_job, std::optional<std::string>* seed_owner)
{
    if (saved_plot_job) *saved_plot_job = false;
    if (seed_owner) seed_owner->reset();
    auto const name = io::native_path(path);
    auto const manifest = resolved_batch_path(name);

    std::vector<BatchEntry> out;
    std::string line;
    std::optional<std::string> owner, collection_rows;
    size_t line_no = 0;
    auto location = [&] { return path + ": manifest line " + std::to_string(line_no) + ": "; };
    while (std::getline(in, line)) {
        check_plot_cancelled();
        ++line_no;
        auto const first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) continue;
        if (line[first] == '#') {
            auto const comment = std::string_view(line).substr(first, line.find_last_not_of(" \t\r") - first + 1);
            if (saved_plot_job && out.empty() && comment == plot_job_header) *saved_plot_job = true;
            if (comment.starts_with(collection_rows_header)) {
                if (!out.empty() || collection_rows) throw std::invalid_argument("invalid collection row count in " + path);
                collection_rows = comment.substr(collection_rows_header.size());
            }
            if (comment == local_seed_header) {
                if (!out.empty() || owner) throw std::invalid_argument("invalid seed scope in job manifest: " + path);
                owner.emplace();
            } else if (comment.starts_with(seed_owner_header) &&
                (comment.size() == seed_owner_header.size() || comment[seed_owner_header.size()] == ' ')) {
                auto encoded = comment.substr(seed_owner_header.size());
                if (!encoded.empty()) encoded.remove_prefix(1);
                std::vector<uint8_t> bytes;
                if (!out.empty() || owner || encoded.size() > 256 || !parse_hex(encoded, bytes) || bytes.empty())
                    throw std::invalid_argument("invalid seed owner in job manifest: " + path);
                owner.emplace(bytes.begin(), bytes.end());
            }
            continue;
        }
        std::istringstream is(line);
        BatchEntry e;
        std::string format_s, group_id_s, memo_s;
        if (!(is >> e.k >> e.strength >> e.plot_index >> e.collection
                 >> format_s >> group_id_s >> std::quoted(memo_s)
                 >> std::quoted(e.out_dir) >> std::quoted(e.out_name))) {
            throw std::runtime_error(location() + "expected 9 whitespace-separated fields "
                                     "(k strength plot_index collection format "
                                     "group_id_hex memo_hex out_dir out_name)");
        }
        if (format_s != plot_format::single_member && format_s != plot_format::raw_member && format_s != plot_format::grouped)
            throw std::invalid_argument(location() + "expected " + std::string(plot_format::single_member) +
                ", " + std::string(plot_format::raw_member) +
                " or " + std::string(plot_format::grouped) + " for " + std::string(plot_format::current) +
                ". Use a plotter supporting the original manifest format to resume.");
        e.raw = format_s == plot_format::raw_member;
        e.grouped = format_s == plot_format::grouped;
        if (e.grouped && !(is >> e.group_members))
            throw std::invalid_argument(location() + "grouped output requires a member count");
        is >> std::ws;
        if (is.peek() != std::char_traits<char>::eof() && is.peek() != '#')
            throw std::invalid_argument(location() + "trailing fields");
        if (!parse_hex_array32(group_id_s, e.group_id)) {
            throw std::runtime_error(location() + "group_id must be 64 hex chars");
        }
        if (!parse_hex(memo_s, e.memo) || e.memo.size() > 255) {
            throw std::runtime_error(location() + "memo invalid hex or > 255 bytes");
        }
        e.plot_id = plot_id_for_group(e.group_id, uint16_t(e.plot_index), uint8_t(e.collection));
        try { validate_batch_entry(e); }
        catch (std::exception const& ex) {
            throw std::invalid_argument(location() + ex.what());
        }
        out.push_back(std::move(e));
    }
    if (in.bad() || !in.eof()) throw std::runtime_error("cannot read manifest: " + path);
    if (collection_rows && *collection_rows != std::to_string(out.size()))
        throw std::invalid_argument("incomplete collection manifest: " + path +
            ". Move the damaged manifest aside and retry plot with the original --collection-set name");
    if (out.empty()) throw std::invalid_argument("manifest contains no plot entries: " + path);
    check_batch_paths(out, manifest);
    if (seed_owner) *seed_owner = std::move(owner);
    return out;
}

std::vector<BatchEntry> parse_manifest(std::string const& path, bool* saved_plot_job, std::optional<std::string>* seed_owner)
{
    std::ifstream in(private_storage_path(io::native_path(path)));
    if (!in) throw std::runtime_error("cannot open manifest: " + path);
    return read_manifest(in, path, saved_plot_job, seed_owner);
}

std::vector<BatchEntry> read_owned_plot_job(std::filesystem::path const& path, std::optional<std::string>& seed_owner)
{
    auto file = open_owned_manifest(path);
    if (file.fd < 0) return {};
    ManifestInput buffer(file.fd); std::istream in(&buffer);
    return read_manifest(in, io::path_text(path), nullptr, &seed_owner);
}

std::filesystem::path private_plot_job_directory(std::filesystem::path const& destination, bool create)
{
    // A path hash only indexes candidates. The reader independently verifies
    // every saved row's full output directory, input parameters and plot ID.
    auto const resolved = io::path_text(io::resolved_path(destination));
    uint64_t scope = 14695981039346656037ull;
    for (unsigned char byte : resolved) { scope ^= byte; scope *= 1099511628211ull; }
    return group_grow::farm_metadata_detail::account_state_directory(fs::path("plot-jobs") / std::to_string(scope), create);
}

// Commit the reservation before publishing the ordinary batch manifest.
// Either a crash between those steps or a missing manifest is recoverable.
// Both records live in the account's private set directory.
static std::string collection_checksum(fs::path const& job, std::string const& text)
{
    auto const id = "xchplot2 collection reservation 1 " + io::path_text(job.filename()) + "\n";
    pos2_sha256_segment parts[] = {
        {reinterpret_cast<uint8_t const*>(id.data()), id.size()},
        {reinterpret_cast<uint8_t const*>(text.data()), text.size()}
    };
    std::array<uint8_t, 32> digest{};
    if (pos2_sha256_segments(parts, 2, digest.data()) != POS2_OK)
        throw std::runtime_error("cannot calculate collection reservation checksum");
    return plot_id_hex(digest);
}

static std::string collection_reservation(fs::path const& job, std::string const& text)
{
    return collection_checksum(job, text) + "\n" + text;
}

static std::string private_collection_record(fs::path const& path)
{
    auto file = open_owned_manifest(path, true);
    if (file.fd < 0) throw std::runtime_error("collection record belongs to another user: " + io::path_text(path));
    // At most 256 rows, each with two quoted native paths and the plot keys.
    return group_grow::farm_metadata_detail::read_held_record(file.fd, path, 64 * 1024 * 1024);
}

PlotCollectionSet open_plot_collection_set(std::string const& name, bool resume,
    std::function<void(PlotCollectionSet const&)> const& validate)
{
    if (name.empty() || name.size() > 64 ||
        name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_") != name.npos)
        throw std::invalid_argument("--collection-set needs a name of 1 to 64 letters, digits, hyphens or underscores");
    auto key = name;
    for (char& c : key) if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    auto const root = group_grow::farm_metadata_detail::account_state_directory(fs::path("plot-sets") / ("set-" + key), !resume);
    auto invalid = [&] {
        throw std::runtime_error("incomplete or conflicting collection set. Restore the original private set in " +
            io::path_text(root) + " or choose a new --collection-set name. Keep the existing plots");
    };
    using namespace group_grow::farm_metadata_detail;
    std::set<fs::path> jobs;
    if (!root.empty()) for_each_private_entry(root, [&](fs::path const& entry) {
        if (entry.extension() == ".tsv" || entry.extension() == ".reservation") jobs.insert(entry.stem());
        if (jobs.size() > 256) invalid();
    });
    if (resume && jobs.empty()) throw std::invalid_argument("no saved jobs for --collection-set " + name + ". Check the name and plotting account");
    auto record = [&](size_t i) { return root / ("job-" + std::to_string(i) + ".tsv"); };
    PlotCollectionSet set;
    std::vector<std::pair<fs::path, std::string>> unsealed;
    for (size_t i = 0; i < jobs.size(); ++i) {
        auto const path = record(i);
        if (!jobs.contains(path.stem())) invalid();
        auto const receipt = record(i).replace_extension(".reservation");
        bool const reserved = present(receipt, io::FileUse::ordinary);
        auto const content = reserved ? private_collection_record(receipt) : private_collection_record(path);
        if (reserved && content.size() <= 65) invalid();
        auto const text = reserved ? content.substr(65) : content;
        if (reserved && content != collection_reservation(path, text)) invalid();
        std::istringstream in(text);
        bool saved = false;
        auto const entries = read_manifest(in, io::path_text(path), &saved, nullptr);
        if (!saved) invalid();
        for (auto const& entry : entries) {
            if (!set.anchor) set.anchor = entry;
            if (entry.raw || entry.plot_index || entry.group_id != set.anchor->group_id || entry.memo != set.anchor->memo ||
                entry.strength != set.anchor->strength || entry.k != set.anchor->k || set.used.at(entry.collection))
                invalid();
            set.used[entry.collection] = true;
            set.next = (entry.collection + 1) % 256;
        }
        if (resume && i + 1 == jobs.size()) set.next = entries.front().collection;
        if (!reserved) {
            unsealed.emplace_back(path, collection_checksum(path, text));
        } else if (!present(path, io::FileUse::ordinary) &&
            publish_new_record(path, text, OutputAccess::private_record)) {
            set.restored.push_back(path);
        } else if (private_collection_record(path) != text) {
            throw std::runtime_error("the saved manifest differs from its collection reservation: " + io::path_text(path) +
                ". Move that manifest aside and retry to restore it, or choose a new --collection-set name");
        }
    }
    set.manifest = record(resume ? jobs.size() - 1 : jobs.size());
    validate(set);
    // An older manifest can be missing complete rows. Do not seal a
    // partial history, or a file that changed while checking the plots.
    for (auto const& [path, checksum] : unsealed) {
        auto const text = private_collection_record(path);
        if (collection_checksum(path, text) != checksum) invalid();
        auto receipt = path;
        receipt.replace_extension(".reservation");
        auto const sealed = checksum + "\n" + text;
        if (!publish_new_record(receipt, sealed, OutputAccess::private_record) &&
            private_collection_record(receipt) != sealed) invalid();
    }
    return set;
}

void write_manifest(std::string const& path, std::vector<BatchEntry> const& entries, std::optional<std::string> const& seed_owner,
    bool exclusive)
{
    if (entries.empty()) throw std::invalid_argument("cannot save an empty plot job");
    if (seed_owner && seed_owner->size() > 128) throw std::invalid_argument("invalid seed owner in job manifest");
    auto const name = io::native_path(path);
    auto const directory_lock = group_grow::lock_unmanaged_group_output(name);
    auto hex = [](std::span<uint8_t const> bytes) {
        std::string text;
        for (auto b : bytes) {
            text += "0123456789abcdef"[b >> 4];
            text += "0123456789abcdef"[b & 15];
        }
        return text;
    };
    std::ostringstream data;
    auto const manifest = resolved_batch_path(name);
    data << plot_job_header << '\n';
    if (exclusive) data << collection_rows_header << entries.size() << '\n';
    if (seed_owner) {
        if (seed_owner->empty()) data << local_seed_header << '\n';
        else data << seed_owner_header << ' ' << hex({reinterpret_cast<uint8_t const*>(seed_owner->data()), seed_owner->size()}) << '\n';
    }
    for (auto const& e : entries) {
        check_plot_cancelled();
        validate_batch_entry(e);
        if (e.out_dir.find_first_of("\r\n") != std::string::npos ||
            e.out_name.find_first_of("\r\n") != std::string::npos)
            throw std::invalid_argument("manifest paths cannot contain line breaks");
        data << e.k << ' ' << e.strength << ' ' << e.plot_index << ' ' << e.collection
             << ' ' << (e.raw ? plot_format::raw_member : e.grouped ? plot_format::grouped : plot_format::single_member)
             << ' ' << hex(e.group_id)
             << ' ' << std::quoted(hex(e.memo))
             << ' ' << std::quoted(e.out_dir) << ' ' << std::quoted(e.out_name);
        if (e.grouped) data << ' ' << e.group_members;
        data << '\n';
    }
    check_batch_paths(entries, manifest);
    auto const storage = private_storage_path(name);
    bool existing = fs::is_regular_file(storage);
    if (exclusive) {
        auto receipt = name;
        receipt.replace_extension(".reservation");
        if (existing || !group_grow::farm_metadata_detail::publish_new_record(receipt,
                collection_reservation(name, data.str()), OutputAccess::private_record))
            throw std::runtime_error("another plot command reserved this collection set. Retry to select the next free index");
    }
    if (!existing) {
        PlotOutputTemp temporary(name, OutputAccess::private_record);
        auto const text = data.str();
        if (std::fwrite(text.data(), 1, text.size(), temporary.file) != text.size())
            throw std::runtime_error("cannot write manifest: " + path);
        temporary.sync_and_close();
        check_plot_cancelled();
        std::error_code ec;
#ifdef _WIN32
        try { move_private_path(io::native_path(temporary.path), name, false); temporary.renamed = true; }
        catch (fs::filesystem_error const& error) { ec = error.code(); }
#else
        if (io::publish_temporary_file(io::native_path(temporary.path), name)) ec = {errno, std::generic_category()};
        else temporary.renamed = true;
#endif
        if (ec && ec != std::errc::file_exists) {
            char const* action = "publish job manifest";
#ifndef _WIN32
            if (ec == std::errc::operation_not_supported || ec == std::errc::function_not_supported || ec == std::errc::operation_not_permitted)
                action = "cannot publish the job manifest here. Choose a private --manifest location with exclusive rename or hard links";
#endif
            throw fs::filesystem_error(action, name, ec);
        }
        existing = bool(ec);
    }
    if (existing) {
        // A second reader may already have restored our manifest from the
        // exclusively published reservation. Accept only the identical job.
        bool saved_job = false;
        std::optional<std::string> saved_owner;
        auto file = open_owned_manifest(name, true);
        if (file.fd < 0) throw std::runtime_error("existing job manifest belongs to another user: " + path);
        ManifestInput buffer(file.fd); std::istream input(&buffer);
        bool const identical = read_manifest(input, path, &saved_job, &saved_owner) == entries && saved_job;
        // A matching legacy job already contains the exact local identities.
        // Reusing it retains the original manifest bytes and provenance.
        bool const same_scope = saved_owner == seed_owner || (!saved_owner && seed_owner && seed_owner->empty());
        if (!identical || !same_scope)
            throw std::runtime_error("existing manifest does not match this plot job: " + path +
                "; use --resume or choose another --manifest path");
    }
#ifndef _WIN32
    // An earlier publication may have left a visible manifest after its
    // directory sync failed. Confirm the name even when reusing that job.
    auto const dir = name.has_parent_path() ? name.parent_path() : fs::path(".");
    io::sync_directory(dir, "job manifest directory", 0);
    if (existing && fs::is_symlink(name) && !fs::equivalent(dir, manifest.parent_path()))
        io::sync_directory(manifest.parent_path(), "job manifest directory", 0);
#endif
}

} // namespace pos2gpu
