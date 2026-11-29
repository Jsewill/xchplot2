#include "host/PlotParameters.hpp"
#include "host/BatchPlotter.hpp"
#include "host/Cancel.hpp"
#include "host/PlotFileWriterParallel.hpp"
#include "host/PlotOutputTemp.hpp"
#include "host/GroupFarmMetadata.hpp"
#include "host/GroupPublication.hpp"
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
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
#include <sys/vfs.h>
#endif
#endif

namespace pos2gpu {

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
        throw std::invalid_argument("output directory is in the reserved .xchplot2 and .xchplot2-work directories");
    validate_batch_output_name(e.out_name);
}

namespace {

constexpr char plot_job_header[] = "# xchplot2 PoS2 1.0 job manifest; contains private plot keys";
constexpr std::string_view seed_owner_header = "# xchplot2 seed-owner-hex";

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

#ifdef __linux__
// The kernel's Unicode table and even the treatment of ill-formed names
// depend on the volume. Use a private directory inheriting those rules when
// two still-absent names cannot be distinguished by their ASCII characters.
void native_missing_names(fs::path const& directory, std::map<std::string, std::string>& names, bool folded)
{
    auto pattern = io::path_text(directory / ".xchplot2-names-XXXXXX");
    if (!::mkdtemp(pattern.data()))
        throw fs::filesystem_error("compare batch filenames", directory, {errno, std::generic_category()});
    struct Probe {
        std::string const& path;
        int fd = -1;
        struct stat identity{};
        bool active = true;
        std::vector<char const*> created;
        int clear() noexcept {
            active = false;
            int error = 0;
            if (fd >= 0) {
                for (auto const* name : created)
                    if (::unlinkat(fd, name, 0) && !error) error = errno;
                ::close(fd);
                fd = -1;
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
        probe.identity.st_uid != ::geteuid() || (probe.identity.st_mode & 0777) != 0700)
        throw std::runtime_error("invalid native filename comparison directory: " + pattern);
    probe.fd = ::open(pattern.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (probe.fd < 0 || ::fstat(probe.fd, &held) || !io::same_file(held, probe.identity) ||
        (folded && !group_grow::farm_metadata_detail::casefold_directory(pattern)))
        throw std::runtime_error("cannot inspect native filename comparison directory: " + pattern);
    std::map<ino_t, std::string> entries;
    probe.created.reserve(names.size());
    for (auto& [name, key] : names) {
        check_plot_cancelled();
        int const fd = ::openat(probe.fd, name.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (fd >= 0) {
            probe.created.push_back(name.c_str());
            if (::close(fd)) throw fs::filesystem_error("close batch filename comparison", directory / name, {errno, std::generic_category()});
        } else if (errno != EEXIST) throw fs::filesystem_error("compare batch filename", directory / name, {errno, std::generic_category()});
        struct stat info{};
        if (::fstatat(probe.fd, name.c_str(), &info, AT_SYMLINK_NOFOLLOW))
            throw fs::filesystem_error("inspect batch filename", directory / name, {errno, std::generic_category()});
        key = entries.try_emplace(info.st_ino, name).first->second;
    }
    if (int const error = probe.clear()) throw fs::filesystem_error("remove batch filename comparison directory", pattern, {error, std::generic_category()});
}

void native_names(fs::path const& directory, std::map<std::string, std::string>& names, bool folded, bool compare_missing)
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
        if (!::lstat((directory / name).c_str(), &info)) {
            // Hard links and bind mounts can expose one object under distinct
            // names. Their identity alone cannot name a yet-uncreated child.
            if (S_ISDIR(info.st_mode) ? !compare_missing : info.st_nlink == 1) {
                key = existing.try_emplace(std::pair{info.st_dev, info.st_ino}, name).first->second;
                continue;
            }
        } else if (errno != ENOENT) throw fs::filesystem_error("inspect batch filename", directory / name, {errno, std::generic_category()});
        auto& key_name = missing[name]; key_name = name;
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
    if (probe && compare_missing) native_missing_names(directory, missing, folded);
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
            std::map<std::string, std::string> components;
            std::vector<std::pair<fs::path, fs::path>> members;
            bool compare_missing = false;
            bool folded = false;
            bool bytewise = false;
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
                if (folded && !*folded) {
                    struct statfs volume{};
                    if (::statfs(parent.c_str(), &volume)) throw fs::filesystem_error("inspect batch filesystem", parent, {errno, std::generic_category()});
                    // These local filesystems expose directory folding via
                    // FS_CASEFOLD_FL or use bytewise names. Other drivers
                    // have different flags or can defer lookup to a server.
                    auto const type = uint32_t(volume.f_type);
                    bytewise = type == EXT4_SUPER_MAGIC || type == F2FS_SUPER_MAGIC || type == BTRFS_SUPER_MAGIC ||
                        type == TMPFS_MAGIC;
                }
                if (io::inspect_path(parent, &info)) throw fs::filesystem_error("inspect batch directory", parent, {errno, std::generic_category()});
                auto& result = scopes[{uint64_t(info.st_dev), uint64_t(info.st_ino), 0}];
                result.folded = folded.value_or(false);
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
            if (path == path.root_path()) continue;
            auto parent = path.parent_path(), relative = path.filename();
            while (parent != parent.root_path() && !fs::exists(private_storage_path(parent, true))) {
                relative = parent.filename() / relative; parent = parent.parent_path();
            }
            if (auto* group = scope(parent)) {
                // Even a bytewise directory can be reached through multiple
                // mount paths or through a case-folded ancestor.
                if (group->bytewise) {
                    if (parent != group->directory) keys.emplace(path, group->directory / relative);
                    continue;
                }
                for (auto const& part : relative) group->components.try_emplace(io::path_text(part));
                group->members.emplace_back(path, std::move(relative));
                // With every requested entry present, an absent working name
                // cannot overlap it. Equal names with the same reserved suffix
                // already have equal targets. Keep completed-job resume read-only.
#ifdef __linux__
                if (!group->compare_missing && requested.contains(path)) {
                    struct stat info{};
                    group->compare_missing = ::lstat(path.c_str(), &info) != 0;
                }
#endif
            }
        }
        for (auto& [id, group] : scopes) {
            if (group.bytewise) continue;
#ifdef __linux__
            native_names(group.directory, group.components, group.folded, group.compare_missing);
#else
            auto less = [](fs::path const& a, fs::path const& b) {
                return ::CompareStringOrdinal(a.c_str(), -1, b.c_str(), -1, TRUE) == CSTR_LESS_THAN;
            };
            std::set<fs::path, decltype(less)> names;
            for (auto& [name, key] : group.components)
                key = io::path_text(*names.insert(io::native_path(name)).first);
#endif
            for (auto& [path, relative] : group.members) {
                auto key = group.directory;
                for (auto const& part : relative) key /= io::native_path(group.components.at(io::path_text(part)));
                keys.emplace(std::move(path), std::move(key));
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
#ifdef __linux__
    std::map<fs::path, bool> uncertain_directories;
#endif
    std::vector<std::pair<fs::path, fs::path>> outputs;
    std::vector<fs::path> retired_prefixes;
    auto add_parents = [&](fs::path path) {
        while (!path.empty() && directories.insert(path).second) path = path.parent_path();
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
                output_pair(legacy, group_grow::publication::work_directory(named) / private_name);
                return;
            }
#endif
            auto const use = entry.grouped ? io::FileUse::group : io::FileUse::ordinary;
            output_pair(legacy, io::native_path(group_grow::publication::sibling(named, suffix, private_name, false, use)));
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
    if (!retired_prefixes.empty()) for (auto const& path : names) {
        auto const name = io::path_text(path.filename());
        for (auto pos = name.find('-'); pos != name.npos; pos = name.find('-', pos + 1)) {
            auto const part = std::string_view(name).substr(0, pos + 1);
            auto const last = part.rfind('.');
            if (last == part.npos || !last) continue;
            auto const start = part.rfind('.', last - 1);
            if (start != part.npos && group_grow::publication::possible_case_alias(part.substr(start), group_grow::publication::retired_suffix))
                candidates.emplace_back(path.parent_path() / io::native_path(name.substr(0, pos + 1)), path);
        }
    }
    if (!candidates.empty()) {
        for (auto const& [prefix, path] : candidates) { names.insert(prefix); requested.insert(prefix); }
        names.insert(retired_prefixes.begin(), retired_prefixes.end());
        requested.insert(retired_prefixes.begin(), retired_prefixes.end());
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

} // namespace

void check_unique_batch_outputs(std::vector<BatchEntry> const& entries)
{
    check_batch_paths(entries);
}

std::vector<BatchEntry> parse_manifest(std::string const& path, bool* saved_plot_job, std::string* seed_owner)
{
    if (saved_plot_job) *saved_plot_job = false;
    if (seed_owner) seed_owner->clear();
    auto const name = io::native_path(path);
    std::ifstream in(private_storage_path(name));
    if (!in) throw std::runtime_error("cannot open manifest: " + path);
    auto const manifest = resolved_batch_path(name);

    std::vector<BatchEntry> out;
    std::string line;
    std::string owner;
    size_t line_no = 0;
    while (std::getline(in, line)) {
        check_plot_cancelled();
        ++line_no;
        auto const first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) continue;
        if (line[first] == '#') {
            auto const comment = std::string_view(line).substr(first, line.find_last_not_of(" \t\r") - first + 1);
            if (saved_plot_job && out.empty() && comment == plot_job_header) *saved_plot_job = true;
            if (comment.starts_with(seed_owner_header) &&
                (comment.size() == seed_owner_header.size() || comment[seed_owner_header.size()] == ' ')) {
                auto encoded = comment.substr(seed_owner_header.size());
                if (!encoded.empty()) encoded.remove_prefix(1);
                std::vector<uint8_t> bytes;
                if (!out.empty() || !owner.empty() || encoded.size() > 256 || !parse_hex(encoded, bytes) || bytes.empty())
                    throw std::invalid_argument("invalid seed owner in job manifest: " + path);
                owner.assign(bytes.begin(), bytes.end());
            }
            continue;
        }
        std::istringstream is(line);
        BatchEntry e;
        std::string format_s, group_id_s, memo_s;
        if (!(is >> e.k >> e.strength >> e.plot_index >> e.collection
                 >> format_s >> group_id_s >> std::quoted(memo_s)
                 >> std::quoted(e.out_dir) >> std::quoted(e.out_name))) {
            throw std::runtime_error("manifest line " + std::to_string(line_no) +
                                     ": expected 9 whitespace-separated fields "
                                     "(k strength plot_index collection format "
                                     "group_id_hex memo_hex out_dir out_name)");
        }
        if (format_s != "gplot-v2" && format_s != "raw-v2" && format_s != "gplot-v2-grouped")
            throw std::invalid_argument("manifest line " + std::to_string(line_no) +
                ": expected gplot-v2, raw-v2 or gplot-v2-grouped; legacy PoS2 manifests cannot be resumed");
        e.raw = format_s == "raw-v2";
        e.grouped = format_s == "gplot-v2-grouped";
        if (e.grouped && !(is >> e.group_members))
            throw std::invalid_argument("manifest line " + std::to_string(line_no) + ": grouped output requires a member count");
        is >> std::ws;
        if (is.peek() != std::char_traits<char>::eof() && is.peek() != '#')
            throw std::invalid_argument("manifest line " + std::to_string(line_no) + ": trailing fields");
        if (!parse_hex_array32(group_id_s, e.group_id)) {
            throw std::runtime_error("manifest line " + std::to_string(line_no) +
                                     ": group_id must be 64 hex chars");
        }
        if (!parse_hex(memo_s, e.memo) || e.memo.size() > 255) {
            throw std::runtime_error("manifest line " + std::to_string(line_no) +
                                     ": memo invalid hex or > 255 bytes");
        }
        e.plot_id = plot_id_for_group(e.group_id, uint16_t(e.plot_index), uint8_t(e.collection));
        try { validate_batch_entry(e); }
        catch (std::exception const& ex) {
            throw std::invalid_argument("manifest line " + std::to_string(line_no) + ": " + ex.what());
        }
        out.push_back(std::move(e));
    }
    if (in.bad() || !in.eof()) throw std::runtime_error("cannot read manifest: " + path);
    if (out.empty()) throw std::invalid_argument("manifest contains no plot entries: " + path);
    check_batch_paths(out, manifest);
    if (seed_owner) *seed_owner = std::move(owner);
    return out;
}

void write_manifest(std::string const& path, std::vector<BatchEntry> const& entries, std::string const& seed_owner)
{
    if (entries.empty()) throw std::invalid_argument("cannot save an empty plot job");
    if (seed_owner.size() > 128) throw std::invalid_argument("invalid seed owner in job manifest");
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
    if (!seed_owner.empty())
        data << seed_owner_header << ' ' << hex({reinterpret_cast<uint8_t const*>(seed_owner.data()), seed_owner.size()}) << '\n';
    for (auto const& e : entries) {
        check_plot_cancelled();
        validate_batch_entry(e);
        if (e.out_dir.find_first_of("\r\n") != std::string::npos ||
            e.out_name.find_first_of("\r\n") != std::string::npos)
            throw std::invalid_argument("manifest paths cannot contain line breaks");
        data << e.k << ' ' << e.strength << ' ' << e.plot_index << ' ' << e.collection
             << ' ' << (e.raw ? "raw-v2" : e.grouped ? "gplot-v2-grouped" : "gplot-v2") << ' ' << hex(e.group_id)
             << ' ' << std::quoted(hex(e.memo))
             << ' ' << std::quoted(e.out_dir) << ' ' << std::quoted(e.out_name);
        if (e.grouped) data << ' ' << e.group_members;
        data << '\n';
    }
    check_batch_paths(entries, manifest);
    auto const storage = private_storage_path(name);
    bool existing = fs::is_regular_file(storage);
    if (!existing) {
        PlotOutputTemp temporary(name);
        auto const text = data.str();
        if (std::fwrite(text.data(), 1, text.size(), temporary.file) != text.size())
            throw std::runtime_error("cannot write manifest: " + path);
        temporary.sync_and_close();
        check_plot_cancelled();
        std::error_code ec;
#ifdef _WIN32
        try { move_private_path(io::native_path(temporary.path), name, false); temporary.renamed = true; }
        catch (fs::filesystem_error const& error) { ec = error.code(); }
#elif defined(__linux__) || defined(__APPLE__)
        if (io::rename_file(temporary.path, path, false)) ec = {errno, std::generic_category()};
        else temporary.renamed = true;
#else
        fs::create_hard_link(io::native_path(temporary.path), name, ec);
#endif
        if (ec && ec != std::errc::file_exists) throw fs::filesystem_error("publish job manifest", name, ec);
        existing = bool(ec);
    }
    if (existing) {
        bool saved_job = false;
        std::string saved_owner;
        if (!fs::is_regular_file(storage) || parse_manifest(path, &saved_job, &saved_owner) != entries ||
            !saved_job || saved_owner != seed_owner)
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
