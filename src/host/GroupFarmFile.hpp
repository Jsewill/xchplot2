// Native, no-follow file pins shared by inventory and saved-plan type checks.
// Keep this layer independent of plot readers and vendor headers.
#pragma once
#include "host/GroupNativeIdentity.hpp"
#include <array>
#include <iterator>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace group_grow::farm
{
struct InventoryRoot;
namespace inventory_detail
{
namespace fs = std::filesystem;
inline void require(bool value, std::string const& message)
{ if (!value) throw std::runtime_error(message); }
inline void bounded_text(std::string const& text, size_t bound = 4096)
{ require(text.size() <= bound && text.find('\0') == text.npos, "farm inventory text exceeds its bound"); }
inline fs::path relative(std::string const& value)
{
    bounded_text(value); auto result = file_io::native_path(value);
    require(!result.empty() && !result.has_root_path(), "inventory path must be relative");
    for (auto const& component : result)
    {
        require(component != "." && component != ".." && !component.empty(), "invalid inventory path component");
#ifdef _WIN32
        require(component.native().find(L':') == std::wstring::npos, "alternate data streams cannot identify an inventory source");
#endif
    }
    // Handle-resolved Windows paths use the extended namespace, which does
    // not translate the slash separators stored in inventory and claim names.
    result.make_preferred();
    return result;
}
struct OpenFileLimit : std::runtime_error { using std::runtime_error::runtime_error; };
inline void check_open_file_limit(int error)
{
#ifdef _WIN32
    if (error == EMFILE)
        throw OpenFileLimit("Windows could not allocate another file handle for the farm. Restore file-handle capacity and retry the same command");
#else
    if (error == EMFILE)
        throw OpenFileLimit("The plotter reached its open-file limit while pinning farm paths. Check the soft and hard limits with "
            "'ulimit -Sn' and 'ulimit -Hn'. Raise the soft limit in the launching shell or service and retry the same command");
    if (error == ENFILE)
        throw OpenFileLimit("The system-wide open-file table is full. Free file handles on this host and retry the same command");
#endif
}
struct Handle
{
    int fd = -1;
    Handle() = default;
    explicit Handle(int value, fs::path const& path = {}) : fd(value)
    {
        if (fd < 0) {
            auto const error = errno;
            check_open_file_limit(error);
            if (path.empty()) throw std::system_error(error, std::generic_category(), "cannot open farm file");
            throw fs::filesystem_error("cannot open farm file", path, {error, std::generic_category()});
        }
    }
    Handle(Handle const&) = delete; Handle& operator=(Handle const&) = delete;
    Handle(Handle&& other) noexcept : fd(std::exchange(other.fd, -1)) {}
    Handle& operator=(Handle&& other) noexcept
    { if (this != &other) { if (fd >= 0) file_io::close_file(fd); fd = std::exchange(other.fd, -1); } return *this; }
    ~Handle() { if (fd >= 0) file_io::close_file(fd); }
};
inline file_io::Stat stat(Handle const& handle, file_io::FileUse use = file_io::FileUse::group)
{ file_io::Stat result{}; require(!file_io::inspect_fd(handle.fd, &result, use), "cannot inspect farm inventory handle"); return result; }
#ifdef _WIN32
inline Handle windows_open(fs::path const& path, bool directory, bool retirement = false, bool share_delete = false,
    file_io::FileUse use = file_io::FileUse::group, bool share_write = false)
{
    // Held ancestors deny delete/rename. Inventory file pins also deny writes.
    // Publication may share its own payload writer to inspect the signature.
    // A retirement directory needs flush access. Only the source file needs
    // DELETE access for a handle-relative rename or disposition.
    DWORD const access = GENERIC_READ | (retirement ? GENERIC_WRITE : 0) | (retirement && !directory ? DELETE : 0);
    HANDLE native = ::CreateFileW(pos2gpu::private_storage_path(path, directory).c_str(), access,
        FILE_SHARE_READ | (directory || share_write ? FILE_SHARE_WRITE : 0) | (share_delete ? FILE_SHARE_DELETE : 0), nullptr, OPEN_EXISTING,
        FILE_FLAG_OPEN_REPARSE_POINT | (directory ? FILE_FLAG_BACKUP_SEMANTICS : FILE_FLAG_OVERLAPPED) |
            (retirement ? FILE_FLAG_WRITE_THROUGH : 0), nullptr);
    if (native == INVALID_HANDLE_VALUE)
    {
        auto const error = ::GetLastError();
        if (error == ERROR_TOO_MANY_OPEN_FILES) check_open_file_limit(EMFILE);
        if (retirement && !directory && error == ERROR_SHARING_VIOLATION)
            throw std::runtime_error("source is open without retirement sharing at " + file_io::path_text(path) +
                ". Unload the source root, keep its reader RPC available, and resume the saved migration");
        throw fs::filesystem_error(directory ? "cannot open directory" : "cannot open farm file",
            path, {int(error), std::system_category()});
    }
    int fd = ::_open_osfhandle(reinterpret_cast<intptr_t>(native), _O_RDONLY | _O_BINARY);
    if (fd < 0) { auto const error = errno; ::CloseHandle(native); check_open_file_limit(error); throw std::runtime_error("cannot retain farm inventory handle"); }
    Handle result(fd);
    file_io::Stat s{}; bool wide_refs_id = false;
    int const inspected = file_io::inspect_handle(native, &s, use, &wide_refs_id);
    file_io::require_group_id_width(wide_refs_id, path);
    require(!inspected, "cannot inspect " + file_io::path_text(path));
    require(directory ? file_io::is_directory(s.st_mode) : file_io::is_regular(s.st_mode),
        "expected a regular file or directory without a link or junction at " + file_io::path_text(path));
    return result;
}
#else
// Ancestors only need search permission. Keep a readable descriptor for
// the final directory because its callers may enumerate or sync it.
inline Handle open_directory_at(int parent, fs::path const& name, fs::path const& path, bool ancestor)
{
    int access = O_RDONLY;
#ifdef O_PATH
    if (ancestor) access = O_PATH;
#elif defined(O_SEARCH)
    if (ancestor) access = O_SEARCH;
#else
    (void)ancestor;
#endif
    int const fd = ::openat(parent, name.c_str(), access | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) {
        int error = errno;
        check_open_file_limit(error);
        // Linux reports ENOTDIR for O_DIRECTORY on a symbolic link.
        struct stat info{};
        if (error == ENOTDIR && !::fstatat(parent, name.c_str(), &info, AT_SYMLINK_NOFOLLOW) && S_ISLNK(info.st_mode))
            error = ELOOP;
        throw fs::filesystem_error("cannot open directory", path, {error, std::generic_category()});
    }
    return Handle(fd);
}
#endif
struct RootHandle
{
    fs::path path;
    Handle handle;
#ifdef _WIN32
    std::vector<Handle> ancestors;
#endif
    explicit RootHandle(fs::path const& input, [[maybe_unused]] file_io::FileUse use = file_io::FileUse::group)
    {
#ifdef _WIN32
        // MinGW treats an extended drive prefix as a relative path during
        // lexical normalization. Walk the DOS drive components and preserve
        // the caller's extended spelling for every native, no-follow open.
        auto normalized = input;
        if (!pos2gpu::windows_device_prefix(input.native())) normalized.make_preferred();
        auto const& name = normalized.native();
        auto const root_length = std::max(pos2gpu::windows_share_root_length(name), pos2gpu::windows_volume_root_length(name));
        if (root_length) {
            auto const share = fs::path(name.substr(0, root_length));
            auto current = share;
            ancestors.push_back(windows_open(current, true, false, false, use));
            for (auto const& part : fs::path(name.substr(root_length))) {
                if (part == "." || part.empty()) continue;
                if (part == "..") {
                    require(!pos2gpu::windows_device_prefix(name), "invalid extended farming directory component");
                    current = pos2gpu::storage_parent_path(current);
                } else current /= part;
                ancestors.push_back(windows_open(current, true, false, false, use));
            }
            path = current;
            handle = windows_open(path, true, false, false, use);
            return;
        }
        bool const extended = pos2gpu::windows_device_prefix(name) && name.size() >= 7 &&
            ((name[4] >= L'A' && name[4] <= L'Z') || (name[4] >= L'a' && name[4] <= L'z')) &&
            name[5] == L':' && name[6] == L'\\';
        auto const drive_path = extended ? fs::path(name.substr(4)) : input;
        if (extended) {
            require(name.find(L'/') == name.npos, "invalid extended farming directory separator");
            for (auto const& part : drive_path.relative_path())
                require(part != "." && part != "..", "invalid extended farming directory component");
        }
        path = file_io::absolute_path(drive_path);
#else
        path = file_io::absolute_path(input);
#endif
        if (path != path.root_path() && path.filename().empty()) path = path.parent_path();
#ifdef _WIN32
        auto native = [&](fs::path const& value) { return extended ? fs::path(name.substr(0, 4) + value.native()) : value; };
        fs::path current = path.root_path(); ancestors.push_back(windows_open(native(current), true, false, false, use));
        for (auto const& part : path.relative_path())
        {
            if (part == ".") continue;
            if (part == "..") current = current.parent_path();
            else current /= part;
            ancestors.push_back(windows_open(native(current), true, false, false, use));
        }
        path = native(current);
        handle = windows_open(path, true, false, false, use);
#else
        fs::path current;
        for (auto part = path.begin(); part != path.end(); ++part) {
            current /= *part;
            handle = open_directory_at(handle.fd < 0 ? AT_FDCWD : handle.fd, *part, current, std::next(part) != path.end());
        }
        path = path.lexically_normal();
        if (path != path.root_path() && path.filename().empty()) path = path.parent_path();
#endif
    }
    void matches(InventoryRoot const& root) const;
};
struct SourceHandle
{
    Handle handle;
    Handle parent;
    std::string basename;
#ifdef _WIN32
    std::vector<Handle> ancestors;
#endif
    SourceHandle(RootHandle const& root, std::string const& name, bool retirement = false, bool share_delete = false,
        file_io::FileUse use = file_io::FileUse::group)
    {
        auto const value = relative(name);
        basename = file_io::path_text(value.filename());
#ifdef _WIN32
        auto current = root.path;
        for (auto const& part : value.parent_path()) { current /= part; ancestors.push_back(windows_open(current, true, false, false, use)); }
        parent = windows_open(current, true, false, false, use);
        handle = windows_open(root.path / value, false, retirement, share_delete, use);
#else
        parent = Handle(::fcntl(root.handle.fd, F_DUPFD_CLOEXEC, 3), root.path);
        auto current = root.path;
        auto const dirs = value.parent_path();
        for (auto part = dirs.begin(); part != dirs.end(); ++part) {
            current /= *part;
            parent = open_directory_at(parent.fd, *part, current, std::next(part) != dirs.end());
        }
        current /= value.filename();
        handle = Handle(::openat(parent.fd, value.filename().c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW), current);
        if (!file_io::is_regular(stat(handle, use).st_mode))
            throw std::runtime_error("expected a regular file at " + file_io::path_text(current));
#endif
    }
};

inline std::string saved_plan_header(fs::path const& path)
{
    // Use the same native pins as inventory: opening a FIFO must not precede
    // the regular-file check, and ancestors/leaf must never follow links.
    auto observed = [&](fs::path const& name)
    {
        file_io::Stat value{};
        require(!file_io::inspect_link(name, &value) && file_io::is_regular(value.st_mode) && value.st_size >= 0,
            "expected regular file: " + file_io::path_text(name));
        return value;
    };
    auto fields = [](file_io::Stat const& value)
    {
#ifdef __APPLE__
        auto const modified = value.st_mtimespec, changed = value.st_ctimespec;
#else
        auto const modified = value.st_mtim, changed = value.st_ctim;
#endif
        return std::tuple{uint64_t(value.st_dev), uint64_t(value.st_ino), uint64_t(value.st_size),
            modified.tv_sec, changed.tv_sec, uint32_t(modified.tv_nsec), uint32_t(changed.tv_nsec)};
    };
    auto const saved = fields(observed(path));
    RootHandle root(file_io::absolute_path(path).parent_path()); SourceHandle source(root, file_io::path_text(path.filename()));
    require(fields(stat(source.handle)) == saved, "saved plan changed before its type check");
    std::array<char, 64> line{}; size_t read = 0;
    while (read < line.size())
    {
        auto const count = file_io::read_at(source.handle.fd, line.data() + read, line.size() - read, read);
        if (count < 0 && errno == EINTR) continue;
        require(count >= 0, "cannot read saved plan type"); if (!count) break; read += size_t(count);
    }
    require(fields(stat(source.handle)) == saved && fields(observed(path)) == saved, "saved plan changed during its type check");
    auto const first = std::string_view(line.data(), read);
    auto const header = first.substr(0, first.find('\n'));
    return std::string(header);
}
inline bool is_replot_review(fs::path const& path)
{
    auto const header = saved_plan_header(path);
    return header == "ordinary-group-replot-review-v1" || header == "ordinary-group-replot-review-v2" || header == "ordinary-group-replot-review-v3" ||
        header == "ordinary-group-replot-review-v4" || header == "ordinary-group-replot-review-v5" || header == "ordinary-group-replot-review-v6" ||
        header == "ordinary-group-replot-review-v7" || header == "ordinary-group-replot-job-v1" ||
        header == "ordinary-group-replot-revalidation-v1" || header == "ordinary-group-replot-revalidation-v2" || header == "ordinary-group-replot-revalidation-v3";
}
} // namespace inventory_detail
} // namespace group_grow::farm
