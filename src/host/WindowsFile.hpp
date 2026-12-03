#pragma once

#include <filesystem>
#include <stdexcept>
#include <utility>

namespace pos2gpu {
enum class OutputAccess { private_record, destination };
struct PrivateStorageUnavailable : std::runtime_error { using std::runtime_error::runtime_error; };

template<class F> bool any_private_entry(std::filesystem::path const& directory, F matches);
template<class F> void for_each_private_entry(std::filesystem::path const& directory, F visit)
{
    any_private_entry(directory, [&](auto const& name) { visit(name); return false; });
}
inline bool private_directory_empty(std::filesystem::path const& directory)
{ return !any_private_entry(directory, [](auto const&) { return true; }); }
}

// Windows counterpart of mkstemp's exclusive creation and owner-only access.
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <sddl.h>
#include <aclapi.h>
#include <fcntl.h>
#include <io.h>
#ifdef interface
#undef interface
#endif

#include <cstdint>
#include <cerrno>
#include <cstring>
#include <random>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace pos2gpu {

inline bool windows_namespace_path(std::filesystem::path const& path)
{
    auto const& name = path.native();
    auto separator = [](wchar_t c) { return c == L'\\' || c == L'/'; };
    return (name.size() >= 2 && separator(name[0]) && separator(name[1])) || name.starts_with(L"\\??\\");
}

inline bool windows_device_prefix(std::wstring_view path)
{
    return path.starts_with(L"\\\\?\\") || path.starts_with(L"\\\\.\\") || path.starts_with(L"\\??\\");
}

inline size_t windows_share_root_length(std::wstring_view path)
{
    auto separator = [](wchar_t c) { return c == L'\\' || c == L'/'; };
    bool const device = windows_device_prefix(path);
    size_t unc = 2;
    if (device) {
        if (path.size() < 8 || path[7] != L'\\' ||
            ::CompareStringOrdinal(path.data() + 4, 3, L"UNC", 3, TRUE) != CSTR_EQUAL) return 0;
        unc = 8;
    } else if (path.size() < 2 || !separator(path[0]) || !separator(path[1])) return 0;
    auto const separators = device ? L"\\" : L"\\/";
    auto const server = path.find_first_of(separators, unc);
    if (server == path.npos || server == unc || server + 1 == path.size()) return 0;
    auto const share = path.find_first_of(separators, server + 1);
    if (share == server + 1) return 0;
    return share == path.npos ? path.size() : share + 1;
}

inline size_t windows_volume_root_length(std::wstring_view path)
{
    constexpr size_t prefix = 4 + 7, length = prefix + 36 + 2;
    if (path.size() < length || !windows_device_prefix(path) || path.substr(length - 2, 2) != L"}\\" ||
        ::CompareStringOrdinal(path.data() + 4, 7, L"Volume{", 7, TRUE) != CSTR_EQUAL) return 0;
    auto const guid = path.substr(prefix, 36);
    for (size_t i = 0; i < guid.size(); ++i)
    {
        bool const dash = i == 8 || i == 13 || i == 18 || i == 23;
        if (dash ? guid[i] != L'-' : std::wstring_view(L"0123456789abcdefABCDEF").find(guid[i]) == guid.npos) return 0;
    }
    return length;
}

inline size_t windows_storage_root_length(std::wstring_view name)
{
    auto root = windows_share_root_length(name);
    if (!root) root = windows_volume_root_length(name);
    if (!root && name.size() >= 7 && windows_device_prefix(name) &&
        ((name[4] >= L'A' && name[4] <= L'Z') || (name[4] >= L'a' && name[4] <= L'z')) &&
        name[5] == L':' && name[6] == L'\\') root = 7;
    return root;
}

inline std::filesystem::path storage_parent_path(std::filesystem::path const& path)
{
    // parent_path() knows the server or device prefix, but not the share
    // or volume it names. Keep the complete root, including its separator.
    auto parent = path.parent_path();
    auto const& name = path.native();
    auto const root = windows_storage_root_length(name);
    if (parent.native().size() < root) return name.substr(0, root);
    return parent;
}

inline std::pair<std::filesystem::path, std::filesystem::path> storage_path_parts(std::filesystem::path const& path)
{
    auto const& name = path.native();
    if (auto const root = windows_storage_root_length(name))
        return {name.substr(0, root), name.substr(root)};
    return {path.root_path(), path.relative_path()};
}

inline std::filesystem::path full_windows_path(std::filesystem::path const& path)
{
    auto const& name = path.native();
    if (name.empty() || name.starts_with(L"\\\\?\\") || name.starts_with(L"\\??\\")) return path;
    // Let Windows resolve drive-relative paths, separators, dot components
    // and DOS device names before using a verbatim path for filesystem I/O.
    std::wstring full(MAX_PATH, L'\0');
    for (;;)
    {
        DWORD const size = ::GetFullPathNameW(name.c_str(), DWORD(full.size()), full.data(), nullptr);
        if (!size)
        {
            auto const error = ::GetLastError();
            throw std::filesystem::filesystem_error("resolve private storage path", path, {static_cast<int>(error), std::system_category()});
        }
        if (size < full.size()) { full.resize(size); return full; }
        full.resize(size + 1);
    }
}

inline std::filesystem::path private_storage_path(std::filesystem::path const& path, bool directory = false)
{
    auto const full = full_windows_path(path);
    auto const& name = full.native();
    // CreateDirectory reserves room for an 8.3 child.
    size_t const limit = directory ? MAX_PATH - 12 : MAX_PATH;
    if (name.size() < limit) return path.native().size() < limit ? path : full;
    if (name.empty() || name.starts_with(L"\\\\?\\") || name.starts_with(L"\\\\.\\") || name.starts_with(L"\\??\\")) return full;
    if (name.starts_with(L"\\\\")) return L"\\\\?\\UNC\\" + name.substr(2);
    return L"\\\\?\\" + name;
}

inline std::filesystem::path windows_dos_path(std::filesystem::path const& path)
{
    auto const& name = path.native();
    if (name.starts_with(L"\\\\?\\UNC\\")) return L"\\\\" + name.substr(8);
    if (name.starts_with(L"\\\\?\\") && name.size() >= 7 && name[5] == L':' && name[6] == L'\\')
        return name.substr(4);
    return path;
}

// Without a drive letter, Windows can return a mounted folder as the final
// DOS name. Its last component is a reparse point. Use the mounted volume's
// native root for no-follow opens, including for descendants and future files.
inline std::filesystem::path windows_folder_volume_path(std::filesystem::path const& canonical)
{
    auto const dos = windows_dos_path(canonical);
    auto const& name = dos.native();
    if (name.size() <= 3 || name[1] != L':' || name[2] != L'\\') return canonical;
    std::wstring volume(32768, L'\0');
    if (!::GetVolumePathNameW(private_storage_path(canonical).c_str(), volume.data(), DWORD(volume.size()))) return canonical;
    auto const mount = windows_dos_path(std::filesystem::path(volume.c_str())).native();
    if (mount.size() <= 3 || mount.back() != L'\\') return canonical;
    auto const width = mount.size() - 1;
    if (name.size() < width || (name.size() > width && name[width] != L'\\') ||
        ::CompareStringOrdinal(name.c_str(), int(width), mount.c_str(), int(width), TRUE) != CSTR_EQUAL) return canonical;
    wchar_t guid[64]{};
    if (!::GetVolumeNameForVolumeMountPointW(volume.c_str(), guid, DWORD(std::size(guid)))) return canonical;
    std::filesystem::path target(guid);
    if (name.size() > mount.size()) target /= name.substr(mount.size());
    return target;
}

inline std::filesystem::path weakly_canonical_storage_path(std::filesystem::path const& normalized)
{
    if (!windows_namespace_path(private_storage_path(normalized)))
        return windows_folder_volume_path(std::filesystem::weakly_canonical(normalized));
    // MinGW's weakly_canonical can pass an absent verbatim path to canonical.
    // Resolve its deepest existing ancestor through the native handle, then
    // append the missing components without interpreting the device prefix.
    std::vector<std::filesystem::path> missing;
    auto existing = normalized;
    for (;;) {
        HANDLE file = ::CreateFileW(private_storage_path(existing).c_str(), 0,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
        if (file != INVALID_HANDLE_VALUE) {
            struct Close { HANDLE file; ~Close() { ::CloseHandle(file); } } close{file};
            std::wstring name(32768, L'\0');
            auto const volume = windows_volume_root_length(normalized.native()) ? VOLUME_NAME_GUID : VOLUME_NAME_DOS;
            auto const size = ::GetFinalPathNameByHandleW(file, name.data(), DWORD(name.size()), volume);
            if (!size || size >= name.size()) throw std::filesystem::filesystem_error("resolve storage path", existing,
                {int(size ? ERROR_FILENAME_EXCED_RANGE : ::GetLastError()), std::system_category()});
            name.resize(size);
            std::filesystem::path result(name);
            if (!normalized.native().starts_with(L"\\\\?\\")) result = windows_dos_path(result);
            for (auto i = missing.rbegin(); i != missing.rend(); ++i) result /= *i;
            return windows_folder_volume_path(result);
        }
        auto const error = ::GetLastError();
        if (error != ERROR_FILE_NOT_FOUND && error != ERROR_PATH_NOT_FOUND)
            throw std::filesystem::filesystem_error("resolve storage path", existing, {int(error), std::system_category()});
        auto const parent = storage_parent_path(existing);
        if (parent == existing) return normalized;
        missing.push_back(existing.filename());
        existing = parent;
    }
}

template<class F> bool any_private_entry(std::filesystem::path const& directory, F matches)
{
    // MinGW's _wopendir builds the search pattern in a MAX_PATH buffer.
    auto const pattern = private_storage_path(directory / L"*");
    WIN32_FIND_DATAW entry{};
    HANDLE const search = ::FindFirstFileW(pattern.c_str(), &entry);
    if (search == INVALID_HANDLE_VALUE)
    {
        auto const error = ::GetLastError();
        if (error == ERROR_FILE_NOT_FOUND) return false;
        throw std::filesystem::filesystem_error("list private directory", directory, {static_cast<int>(error), std::system_category()});
    }
    struct Close { HANDLE search; ~Close() { ::FindClose(search); } } close{search};
    do {
        std::wstring_view const name(entry.cFileName);
        if (name != L"." && name != L".." && matches(std::filesystem::path(name))) return true;
    } while (::FindNextFileW(search, &entry));
    auto const error = ::GetLastError();
    if (error != ERROR_NO_MORE_FILES)
        throw std::filesystem::filesystem_error("list private directory", directory, {static_cast<int>(error), std::system_category()});
    return false;
}

inline void discard_private_tree(std::filesystem::path const& path) noexcept
{
    try {
        auto const native = private_storage_path(path);
        BY_HANDLE_FILE_INFORMATION info{};
        {
            // Pin the directory against replacement while walking it. Remove
            // reparse points themselves without visiting their children.
            HANDLE const file = ::CreateFileW(native.c_str(), FILE_READ_ATTRIBUTES, FILE_SHARE_READ, nullptr,
                OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
            if (file == INVALID_HANDLE_VALUE) return;
            struct Close { HANDLE file; ~Close() { ::CloseHandle(file); } } close{file};
            if (!::GetFileInformationByHandle(file, &info)) return;
            if ((info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) && !(info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT))
                for_each_private_entry(path, [&](auto const& name) { discard_private_tree(path / name); });
        }
        if (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ::RemoveDirectoryW(native.c_str());
        else ::DeleteFileW(native.c_str());
    } catch (...) { } // Best effort while unwinding a failed publication.
}

struct PrivateFileSecurity
{
    HANDLE token = nullptr;
    LPWSTR sid_text = nullptr;
    PSECURITY_DESCRIPTOR descriptor = nullptr;
    std::vector<unsigned char> token_user;
    SECURITY_ATTRIBUTES attributes{};
    explicit PrivateFileSecurity(bool name_index = false)
    {
        try
        {
            auto fail = [] { throw std::system_error(static_cast<int>(::GetLastError()), std::system_category(), "private file security"); };
            if (!::OpenProcessToken(::GetCurrentProcess(), TOKEN_QUERY, &token)) fail();
            DWORD size = 0; ::GetTokenInformation(token, TokenUser, nullptr, 0, &size);
            if (!size || size > 65536) fail();
            token_user.resize(size);
            if (!::GetTokenInformation(token, TokenUser, token_user.data(), size, &size)) fail();
            if (!::ConvertSidToStringSidW(sid(), &sid_text)) fail();
            // Explicit ownership and a protected DACL also apply when elevated.
            std::wstring sddl = L"O:" + std::wstring(sid_text) + L"D:P(A;;FA;;;" + sid_text + L")";
            if (name_index) sddl += L"(A;;FRFX;;;WD)"; // List names only; child workspaces have protected DACLs.
            if (!::ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl.c_str(), SDDL_REVISION_1, &descriptor, nullptr)) fail();
            attributes = {sizeof(attributes), descriptor, FALSE};
        }
        catch (...) { close(); throw; }
    }
    ~PrivateFileSecurity() { close(); }
    PrivateFileSecurity(PrivateFileSecurity const&) = delete;
    PrivateFileSecurity& operator=(PrivateFileSecurity const&) = delete;
    PSID sid() const { return reinterpret_cast<TOKEN_USER const*>(token_user.data())->User.Sid; }
private:
    void close()
    {
        if (descriptor) ::LocalFree(descriptor);
        if (sid_text) ::LocalFree(sid_text);
        if (token) ::CloseHandle(token);
    }
};

inline bool persistent_file_acls(HANDLE file)
{
    DWORD flags = 0;
    if (!::GetVolumeInformationByHandleW(file, nullptr, 0, nullptr, nullptr, &flags, nullptr, 0))
        throw std::system_error(int(::GetLastError()), std::system_category(), "inspect storage permissions");
    return flags & FILE_PERSISTENT_ACLS;
}

inline void validate_private_file_handle(HANDLE file, bool directory, bool name_index = false,
                                        OutputAccess access = OutputAccess::private_record)
{
    BY_HANDLE_FILE_INFORMATION information{};
    if (file == INVALID_HANDLE_VALUE || ::GetFileType(file) != FILE_TYPE_DISK || !::GetFileInformationByHandle(file, &information) ||
        bool(information.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != directory ||
        (information.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT))
        throw std::runtime_error("private storage must be a regular file or directory, without reparse points");
    if (!persistent_file_acls(file)) {
        if (access == OutputAccess::destination) return;
        throw PrivateStorageUnavailable("this filesystem cannot protect private records with owner-only permissions");
    }
    PrivateFileSecurity security; PSID owner = nullptr; PACL acl = nullptr; PSECURITY_DESCRIPTOR descriptor = nullptr;
    auto error = ::GetSecurityInfo(file, SE_FILE_OBJECT, OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION, &owner, nullptr, &acl, nullptr, &descriptor);
    struct Cleanup { PSECURITY_DESCRIPTOR value; ~Cleanup() { if (value) ::LocalFree(value); } } cleanup{descriptor};
    SECURITY_DESCRIPTOR_CONTROL control = 0; DWORD revision = 0;
    if (error != ERROR_SUCCESS || !owner || !::EqualSid(owner, security.sid()) || !acl ||
        !::GetSecurityDescriptorControl(descriptor, &control, &revision) || !(control & SE_DACL_PROTECTED))
        throw std::runtime_error("private storage must be owned by this user with a protected owner-only DACL");
    bool public_names = false;
    for (DWORD index = 0; index < acl->AceCount; ++index)
    {
        void* entry = nullptr;
        if (!::GetAce(acl, index, &entry)) throw std::runtime_error("cannot inspect private storage DACL");
        auto header = static_cast<ACE_HEADER const*>(entry);
        if (header->AceType == ACCESS_DENIED_ACE_TYPE) continue;
        if (directory && name_index && header->AceType == ACCESS_ALLOWED_ACE_TYPE && !header->AceFlags) {
            auto const* allowed = static_cast<ACCESS_ALLOWED_ACE const*>(entry);
            if (::IsWellKnownSid(const_cast<DWORD*>(&allowed->SidStart), WinWorldSid) &&
                allowed->Mask == (FILE_GENERIC_READ | FILE_GENERIC_EXECUTE)) { public_names = true; continue; }
        }
        if (header->AceType != ACCESS_ALLOWED_ACE_TYPE || !::EqualSid(const_cast<DWORD*>(&static_cast<ACCESS_ALLOWED_ACE const*>(entry)->SidStart), security.sid()))
            throw std::runtime_error("private storage DACL grants access to another user");
    }
    if (name_index && !public_names) throw std::runtime_error("group filename index must allow other users to look up names");
}

inline HANDLE create_storage_file_handle(std::filesystem::path const& path, DWORD access, DWORD creation,
                                         DWORD flags, DWORD sharing, OutputAccess permissions)
{
    if (path.filename().native().find(L':') != std::wstring::npos)
        throw std::invalid_argument("alternate data streams are not supported: " + path.string());
    PrivateFileSecurity security;
    auto const native = private_storage_path(path);
    HANDLE file = ::CreateFileW(native.c_str(), access | READ_CONTROL, sharing, &security.attributes, creation,
        flags | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (file == INVALID_HANDLE_VALUE)
    {
        auto const error = ::GetLastError();
        throw std::filesystem::filesystem_error("open private file", path, {static_cast<int>(error), std::system_category()});
    }
    try { validate_private_file_handle(file, false, false, permissions); }
    catch (...) { ::CloseHandle(file); if (creation == CREATE_NEW) ::DeleteFileW(native.c_str()); throw; }
    return file;
}

inline HANDLE create_private_file_handle(std::filesystem::path const& path, DWORD access = GENERIC_READ | GENERIC_WRITE,
                                        DWORD creation = CREATE_NEW, DWORD flags = 0,
                                        DWORD sharing = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
{
    return create_storage_file_handle(path, access, creation, flags, sharing, OutputAccess::private_record);
}

inline HANDLE open_private_directory(std::filesystem::path const& path, DWORD access = 0)
{
    auto const native = private_storage_path(path);
    HANDLE directory = ::CreateFileW(native.c_str(), access | READ_CONTROL | FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (directory == INVALID_HANDLE_VALUE)
    {
        auto const error = ::GetLastError();
        throw std::filesystem::filesystem_error("open private directory", path, {static_cast<int>(error), std::system_category()});
    }
    try { validate_private_file_handle(directory, true); }
    catch (...) { ::CloseHandle(directory); throw; }
    return directory;
}

inline void create_private_directory(std::filesystem::path const& path)
{
    PrivateFileSecurity security;
    auto const native = private_storage_path(path, true);
    if (!::CreateDirectoryW(native.c_str(), &security.attributes))
    {
        auto const error = ::GetLastError();
        throw std::filesystem::filesystem_error("create private directory", path, {static_cast<int>(error), std::system_category()});
    }
    try { ::CloseHandle(open_private_directory(native)); }
    catch (...) { ::RemoveDirectoryW(native.c_str()); throw; }
}

inline constexpr DWORD reader_retry_delays[] = {0, 10, 20, 40, 80, 160, 320, 640};

inline void move_private_path(std::filesystem::path const& source, std::filesystem::path const& destination, bool replace)
{
    if (destination.filename().native().find(L':') != std::wstring::npos)
        throw std::invalid_argument("alternate data streams are not supported: " + destination.string());
    auto const from = private_storage_path(source), to = private_storage_path(destination);
    if (::MoveFileExW(from.c_str(), to.c_str(), MOVEFILE_WRITE_THROUGH | (replace ? MOVEFILE_REPLACE_EXISTING : 0))) return;
    DWORD error = ::GetLastError();
    auto reader_conflict = [](DWORD code) { return code == ERROR_ACCESS_DENIED || code == ERROR_SHARING_VIOLATION; };
    if (replace && reader_conflict(error))
    {
        // Classic replacement refuses even a reader that shares DELETE.
        // POSIX rename preserves its old handle and still enforces sharing,
        // the destination ACL and the read-only attribute.
        auto const name = full_windows_path(to).native();
        std::vector<unsigned char> buffer(sizeof(FILE_RENAME_INFO) + name.size() * sizeof(wchar_t));
        auto info = reinterpret_cast<FILE_RENAME_INFO*>(buffer.data());
        DWORD const flags = 1u | 2u; // FILE_RENAME_REPLACE_IF_EXISTS | FILE_RENAME_POSIX_SEMANTICS
        std::memcpy(info, &flags, sizeof(flags)); // older SDKs expose only the ReplaceIfExists union member
        info->FileNameLength = DWORD(name.size() * sizeof(wchar_t));
        std::memcpy(info->FileName, name.data(), info->FileNameLength);
        HANDLE file = create_private_file_handle(source, GENERIC_WRITE | DELETE, OPEN_EXISTING, FILE_FLAG_WRITE_THROUGH);
        bool renamed = ::SetFileInformationByHandle(file, FILE_INFO_BY_HANDLE_CLASS(22), info, DWORD(buffer.size()));
        if (!renamed)
        {
            error = ::GetLastError();
            if (reader_conflict(error) || error == ERROR_NOT_SUPPORTED || error == ERROR_INVALID_FUNCTION || error == ERROR_INVALID_PARAMETER)
            {
                // Some providers can replace only after the old reader closes.
                // Retry ordinary replacement on the same staged file handle.
                info->ReplaceIfExists = TRUE;
                for (DWORD delay : reader_retry_delays)
                {
                    if (delay) ::Sleep(delay);
                    renamed = ::SetFileInformationByHandle(file, FileRenameInfo, info, DWORD(buffer.size()));
                    if (renamed) break;
                    error = ::GetLastError();
                    if (!reader_conflict(error)) break;
                }
            }
        }
        if (renamed) error = ::FlushFileBuffers(file) ? ERROR_SUCCESS : ::GetLastError();
        ::CloseHandle(file);
        if (error == ERROR_SUCCESS) return;
    }
    throw std::filesystem::filesystem_error("publish private storage", source, destination, {static_cast<int>(error), std::system_category()});
}

inline int create_storage_temp(std::string& path, DWORD flags, OutputAccess permissions)
{
    std::string const prefix = path.substr(0, path.size() - 6); // caller's XXXXXX template
    std::random_device random;
    for (int attempt = 0; attempt < 32; ++attempt) {
        path = prefix + std::to_string((std::uint64_t(random()) << 32) | random());
        auto const native = private_storage_path(std::filesystem::path(reinterpret_cast<char8_t const*>(path.c_str())));
        HANDLE file;
        try { file = create_storage_file_handle(native, GENERIC_READ | GENERIC_WRITE, CREATE_NEW, flags, FILE_SHARE_DELETE, permissions); }
        catch (std::system_error const& error) { if (error.code().value() == ERROR_FILE_EXISTS || error.code().value() == ERROR_ALREADY_EXISTS) continue; throw; }
        struct Cleanup {
            HANDLE file;
            std::filesystem::path const& path;
            ~Cleanup() {
                if (file != INVALID_HANDLE_VALUE) {
                    ::CloseHandle(file);
                    ::DeleteFileW(path.c_str());
                }
            }
        } cleanup{file, native};
        int const fd = ::_open_osfhandle(reinterpret_cast<std::intptr_t>(file), _O_RDWR | _O_BINARY);
        if (fd < 0) throw std::system_error(errno, std::generic_category(), "open file descriptor: " + path);
        cleanup.file = INVALID_HANDLE_VALUE; // descriptor now owns the handle
        return fd;
    }
    throw std::runtime_error("cannot create a unique temporary file: " + path);
}

inline int create_private_temp(std::string& path, DWORD flags = 0)
{
    return create_storage_temp(path, flags, OutputAccess::private_record);
}

} // namespace pos2gpu
#else
namespace pos2gpu {
inline std::filesystem::path storage_parent_path(std::filesystem::path const& path) { return path.parent_path(); }
inline std::pair<std::filesystem::path, std::filesystem::path> storage_path_parts(std::filesystem::path const& path)
{ return {path.root_path(), path.relative_path()}; }
inline std::filesystem::path const& private_storage_path(std::filesystem::path const& path, bool = false) { return path; }
template<class F> bool any_private_entry(std::filesystem::path const& directory, F matches)
{
    for (auto const& entry : std::filesystem::directory_iterator(directory))
        if (matches(entry.path().filename())) return true;
    return false;
}
inline void discard_private_tree(std::filesystem::path const& path) noexcept
{ std::error_code ignored; std::filesystem::remove_all(path, ignored); }
}
#endif
