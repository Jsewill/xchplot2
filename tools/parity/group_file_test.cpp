#include "host/GroupFile.hpp"
#include <array>
#include <future>
#include <iostream>
#include <random>
#include <stdexcept>

namespace io = group_grow::file_io;
namespace fs = std::filesystem;
void require(bool value, char const* message) { if (!value) throw std::runtime_error(message); }
struct File
{
    int fd;
    explicit File(int value) : fd(value) { require(fd >= 0, "cannot open group file fixture"); }
    ~File() { if (fd >= 0) io::close_file(fd); }
    void close() { int const opened = fd; fd = -1; require(!io::close_file(opened), "cannot close group file fixture"); }
};
#ifdef _WIN32
File hold_without_delete(fs::path const& path, bool writable = false)
{
    HANDLE handle = pos2gpu::create_private_file_handle(path, GENERIC_READ | (writable ? GENERIC_WRITE : 0),
        OPEN_EXISTING, 0, FILE_SHARE_READ | FILE_SHARE_WRITE);
    int const fd = ::_open_osfhandle(reinterpret_cast<intptr_t>(handle), _O_BINARY | (writable ? _O_RDWR : _O_RDONLY));
    if (fd < 0) ::CloseHandle(handle);
    return File(fd);
}

// Run the redirected-account case against a new empty directory on an
// authenticated share. The network user must differ from the local user.
void redirected_destination(fs::path const& directory)
{
    require(fs::is_empty(directory), "SMB test directory must be empty");
    pos2gpu::DestinationStorageOwner owner(directory);
    pos2gpu::PrivateFileSecurity local;
    require(owner.remote && owner.sid() && !::EqualSid(owner.sid(), local.sid()),
        "SMB fixture needs an alternate account and persistent ACLs");
    pos2gpu::DestinationStorageOwner observed(directory, false);
    require(observed.remote && observed.persistent && (!observed.sid() || ::EqualSid(observed.sid(), owner.sid())),
        "a read-only account lookup trusted a different SMB user");
    require(fs::is_empty(directory), "destination owner check left a file");
    auto const path = directory / L"protected-output";
    constexpr DWORD share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
    constexpr DWORD rw = GENERIC_READ | GENERIC_WRITE;
    {
        bool unavailable = false;
        try { ::CloseHandle(pos2gpu::create_private_file_handle(path)); }
        catch (pos2gpu::PrivateStorageUnavailable const&) { unavailable = true; }
        require(unavailable && fs::is_empty(directory), "an alternate-account share admitted a private Windows record or left a file");
    }
    HANDLE const file = pos2gpu::create_storage_file_handle(path, rw, CREATE_NEW, 0, FILE_SHARE_DELETE, pos2gpu::OutputAccess::destination);
    DWORD count = 0;
    require(::WriteFile(file, "sample", 6, &count, nullptr) && count == 6 && ::CloseHandle(file), "cannot write protected SMB output");
    bool occupied = false;
    try { ::CloseHandle(pos2gpu::create_storage_file_handle(path, rw, CREATE_NEW, 0, share, pos2gpu::OutputAccess::destination)); }
    catch (std::system_error const& error) { occupied = error.code().value() == ERROR_ALREADY_EXISTS || error.code().value() == ERROR_FILE_EXISTS; }
    require(occupied, "fresh SMB publication overwrote a competing file");
    bool refused = false;
    try { ::CloseHandle(pos2gpu::create_private_file_handle(path, GENERIC_READ, OPEN_EXISTING)); }
    catch (std::exception const&) { refused = true; }
    require(refused, "an existing foreign-account file was accepted as a private record");
    HANDLE const reader = ::CreateFileW(path.c_str(), GENERIC_READ | DELETE, share, nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    char text[6]{};
    require(reader != INVALID_HANDLE_VALUE && ::ReadFile(reader, text, sizeof(text), &count, nullptr) &&
        count == sizeof(text) && std::string_view(text, sizeof(text)) == "sample", "verified SMB output changed across collision");
    pos2gpu::validate_private_file_handle(reader, false, false, pos2gpu::OutputAccess::destination, owner.sid());
    FILE_DISPOSITION_INFO remove{TRUE};
    require(::SetFileInformationByHandle(reader, FileDispositionInfo, &remove, sizeof(remove)) && ::CloseHandle(reader) &&
        fs::is_empty(directory), "SMB validation left a file");
}

void destination_grants(fs::path const& directory)
{
    auto const path = directory / L"destination-permissions";
    pos2gpu::PrivateFileSecurity owner;
    HANDLE const file = pos2gpu::create_private_file_handle(path, GENERIC_READ | WRITE_DAC | DELETE, CREATE_NEW, FILE_FLAG_DELETE_ON_CLOSE);
    struct Close { HANDLE file; ~Close() { ::CloseHandle(file); } } close{file};
    auto grant = [&](std::wstring_view rights) {
        std::wstring sddl = L"D:P(A;;FA;;;" + std::wstring(owner.sid_text) + L")(A;;" + std::wstring(rights) + L";;;WD)";
        PSECURITY_DESCRIPTOR descriptor = nullptr;
        require(::ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl.c_str(), SDDL_REVISION_1, &descriptor, nullptr), "cannot build ACL fixture");
        PACL acl = nullptr; BOOL present = false, derived = false;
        bool const changed = ::GetSecurityDescriptorDacl(descriptor, &present, &acl, &derived) && present &&
            ::SetSecurityInfo(file, SE_FILE_OBJECT, DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
                nullptr, nullptr, acl, nullptr) == ERROR_SUCCESS;
        ::LocalFree(descriptor);
        require(changed, "cannot apply ACL fixture");
    };
    grant(L"0x0");
    pos2gpu::validate_private_file_handle(file, false, false, pos2gpu::OutputAccess::destination, owner.sid());
    // NTFS may remove an explicit zero-mask ACE when storing the DACL.
    grant(L"FR");
    bool refused = false;
    try { pos2gpu::validate_private_file_handle(file, false, false, pos2gpu::OutputAccess::destination, owner.sid()); }
    catch (std::exception const&) { refused = true; }
    require(refused, "a fresh sensitive destination accepted a real grant to another user");

    auto const index = directory / L"shared-names";
    pos2gpu::PrivateFileSecurity names(true);
    require(::CreateDirectoryW(index.c_str(), &names.attributes), "cannot create name index fixture");
    Close directory_handle{::CreateFileW(index.c_str(), READ_CONTROL | WRITE_DAC | DELETE,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
        FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_DELETE_ON_CLOSE, nullptr)};
    require(directory_handle.file != INVALID_HANDLE_VALUE, "cannot hold name index fixture");
    pos2gpu::validate_private_file_handle(directory_handle.file, true, true);
    std::wstring const sddl = L"D:P(D;;0x1;;;WD)(A;;FA;;;" + std::wstring(owner.sid_text) + L")(A;;FRFX;;;WD)";
    PSECURITY_DESCRIPTOR denied = nullptr;
    require(::ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl.c_str(), SDDL_REVISION_1, &denied, nullptr), "cannot build denied name index ACL");
    BOOL present, inherited; PACL acl = nullptr;
    bool const changed = ::GetSecurityDescriptorDacl(denied, &present, &acl, &inherited) && present &&
        ::SetSecurityInfo(directory_handle.file, SE_FILE_OBJECT, DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
            nullptr, nullptr, acl, nullptr) == ERROR_SUCCESS;
    ::LocalFree(denied); require(changed, "cannot set denied name index ACL");
    refused = false;
    try { pos2gpu::validate_private_file_handle(directory_handle.file, true, true); }
    catch (std::exception const&) { refused = true; }
    require(refused, "a world allow hid an effective deny on name-index lookup");
}
#endif
void same_metadata(io::Stat const& before, io::Stat const& after)
{
    bool same = true;
    auto compare = [&](char const* name, auto a, auto b)
    {
        if (a == b) return;
        std::cerr << name << " changed across close: " << a << " -> " << b << '\n'; same = false;
    };
    compare("device", before.st_dev, after.st_dev); compare("inode", before.st_ino, after.st_ino);
    compare("links", before.st_nlink, after.st_nlink); compare("mode", before.st_mode, after.st_mode);
    compare("size", before.st_size, after.st_size); compare("blocks", before.st_blocks, after.st_blocks);
    compare("mtime seconds", before.st_mtim.tv_sec, after.st_mtim.tv_sec);
    compare("mtime nanoseconds", before.st_mtim.tv_nsec, after.st_mtim.tv_nsec);
    compare("ctime seconds", before.st_ctim.tv_sec, after.st_ctim.tv_sec);
    compare("ctime nanoseconds", before.st_ctim.tv_nsec, after.st_ctim.tv_nsec);
    require(same, "synced construction metadata changed when its writer closed");
}
struct Directory
{
    fs::path path;
    explicit Directory(fs::path const& root)
    {
        std::random_device random;
        for (unsigned attempt = 0; attempt < 32; ++attempt)
        {
            path = root / ("group-file-test-" + std::to_string(random()) + "-" + std::to_string(random()));
            if (!io::make_directory(path)) return;
            require(errno == EEXIST, "cannot create group file test directory");
        }
        throw std::runtime_error("cannot create unique group file test directory");
    }
    ~Directory() { std::error_code error; fs::remove_all(path, error); }
};
int main(int argc, char** argv) try
{
#ifdef _WIN32
    if (argc == 3 && std::string_view(argv[1]) == "--smb-destination") {
        redirected_destination(io::native_path(argv[2]));
        std::cout << "authenticated SMB output and private-record isolation passed\n";
        return 0;
    }
    uint64_t first_index = 0, second_index = 0;
    require(io::refs_group_inode(0, 1794, first_index) && io::refs_group_inode(0, 1795, second_index) &&
        first_index != second_index && first_index == (uint64_t(1794) << 32) &&
        !io::refs_group_inode(first_index, 0, second_index) && !io::refs_group_inode(0, uint64_t(UINT32_MAX) + 1, second_index),
        "ReFS group IDs lost high bits or accepted a colliding oversized word");
    bool actionable = false;
    try { io::require_group_id_width(!io::refs_group_inode(0, uint64_t(UINT32_MAX) + 1, first_index), L"wide-refs-file"); }
    catch (std::runtime_error const& error) {
        std::string_view text(error.what());
        actionable = text.find("wide-refs-file") != text.npos && text.find("another directory or volume") != text.npos &&
            text.find("single-member") != text.npos;
    }
    require(actionable, "the grouped ReFS identity error lacks the output and recovery alternatives");

    io::Stat ordinary{}, grouped{};
    ordinary.st_ino_high = grouped.st_ino_high = 1794;
    grouped.st_ino = first_index; grouped.packed_group_inode = true;
    require(io::same_file(ordinary, grouped), "ordinary and grouped inspections disagree on the same complete ReFS ID");
    ordinary.st_ino = first_index;
    require(!io::same_file(ordinary, grouped), "distinct ReFS file IDs compared equal");
#endif
    require(argc == 1 || (argc == 2 && std::string_view(argv[1]) == "--here"), "usage: group_file_test [--here]");
    Directory directory(argc == 2 ? fs::current_path() : fs::temp_directory_path());
#ifdef _WIN32
    destination_grants(directory.path);
#endif
    auto const target = directory.path / fs::path(u8"positioned-\u00e9.dat");
    auto const flags = io::read_write | io::create | io::exclusive | io::no_follow | io::close_on_exec;
    File file(io::open_file(target, flags));
    io::Stat initial{}; require(!io::inspect_fd(file.fd, &initial) && io::is_regular(initial.st_mode) && initial.st_nlink == 1,
        "native file identity/type is unavailable");
#ifdef _WIN32
    auto const handle = io::handle(file.fd);
    wchar_t volume[32]{};
    require(::GetVolumeInformationByHandleW(handle, nullptr, 0, nullptr, nullptr, nullptr, volume, DWORD(std::size(volume))),
        "cannot identify the test volume");
    BY_HANDLE_FILE_INFORMATION legacy{};
    require(::GetFileInformationByHandle(handle, &legacy), "cannot inspect legacy file metadata");
    FILE_ID_INFO id{};
    if (std::wstring_view(volume) == L"NTFS") {
        require(!io::legacy_file_id(handle, legacy, false, id), "NTFS legacy identity is unavailable");
        uint64_t index = 0;
        std::memcpy(&index, id.FileId.Identifier, sizeof(index));
        require(index && index == io::native_inode_low(initial) && id.VolumeSerialNumber == legacy.dwVolumeSerialNumber,
            "NTFS legacy identity changed the file index or volume");
        legacy.nFileIndexHigh = legacy.nFileIndexLow = 0;
        require(io::legacy_file_id(handle, legacy, false, id) == -1 && errno == ENOTSUP,
            "missing NTFS file index was accepted");
        File parent(io::open_file(directory.path, io::read_only | io::directory | io::no_follow));
        require(io::legacy_file_id(io::handle(parent.fd), legacy, true, id) == -1 && errno == ENOTSUP,
            "a non-root NTFS directory was accepted with a missing file index");
    } else if (std::wstring_view(volume) == L"ReFS") {
        require(io::legacy_file_id(handle, legacy, false, id) == -1 && errno == ENOTSUP,
            "a truncated legacy ReFS identifier was accepted");
    }
#endif
    require(!io::lock_file(file.fd, io::lock_exclusive | io::lock_nonblocking), "cannot lock group file");
    {
        File competitor(io::open_file(target, io::read_write | io::no_follow));
        require(io::lock_file(competitor.fd, io::lock_exclusive | io::lock_nonblocking) != 0,
            "independent construction handles obtained the same file lock");
    }
    constexpr uint64_t reserved = uint64_t(1) << 20;
    require(!io::allocate_file(file.fd, io::keep_size, 0, reserved), "native preallocation failed");
    io::Stat allocated{}; require(!io::inspect_fd(file.fd, &allocated) && !allocated.st_size && uint64_t(allocated.st_blocks) * 512 >= reserved,
        "physical preallocation changed EOF or failed to reserve allocation");
    require(!io::allocate_file(file.fd, io::keep_size, 0, reserved / 2), "smaller physical reservation failed");
    io::Stat retained{}; require(!io::inspect_fd(file.fd, &retained) && !retained.st_size && retained.st_blocks >= allocated.st_blocks,
        "smaller reservation released previously admitted physical storage");
    require(!io::resize_file(file.fd, 4096), "native file extension failed");
    io::Stat extended{}; require(!io::inspect_fd(file.fd, &extended) && extended.st_size == 4096 && extended.st_blocks >= allocated.st_blocks,
        "extending EOF released preflight allocation");
#ifdef _WIN32
    require(io::confirm_truncated_allocation(file.fd, 4096) != 0 && errno == ENOTSUP,
        "truncation witness accepted excess preflight clusters");
#endif
    std::array<uint8_t, 4096> first{}, second{}; first.fill(0x51); second.fill(0xb2);
    auto a = std::async(std::launch::async, [&] { require(io::write_at(file.fd, first.data(), first.size(), 0) == first.size(), "first positioned write failed"); });
    auto b = std::async(std::launch::async, [&] { require(io::write_at(file.fd, second.data(), second.size(), first.size()) == second.size(), "second positioned write failed"); });
    a.get(); b.get(); require(!io::flush(file.fd), "native file barrier failed");
    {
        File reader(io::open_file(target, io::read_only | io::no_follow));
        std::array<uint8_t, 4096> value{};
        require(io::read_at(reader.fd, value.data(), value.size(), 0) == value.size() && value == first,
            "construction lock prevented ordinary reader access or changed first region");
        require(io::read_at(reader.fd, value.data(), value.size(), first.size()) == value.size() && value == second,
            "concurrent positioned writes shared a file offset");
    }
    io::Stat written{}; require(!io::inspect_link(target, &written) && written.st_dev == initial.st_dev && written.st_ino == initial.st_ino &&
        written.st_size == first.size() + second.size(), "file identity/size changed across native I/O");
    std::array<io::IoVec, 2> vectors{{{first.data(), first.size()}, {second.data(), second.size()}}};
    require(io::writev_at(file.fd, vectors.data(), int(vectors.size()), 0) == first.size() + second.size(), "native vector write changed content length");
    require(!io::resize_file(file.fd, first.size()) && !io::flush(file.fd), "native file resize/barrier failed");
    io::Stat before_close{}, after_close{};
    require(!io::inspect_link(target, &before_close), "cannot inspect synced construction metadata");
    require(before_close.st_size == first.size() && before_close.st_blocks < allocated.st_blocks,
        "truncation retained excess preflight allocation or changed EOF");
#ifdef _WIN32
    require(io::confirm_truncated_allocation(file.fd, first.size()) == 0,
        "truncation witness rejected released preflight clusters");
    {
        File partial(io::open_file(directory.path / "short-final-cluster", flags));
        size_t const bytes = first.size() - 1;
        require(io::write_file(partial.fd, first.data(), bytes) == bytes && !io::resize_file(partial.fd, bytes) && !io::flush(partial.fd) &&
            !io::confirm_truncated_allocation(partial.fd, bytes) && io::confirm_truncated_allocation(partial.fd, bytes - 1) != 0,
            "truncation witness lost the exact EOF or rejected a partial final cluster");
    }
#endif
    file.close();
    require(!io::inspect_link(target, &after_close), "cannot inspect closed construction metadata");
    same_metadata(before_close, after_close);
    {
        File reopened(io::open_file(target, io::read_write | io::no_follow));
        require(!io::allocate_file(reopened.fd, io::keep_size, 0, reserved) &&
            !io::resize_file(reopened.fd, first.size()) && !io::flush(reopened.fd),
            "cannot trim a reservation without changing EOF");
        std::array<uint8_t, 4096> value{};
        require(io::read_at(reopened.fd, value.data(), value.size(), 0) == value.size() && value == first,
            "releasing excess allocation changed retained file contents");
        require(!io::inspect_link(target, &before_close) && before_close.st_blocks < allocated.st_blocks,
            "same-size truncation retained excess allocation");
        reopened.close();
        require(!io::inspect_link(target, &after_close), "cannot inspect reopened construction metadata");
        same_metadata(before_close, after_close);
    }
    File publication(io::open_file(target, io::read_write | io::no_follow));
    require(!io::lock_file(publication.fd, io::lock_exclusive | io::lock_nonblocking), "cannot relock group file for publication");
    auto const occupied = directory.path / "occupied";
    { File other(io::open_file(occupied, flags)); }
    require(io::rename_file(target, occupied, false) != 0 && !io::inspect_link(target, &written) && written.st_ino == initial.st_ino,
        "no-replace publication overwrote an existing destination");
    auto const published = directory.path / "published";
    require(!io::rename_file(target, published, false) && !io::inspect_link(published, &written) && written.st_ino == initial.st_ino,
        "write-through publication changed file identity");
    {
        File parent(io::open_file(directory.path, io::read_only | io::directory | io::no_follow));
        require(!io::lock_file(parent.fd, io::lock_exclusive | io::lock_nonblocking), "cannot lock group directory");
        File competitor(io::open_file(directory.path, io::read_only | io::directory | io::no_follow));
        require(io::lock_file(competitor.fd, io::lock_exclusive | io::lock_nonblocking) != 0,
            "directory aliases obtained independent construction locks");
        require(!io::flush(parent.fd), "native namespace publication barrier failed");
    }
#ifdef _WIN32
    {
        auto const name = directory.path / L".xchplot2.directory.lock";
        require(fs::is_regular_file(name) && !fs::file_size(name), "missing shared directory lock record");
        auto const open_directory = io::read_only | io::directory | io::no_follow;
        File first(io::open_file(directory.path, open_directory)), second(io::open_file(directory.path, open_directory));
        File exclusive(io::open_file(directory.path, open_directory));
        require(!io::lock_file(first.fd, io::lock_shared) && !io::lock_file(second.fd, io::lock_shared) &&
            io::lock_file(exclusive.fd, io::lock_exclusive) != 0 && errno == EBUSY,
            "shared directory writers did not coordinate with the exclusive writer");
        first.close(); second.close();
        require(!io::lock_file(exclusive.fd, io::lock_exclusive), "releasing the last reader kept a directory busy");
        exclusive.close();
        { File record(io::open_file(name, io::read_write)); require(io::write_file(record.fd, "!", 1) == 1, "cannot set up an occupied lock name"); }
        File retry(io::open_file(directory.path, open_directory));
        bool refused = false;
        try { (void)io::lock_file(retry.fd, io::lock_exclusive); }
        catch (std::runtime_error const& e) { refused = std::string_view(e.what()).find("empty regular file") != std::string_view::npos; }
        require(refused && fs::file_size(name) == 1, "an occupied lock name was changed or reported as writer contention");
    }
#endif
    auto temporary = (directory.path / "private-XXXXXX").u8string();
    std::string pattern(reinterpret_cast<char const*>(temporary.data()), temporary.size());
    {
        File temp(io::temp_file(pattern.data()));
        require(pattern.size() == temporary.size(), "temporary creation changed its bounded template length");
#ifndef _WIN32
        int const flags = ::fcntl(temp.fd, F_GETFD);
        require(flags >= 0 && (flags & FD_CLOEXEC), "temporary file can keep a writer lock in a child process");
#endif
        require(io::write_file(temp.fd, first.data(), first.size()) == first.size() && !io::flush(temp.fd), "private temporary file I/O failed");
    }
    {
        File previous(io::open_file(occupied, io::read_only | io::no_follow));
        require(!io::rename_file(io::native_path(pattern), occupied), "a reader blocked publication of the next revision");
        std::array<uint8_t, 4096> value{};
        require(io::read_at(previous.fd, value.data(), value.size(), 0) == 0, "an open reader switched to the new revision");
        File current(io::open_file(occupied, io::read_only | io::no_follow));
        require(io::read_at(current.fd, value.data(), value.size(), 0) == value.size() && value == first,
            "a new reader did not see the published revision");
    }
#ifdef _WIN32
    {
        auto const next = directory.path / L"next";
        { File staged(io::open_file(next, flags));
          require(io::write_file(staged.fd, "n", 1) == 1 && !io::flush(staged.fd), "cannot stage a replacement"); }
        auto reader = hold_without_delete(occupied);
        require(io::rename_file(next, occupied) && (errno == EACCES || errno == EBUSY) && fs::file_size(next) == 1 &&
            fs::file_size(occupied) == first.size(), "a non-sharing reader lost its revision or the staged replacement");
        auto closing = std::async(std::launch::async, [&reader] { ::Sleep(80); reader.close(); });
        require(!io::rename_file(next, occupied), "a brief non-sharing reader stopped publication");
        closing.get();
        File current(io::open_file(occupied, io::read_only | io::no_follow));
        char value = 0;
        require(!fs::exists(next) && io::read_at(current.fd, &value, 1, 0) == 1 && value == 'n',
            "releasing the reader did not publish the staged revision");
    }
    {
        auto const record = directory.path / L"progress", moved = directory.path / L"previous progress";
        { File create(io::open_file(record, flags)); }
        io::Stat saved{};
        require(!io::inspect_link(record, &saved), "cannot identify the progress record");
        auto matches = [&](io::Stat const& held) noexcept { return io::same_file(saved, held) && saved.st_size == held.st_size; };
        auto writer = hold_without_delete(record, true);
        auto changing = std::async(std::launch::async, [&writer] {
            ::Sleep(80);
            require(::_write(writer.fd, "changed", 7) == 7, "cannot change the held record");
            writer.close();
        });
        require(io::unlink_file_if(record, matches) && errno == EAGAIN, "retirement removed a revision changed during the wait");
        changing.get();
        fs::rename(record, moved);
        { File create(io::open_file(record, flags)); }
        require(io::unlink_file_if(record, matches) && errno == EAGAIN && fs::file_size(record) == 0 && fs::file_size(moved) == 7,
            "retirement removed a different file at the original name");
        require(!io::inspect_link(record, &saved), "cannot identify the new progress record");
        auto reader = hold_without_delete(record);
        require(io::unlink_file_if(record, matches) && errno == EBUSY && fs::exists(record), "a held progress record was removed");
        auto closing = std::async(std::launch::async, [&reader] { ::Sleep(80); reader.close(); });
        require(!io::unlink_file_if(record, matches), "a brief reader stopped retirement of the incorporated revision");
        closing.get();
        require(!fs::exists(record) && fs::file_size(moved) == 7, "retirement changed the wrong record");
    }
#endif
    require(!io::unlink_file(occupied) && !io::unlink_file(published), "native namespace removal failed");
    require(io::inspect_link(published, &written) != 0 && errno == ENOENT, "deleted file remained in native namespace");
    std::cout << "group native identity, allocation, positioned I/O, locks and publication passed\n";
    return 0;
}
catch (std::exception const& error) { std::cerr << error.what() << '\n'; return 1; }
